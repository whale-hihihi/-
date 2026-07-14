#!/usr/bin/env python3
"""
DDS-Web Bridge — 订阅 Go2 ROS2 话题，转发到 comm_server WebSocket
用法:
  source /home/whale/sofeware/go2-patrol-system/simulation/cyclonedds_ws/setup_go2.sh
  python3 dds_web_bridge.py [--comm-url ws://VM_IP:8001] [--dog-id go2-001]
"""
import argparse
import asyncio
import json
import math
import os
import signal
import struct
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

try:
    import websockets
except ImportError:
    print("ERROR: websockets not installed. Run: pip3 install websockets")
    sys.exit(1)

from patrol_executor import PatrolExecutor

# ── Go2 话题消息类型 ──
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from unitree_go.msg import SportModeState, LowState
from unitree_api.msg import Request
from sensor_msgs.msg import PointCloud2

# ── 全局状态 ──
latest_state = {
    "battery": 0,
    "position": {"x": 0.0, "y": 0.0, "z": 0.0},
    "orientation": {"yaw": 0.0},
    "speed": 0.0,
    "temperature": 0,
    "gait_type": 0,
    "mode": 0,
    "imu": {"rpy": [0.0, 0.0, 0.0]},
    "foot_force": [0, 0, 0, 0],
    "joint_positions": [],
    "lidar_points": [],
    "last_update": 0,
}
ws_connected = False
comm_url = "ws://127.0.0.1:8001"
dog_id = "go2-001"
lock = threading.Lock()

# WebSocket send queue for cross-thread messaging
_ws_send_queue: asyncio.Queue = None
_patrol_executor: PatrolExecutor = None


def yaw_from_quaternion(q):
    """从四元数提取 yaw 角 (弧度)"""
    siny_cosp = 2 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class Go2BridgeNode(Node):
    def __init__(self):
        super().__init__('go2_dds_web_bridge')

        qos_best = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # ── 订阅 Go2 高频状态 (SportModeState) ──
        self.sport_sub = self.create_subscription(
            SportModeState,
            '/sportmodestate',
            self.sport_state_cb,
            qos_best,
        )

        # ── 订阅低层状态 (电池/温度/IMU) ──
        self.low_sub = self.create_subscription(
            LowState,
            '/lowstate',
            self.low_state_cb,
            qos_best,
        )

        # ── 订阅里程计 ──
        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_cb,
            10,
        )

        # ── 发布运动指令 ──
        self.sport_pub = self.create_publisher(Request, '/api/sport/request', 10)

        # ── 发布速度指令 ──
        self.vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # ── 订阅 LiDAR 点云 ──
        self.lidar_sub = self.create_subscription(
            PointCloud2,
            '/utlidar/cloud',
            self.lidar_cb,
            qos_best,
        )

        # ── 持续速度发送 (50Hz，GO2 要求 Move 命令持续发送) ──
        self._active_velocity = None          # 手动遥控速度 (最高优先级)
        self._follow_velocity = None          # MPC 跟随速度 (中优先级)
        self._patrol_velocity = None          # 巡逻速度 (最低优先级)
        self._velocity_lock = threading.Lock()
        self._vel_stop = threading.Event()
        self._vel_thread = threading.Thread(target=self._velocity_loop, daemon=True)
        self._vel_thread.start()

        # ── 订阅 MPC 跟随速度 (Phase 3) ──
        self._follow_sub = self.create_subscription(
            Twist, '/go2/cmd_vel_follow', self._follow_vel_cb, 10,
        )

        self.get_logger().info('Go2 DDS-Web Bridge node started')

    def sport_state_cb(self, msg: SportModeState):
        with lock:
            latest_state["mode"] = int(msg.mode)
            latest_state["gait_type"] = int(msg.gait_type)
            latest_state["speed"] = float(math.sqrt(
                float(msg.velocity[0]) ** 2 + float(msg.velocity[1]) ** 2
            ))
            latest_state["position"]["x"] = float(msg.position[0])
            latest_state["position"]["y"] = float(msg.position[1])
            latest_state["position"]["z"] = float(msg.position[2])
            latest_state["foot_force"] = [int(f) for f in msg.foot_force]
            latest_state["orientation"]["yaw"] = float(math.degrees(msg.imu_state.rpy[2])) if msg.imu_state else 0.0
            latest_state["temperature"] = int(msg.imu_state.temperature) if msg.imu_state else 0
            latest_state["imu"]["rpy"] = [float(r) for r in msg.imu_state.rpy] if msg.imu_state else [0.0, 0.0, 0.0]
            latest_state["last_update"] = time.time()

    def low_state_cb(self, msg: LowState):
        with lock:
            # 电池电压 → 近似百分比 (Go2 电池满电 ~29.4V, 低电 ~22V)
            voltage = 0.0
            if msg.bms_state is not None:
                voltage = float(getattr(msg.bms_state, 'voltage', 0.0) or 0.0)
            if voltage > 0:
                pct = (voltage - 22.0) / (29.4 - 22.0) * 100
                latest_state["battery"] = max(0, min(100, int(pct)))
            else:
                power = float(getattr(msg, 'power', 0) or 0)
                if power > 0:
                    latest_state["battery"] = min(100, int(power * 10))
                else:
                    latest_state["battery"] = 80

            if msg.imu_state:
                latest_state["imu"]["rpy"] = [float(r) for r in msg.imu_state.rpy]
                latest_state["orientation"]["yaw"] = float(math.degrees(msg.imu_state.rpy[2]))
                latest_state["temperature"] = int(msg.imu_state.temperature)

            latest_state["last_update"] = time.time()

    def odom_cb(self, msg: Odometry):
        with lock:
            latest_state["position"]["x"] = float(msg.pose.pose.position.x)
            latest_state["position"]["y"] = float(msg.pose.pose.position.y)
            latest_state["position"]["z"] = float(msg.pose.pose.position.z)
            yaw = yaw_from_quaternion(msg.pose.pose.orientation)
            latest_state["orientation"]["yaw"] = float(math.degrees(yaw))
            latest_state["speed"] = float(math.sqrt(
                float(msg.twist.twist.linear.x) ** 2 + float(msg.twist.twist.linear.y) ** 2
            ))

    def lidar_cb(self, msg: PointCloud2):
        with lock:
            # 手动解析 PointCloud2 — 只取 x,y 做鸟瞰图
            points = []
            step = max(1, msg.point_step) if msg.point_step > 0 else 12
            # 降采样: 每隔 20 个点取一个
            sample_step = 20
            data = bytes(msg.data)
            n_points = len(data) // step

            for i in range(0, n_points, sample_step):
                offset = i * step
                if offset + 8 > len(data):
                    break
                # PointCloud2 xyz 通常是前 3 个 float32 (12 bytes)
                try:
                    x = struct.unpack_from('f', data, offset)[0]
                    y = struct.unpack_from('f', data, offset + 4)[0]
                    # 距离过滤: 忽略太远或太近的点
                    dist = math.sqrt(x * x + y * y)
                    if 0.2 < dist < 15.0:
                        points.append({"x": round(x, 2), "y": round(y, 2)})
                except struct.error:
                    continue

            latest_state["lidar_points"] = points

    def _follow_vel_cb(self, msg: Twist):
        """Phase 3: MPC 跟随速度回调。"""
        with self._velocity_lock:
            self._follow_velocity = (float(msg.linear.x), float(msg.linear.y), float(msg.angular.z))

    def send_sport_command(self, api_id: int, parameter: str = ""):
        """发送运动控制指令到 Go2"""
        req = Request()
        req.header.identity.api_id = api_id
        if parameter:
            req.parameter = parameter
        self.sport_pub.publish(req)

    def send_velocity(self, vx: float, vy: float, vyaw: float):
        """一次性发送速度指令（用于巡逻执行器等外部调用方）"""
        # 也发 ROS2 cmd_vel（供 Nav2 等订阅）
        twist = Twist()
        twist.linear.x = vx
        twist.linear.y = vy
        twist.angular.z = vyaw
        self.vel_pub.publish(twist)
        # Sport API Move: api_id=1008
        self.send_sport_command(1008, json.dumps({"x": vx, "y": vy, "z": vyaw}))

    def start_velocity(self, vx: float, vy: float, vyaw: float):
        """开始持续发送速度命令（Web 遥控用）"""
        with self._velocity_lock:
            self._active_velocity = (vx, vy, vyaw)

    def stop_velocity(self):
        """停止持续速度命令 + 发 StopMove"""
        with self._velocity_lock:
            self._active_velocity = None
        self.send_sport_command(1003)  # STOPMOVE

    def _velocity_loop(self):
        """50Hz 持续发送 Move 命令（GO2 固件要求持续发送才执行运动）。

        优先级: MANUAL (Web 遥控) > FOLLOW (MPC 跟随) > PATROL (巡逻执行器)
        任意时刻只执行最高优先级的有效速度源。
        """
        while not self._vel_stop.is_set():
            vel = None
            with self._velocity_lock:
                # 优先级链
                if self._active_velocity is not None:
                    vel = self._active_velocity        # MANUAL (最高)
                elif self._follow_velocity is not None:
                    vel = self._follow_velocity        # FOLLOW
                elif self._patrol_velocity is not None:
                    vel = self._patrol_velocity        # PATROL

            if vel is not None:
                vx, vy, vyaw = vel
                self.send_sport_command(1008, json.dumps({"x": vx, "y": vy, "z": vyaw}))
            self._vel_stop.wait(0.02)  # 50Hz


def _send_to_server(msg: dict):
    """PatrolExecutor 回调：将进度/状态消息放入 WebSocket 发送队列。"""
    global _ws_send_queue
    if _ws_send_queue is not None:
        _ws_send_queue.put_nowait(msg)


# ── WebSocket 客户端 (在 async 线程中) ──
async def ws_loop(node: Go2BridgeNode):
    global ws_connected

    while True:
        try:
            async with websockets.connect(comm_url) as ws:
                # 注册为 dog 客户端
                await ws.send(json.dumps({
                    "type": "register",
                    "client_type": "dog",
                    "client_id": dog_id,
                }))
                resp = await ws.recv()
                print(f"[WS] Registered: {resp}")
                ws_connected = True

                # 启动三个并行任务：发送遥测 + 接收指令 + 发送队列消息
                recv_task = asyncio.create_task(ws_recv(ws, node))
                send_task = asyncio.create_task(ws_send_telemetry(ws))
                queue_task = asyncio.create_task(ws_send_queue(ws))
                done, pending = await asyncio.wait(
                    [recv_task, send_task, queue_task],
                    return_when=asyncio.FIRST_EXCEPTION,
                )
                for t in pending:
                    t.cancel()
                for t in done:
                    if t.exception():
                        print(f"[WS] Task error: {t.exception()}")

        except (ConnectionRefusedError, websockets.ConnectionClosed, OSError) as e:
            ws_connected = False
            print(f"[WS] Connection failed: {e}, retrying in 3s...")
            await asyncio.sleep(3)


async def ws_send_telemetry(ws):
    """每秒发送遥测数据到 comm_server"""
    while True:
        with lock:
            state_copy = dict(latest_state)

        msg = {
            "type": "telemetry",
            "dog_id": dog_id,
            "data": {
                "battery": state_copy["battery"],
                "position": state_copy["position"],
                "orientation": state_copy["orientation"],
                "speed": round(state_copy["speed"], 2),
                "temperature": state_copy["temperature"],
                "gaitType": state_copy["gait_type"],
                "mode": state_copy["mode"],
                "lastSeen": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
        }

        try:
            await ws.send(json.dumps(msg))
        except websockets.ConnectionClosed:
            return

        # 发送 LiDAR 数据 (每秒一次)
        lidar_msg = {
            "type": "lidar_scan",
            "dog_id": dog_id,
            "data": {
                "points": state_copy["lidar_points"],
                "count": len(state_copy["lidar_points"]),
            },
        }
        try:
            await ws.send(json.dumps(lidar_msg))
        except websockets.ConnectionClosed:
            return

        await asyncio.sleep(1)


async def ws_send_queue(ws):
    """从队列中取出 patrol executor 消息并发送到 comm_server。"""
    global _ws_send_queue
    _ws_send_queue = asyncio.Queue()
    while True:
        msg = await _ws_send_queue.get()
        try:
            msg["dog_id"] = dog_id
            await ws.send(json.dumps(msg))
        except websockets.ConnectionClosed:
            return


async def ws_recv(ws, node: Go2BridgeNode):
    """接收来自浏览器的指令并转发给 Go2"""
    while True:
        try:
            raw = await ws.recv()
            msg = json.loads(raw)
        except websockets.ConnectionClosed:
            return

        cmd_type = msg.get("type")
        if cmd_type == "command":
            command = msg.get("command", "")
            print(f"[CMD] Received: {command}")

            # 状态指令映射 (Unitree Sport API, 来自官方 SDK2 sport_api.hpp)
            cmd_map = {
                "recovery_stand": 1006,  # RECOVERYSTAND
                "damp":            1001,  # DAMP
                "balance_stand":   1002,  # BALANCESTAND
            }
            if command == "stop":
                node.stop_velocity()
            elif command in cmd_map:
                node.stop_velocity()
                node.send_sport_command(cmd_map[command])
            elif command == "move_forward":
                node.start_velocity(0.3, 0, 0)
            elif command == "move_left":
                node.start_velocity(0, 0.3, 0)
            elif command == "move_right":
                node.start_velocity(0, -0.3, 0)
            elif command == "rotate_left":
                node.start_velocity(0, 0, 0.4)
            elif command == "rotate_right":
                node.start_velocity(0, 0, -0.4)
            elif command.startswith("gait_"):
                # 步态切换指令 (SDK2: STATICWALK=1061, TROTRUN=1062, ECONOMICGAIT=1063)
                gait_map = {"gait_walk": 1061, "gait_trot": 1062, "gait_climb": 1063}
                api_id = gait_map.get(command)
                if api_id:
                    node.send_sport_command(api_id)

        elif cmd_type == "task_deploy":
            task_id = msg.get("task_id", "")
            waypoints = msg.get("waypoints", [])
            print(f"[TASK] Deploy: task_id={task_id}, waypoints={len(waypoints)}")
            if _patrol_executor:
                _patrol_executor.deploy(task_id, waypoints)
            else:
                print("[TASK] WARN: PatrolExecutor not initialized")

        elif cmd_type == "task_cancel":
            print(f"[TASK] Cancel: {msg}")
            if _patrol_executor:
                _patrol_executor.cancel()
            else:
                print("[TASK] WARN: PatrolExecutor not initialized")


def main():
    global comm_url, dog_id, _patrol_executor

    parser = argparse.ArgumentParser(description="Go2 DDS-Web Bridge")
    parser.add_argument("--comm-url", default="ws://127.0.0.1:8001",
                        help="comm_server WebSocket URL")
    parser.add_argument("--dog-id", default="go2-001",
                        help="Dog identifier")
    parser.add_argument("--nav-mode", default="direct",
                        choices=["nav2", "direct"],
                        help="Navigation mode: nav2 (simulation) or direct (real dog)")
    args = parser.parse_args()
    comm_url = args.comm_url
    dog_id = args.dog_id

    print(f"[Bridge] dog_id={dog_id}, comm_url={comm_url}, nav_mode={args.nav_mode}")

    # 初始化 ROS2
    rclpy.init()
    node = Go2BridgeNode()

    # 创建巡逻执行器
    _patrol_executor = PatrolExecutor(
        ros_node=node,
        send_to_server=_send_to_server,
        nav_mode=args.nav_mode,
    )
    print(f"[Bridge] PatrolExecutor ready: mode={args.nav_mode}")

    # ROS2 spin 线程
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    # WebSocket 循环 (主线程, async)
    def shutdown(sig, frame):
        print("\n[Bridge] Shutting down...")
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)

    print("[Bridge] Starting WebSocket loop...")
    asyncio.run(ws_loop(node))


if __name__ == "__main__":
    main()

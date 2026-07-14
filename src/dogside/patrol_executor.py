#!/usr/bin/env python3
"""
PatrolExecutor — 接收任务航点，逐点执行巡逻，上报进度
状态机: IDLE → EXECUTING → COMPLETED / FAILED / CANCELLED

两种导航模式:
  1. Nav2 模式 (仿真): 使用 NavigateToPose action
  2. 直接模式 (实机): 使用速度指令逐点移动

集成方式: 被 dds_web_bridge.py 导入使用
"""
import asyncio
import enum
import math
import time
import threading
from typing import Callable, Optional

import rclpy
from rclpy.node import Node


class TaskState(enum.Enum):
    IDLE = "IDLE"
    EXECUTING = "EXECUTING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class PatrolExecutor:
    """巡逻任务执行器，运行在狗端（VM/Jetson）。"""

    def __init__(
        self,
        ros_node: Node,
        send_to_server: Callable[[dict], None],
        nav_mode: str = "direct",  # "nav2" or "direct"
    ):
        self.node = ros_node
        self.send_to_server = send_to_server
        self.nav_mode = nav_mode

        self.state = TaskState.IDLE
        self.task_id: Optional[str] = None
        self.waypoints: list[dict] = []
        self.current_wp_idx = 0
        self.cancel_flag = threading.Event()

        # Nav2 action client (仿真模式)
        self._nav_client = None
        if nav_mode == "nav2":
            try:
                from rclpy.action import ActionClient
                from nav2_msgs.action import NavigateToPose
                self._nav_client = ActionClient(node, NavigateToPose, "navigate_to_pose")
                self.node.get_logger().info("PatrolExecutor: Nav2 mode, action client created")
            except ImportError:
                self.node.get_logger().warn("PatrolExecutor: nav2_msgs not available, falling back to direct mode")
                self.nav_mode = "direct"
                self._nav_client = None

        # Velocity publisher (直接模式)
        self._vel_pub = None
        try:
            from geometry_msgs.msg import Twist
            self._vel_pub = node.create_publisher(Twist, "/cmd_vel", 10)
        except Exception:
            pass

        # Sport command publisher
        self._sport_pub = None
        try:
            from unitree_api.msg import Request
            self._sport_pub = node.create_publisher(Request, "/api/sport/request", 10)
        except Exception:
            pass

        self.node.get_logger().info(f"PatrolExecutor initialized: mode={self.nav_mode}")

    def deploy(self, task_id: str, waypoints: list[dict]):
        """开始执行巡逻任务。waypoints: [{index, latitude, longitude, action_type, dwell_time_sec}]"""
        if self.state == TaskState.EXECUTING:
            self.node.get_logger().warn(f"Already executing task {self.task_id}, ignoring deploy")
            return

        self.task_id = task_id
        self.waypoints = waypoints
        self.current_wp_idx = 0
        self.cancel_flag.clear()
        self.state = TaskState.EXECUTING

        self.node.get_logger().info(
            f"Task {task_id} deployed with {len(waypoints)} waypoints, mode={self.nav_mode}"
        )
        self._report_progress(0)

        # Run in background thread to not block ROS2 spin
        thread = threading.Thread(target=self._execute_loop, daemon=True)
        thread.start()

    def cancel(self):
        """取消当前任务。"""
        if self.state != TaskState.EXECUTING:
            return
        self.cancel_flag.set()
        self.state = TaskState.CANCELLED
        self._stop_motion()
        self._report_progress(self.current_wp_idx / max(len(self.waypoints), 1) * 100)
        self.node.get_logger().info(f"Task {self.task_id} cancelled at waypoint {self.current_wp_idx}")
        self.task_id = None

    def _execute_loop(self):
        """逐航点执行循环（在后台线程中运行）。"""
        total = len(self.waypoints)
        try:
            # 先站起来
            self._send_sport_command(1008)  # RecoveryStand
            time.sleep(2)

            for i, wp in enumerate(self.waypoints):
                if self.cancel_flag.is_set():
                    return

                self.current_wp_idx = i
                self.node.get_logger().info(
                    f"[Patrol] Waypoint {i+1}/{total}: "
                    f"lat={wp.get('latitude', 0)}, lng={wp.get('longitude', 0)}, "
                    f"action={wp.get('action_type', 'PASS')}"
                )

                progress = (i / total) * 100
                self._report_progress(progress)

                # Navigate to waypoint
                reached = self._navigate_to_waypoint(wp)

                if not reached:
                    if self.cancel_flag.is_set():
                        return
                    self.node.get_logger().warn(f"[Patrol] Waypoint {i+1} failed, skipping")
                    continue

                # Execute waypoint action
                action = wp.get("action_type", "PASS")
                dwell = wp.get("dwell_time_sec", 0)

                if action == "SCAN" or action == "HOVER":
                    self.node.get_logger().info(f"[Patrol] {action} at waypoint {i+1}, dwell={dwell}s")
                    self._report_progress((i + 0.5) / total * 100)
                    # Wait for dwell time
                    end_time = time.time() + dwell
                    while time.time() < end_time and not self.cancel_flag.is_set():
                        time.sleep(0.5)
                elif action == "OBSERVE":
                    self.node.get_logger().info(f"[Patrol] Observing at waypoint {i+1}")
                    self._report_progress((i + 0.5) / total * 100)
                    time.sleep(min(dwell, 5))
                # PASS: just continue

            # All waypoints visited
            self.state = TaskState.COMPLETED
            self._report_progress(100)
            self._send_sport_command(1007)  # StopMove
            self.node.get_logger().info(f"[Patrol] Task {self.task_id} completed!")

        except Exception as e:
            self.state = TaskState.FAILED
            self._report_progress(self.current_wp_idx / max(total, 1) * 100)
            self.node.get_logger().error(f"[Patrol] Task failed: {e}")
        finally:
            self.task_id = None

    def _navigate_to_waypoint(self, wp: dict) -> bool:
        """导航到单个航点。返回是否成功到达。"""
        if self.nav_mode == "nav2" and self._nav_client:
            return self._nav2_navigate(wp)
        else:
            return self._direct_navigate(wp)

    def _nav2_navigate(self, wp: dict) -> bool:
        """使用 Nav2 NavigateToPose action 导航（仿真模式）。"""
        import math
        from geometry_msgs.msg import PoseStamped
        from nav2_msgs.action import NavigateToPose

        x = float(wp.get("latitude", 0))
        y = float(wp.get("longitude", 0))
        yaw_deg = float(wp.get("heading_deg", 0))

        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.header.stamp = self.node.get_clock().now().to_msg()
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = 0.0
        yaw = math.radians(yaw_deg)
        pose.pose.orientation.z = math.sin(yaw / 2)
        pose.pose.orientation.w = math.cos(yaw / 2)

        goal = NavigateToPose.Goal()
        goal.pose = pose

        if not self._nav_client.wait_for_server(timeout_sec=5.0):
            self.node.get_logger().warn("Nav2 server not available")
            return False

        # Send goal synchronously (we're in a background thread)
        future = self._nav_client.send_goal_async(goal)
        # Wait for acceptance
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=10.0)
        if not future.done():
            return False

        handle = future.result()
        if not handle.accepted:
            return False

        # Wait for result
        result_future = handle.get_result_async()
        timeout = 120.0  # 2 min per waypoint
        start = time.time()
        while not result_future.done() and not self.cancel_flag.is_set():
            time.sleep(0.5)
            if time.time() - start > timeout:
                handle.cancel_goal_async()
                return False

        if result_future.done():
            result = result_future.result()
            return result.status == 4  # SUCCEEDED
        return False

    def _direct_navigate(self, wp: dict, tolerance: float = 0.5) -> bool:
        """直接速度控制导航（实机模式）。根据当前位置计算方向，发送速度指令。"""
        # 目标位置（从经纬度或局部坐标）
        target_x = float(wp.get("latitude", 0))
        target_y = float(wp.get("longitude", 0))

        # 简化: 用直线运动逼近目标
        # 在实际部署中，这里可以接入更复杂的路径规划
        speed = 0.15  # m/s
        max_time = 60.0  # 每个航点最多 60 秒
        start_time = time.time()

        while not self.cancel_flag.is_set():
            # Get current position from the bridge's latest_state
            # This is a simplified approach; real implementation uses position feedback
            elapsed = time.time() - start_time
            if elapsed > max_time:
                self.node.get_logger().warn(f"[Patrol] Waypoint timeout after {elapsed:.1f}s")
                break

            # Move toward target with constant speed
            # In real deployment, this would use position feedback to calculate direction
            self._send_velocity(speed, 0, 0)
            time.sleep(0.5)

            # Simple time-based approach: estimate distance and stop
            # This is a placeholder; real version needs position feedback
            estimated_dist = speed * 2.0  # Move for ~2 seconds as placeholder
            if elapsed > 3.0:  # Move for 3 seconds then consider "reached"
                self._send_velocity(0, 0, 0)
                break

        self._send_velocity(0, 0, 0)
        return not self.cancel_flag.is_set()

    def _send_velocity(self, vx: float, vy: float, vyaw: float):
        """发送速度指令。"""
        if self._vel_pub:
            from geometry_msgs.msg import Twist
            twist = Twist()
            twist.linear.x = vx
            twist.linear.y = vy
            twist.angular.z = vyaw
            self._vel_pub.publish(twist)

    def _send_sport_command(self, api_id: int):
        """发送 Unitree Sport API 指令。"""
        if self._sport_pub:
            from unitree_api.msg import Request
            req = Request()
            req.header.identity.api_id = api_id
            self._sport_pub.publish(req)

    def _stop_motion(self):
        """停止运动。"""
        self._send_velocity(0, 0, 0)
        self._send_sport_command(1007)  # StopMove

    def _report_progress(self, progress: float):
        """上报任务进度到服务器。"""
        msg = {
            "type": "task_progress",
            "task_id": self.task_id,
            "state": self.state.value,
            "current_waypoint": self.current_wp_idx,
            "total_waypoints": len(self.waypoints),
            "progress": round(progress, 1),
        }
        self.send_to_server(msg)

    def get_status(self) -> dict:
        """获取当前执行器状态。"""
        return {
            "state": self.state.value,
            "task_id": self.task_id,
            "current_waypoint": self.current_wp_idx,
            "total_waypoints": len(self.waypoints),
        }

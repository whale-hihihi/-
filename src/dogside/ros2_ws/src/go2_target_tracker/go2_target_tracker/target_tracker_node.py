#!/usr/bin/env python3
"""目标追踪 + Yaw 自转控制 ROS2 节点。

订阅 go2_dynamic_detector 的 /dynamic_clusters (MarkerArray) 和 Go2 的
/sportmodestate，计算每帧目标的 3D 坐标、距离、方位角，发布 /target_3d 供
multimodal_fusion_node 消费；同时驱动 YawController FSM，在检测到侧后方目标时
通过 Sport API 发送旋转指令、使狗头传感器对准入侵者。

架构：
    /dynamic_clusters ──► 解析 centroid (x,y,z) ──┐
    /sportmodestate    ──► 获取 pose + yaw ──────┤
                                                   ├──► /target_3d (Target3DArray)
                                                   ├──► /api/sport/request (Yaw 旋转)
                                                   └──► 日志输出

用法：
    ros2 run go2_target_tracker target_tracker_node
    ros2 run go2_target_tracker target_tracker_node --ros-args \
        -p fov_half_angle_deg:=45.0 -p rotate_angular_speed:=0.8
"""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from visualization_msgs.msg import Marker, MarkerArray
from unitree_go.msg import SportModeState
from unitree_api.msg import Request

# 同包导入
from go2_target_tracker.geometry_utils import (
    compute_azimuth,
    compute_distance,
    is_in_forward_fov,
)
from go2_target_tracker.yaw_controller import YawCommand, YawController, YawState

# ── 尝试导入自定义消息（需先 colcon build go2_patrol_msgs）──
try:
    from go2_patrol_msgs.msg import Target3D, Target3DArray
    _HAS_NATIVE_MSG = True
except ImportError:
    _HAS_NATIVE_MSG = False
    # 降级：用 std_msgs/String + JSON（无需编译消息包）
    from std_msgs.msg import String

FRAME_ID = "odom"


class TargetTrackerNode(Node):
    """目标追踪 + Yaw 控制 ROS2 节点。"""

    def __init__(self) -> None:
        super().__init__("target_tracker_node")

        # ── 声明参数 ──
        self.declare_parameter("fov_half_angle_deg", 60.0)
        self.declare_parameter("align_tolerance_deg", 10.0)
        self.declare_parameter("rotate_angular_speed", 0.5)
        self.declare_parameter("max_rotate_duration_s", 5.0)
        self.declare_parameter("cooldown_duration_s", 3.0)
        self.declare_parameter("min_trigger_distance_m", 0.5)

        p = lambda name: self.get_parameter(name).value

        # ── YawController（纯逻辑）──
        self.yaw_ctrl = YawController(
            fov_half_angle_deg=float(p("fov_half_angle_deg")),
            align_tolerance_deg=float(p("align_tolerance_deg")),
            rotate_angular_speed=float(p("rotate_angular_speed")),
            max_rotate_duration_s=float(p("max_rotate_duration_s")),
            cooldown_duration_s=float(p("cooldown_duration_s")),
            min_trigger_distance_m=float(p("min_trigger_distance_m")),
        )
        self.fov_half_angle_deg = self.yaw_ctrl.fov_half_angle_deg

        # ── 机器人状态缓存 ──
        self._robot_x: float = 0.0
        self._robot_y: float = 0.0
        self._robot_yaw: float = 0.0

        # ── 订阅 ──
        # /dynamic_clusters: MarkerArray，来自 go2_dynamic_detector
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._clusters_sub = self.create_subscription(
            MarkerArray, "/dynamic_clusters", self._on_clusters, reliable_qos
        )

        # /sportmodestate: SportModeState，来自 Go2 SDK
        best_effort_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._sport_sub = self.create_subscription(
            SportModeState, "/sportmodestate", self._on_sport, best_effort_qos
        )

        # ── 发布 ──
        # /target_3d: 3D 目标坐标，供 multimodal_fusion_node 消费
        if _HAS_NATIVE_MSG:
            self._target_pub = self.create_publisher(
                Target3DArray, "/target_3d", 10
            )
            self.get_logger().info("使用原生 Target3DArray 消息发布 /target_3d")
        else:
            self._target_pub = self.create_publisher(
                String, "/target_3d", 10
            )
            self.get_logger().info(
                "go2_patrol_msgs 未构建，降级为 std_msgs/String + JSON 发布 /target_3d"
            )

        # /api/sport/request: Unitree Sport API 指令
        self._sport_pub = self.create_publisher(Request, "/api/sport/request", 10)

        self.get_logger().info(
            f"TargetTracker 已启动 | FOV=±{self.fov_half_angle_deg:.0f}° "
            f"YawSpeed={self.yaw_ctrl.rotate_angular_speed:.1f}rad/s "
            f"Cooldown={self.yaw_ctrl.cooldown_duration_s:.1f}s"
        )

    # ─────────────────────────────────────
    # 回调
    # ─────────────────────────────────────
    def _on_sport(self, msg: SportModeState) -> None:
        """缓存机器人 pose 和朝向。"""
        self._robot_x = float(msg.position[0])
        self._robot_y = float(msg.position[1])
        # yaw = rpy[2]（弧度，ZYX 欧拉角）
        if msg.imu_state:
            self._robot_yaw = float(msg.imu_state.rpy[2])
        else:
            self._robot_yaw = 0.0

    def _on_clusters(self, msg: MarkerArray) -> None:
        """收到聚类数据：解析 centroid → 计算空间属性 → 发布 /target_3d → 驱动 Yaw FSM。"""
        now = time.time()
        clusters = self._parse_markers(msg)

        if not clusters:
            # 无聚类 → 发布空目标列表，清理状态
            self._publish_targets([], msg.header.stamp.sec)
            # 空帧仍然更新 FSM（保持连贯）
            cmd = self.yaw_ctrl.update([], self._robot_yaw, now)
            self._exec_yaw(cmd)
            return

        # 1) 对每个聚类计算空间属性
        targets: list[dict[str, Any]] = []
        for c in clusters:
            dist = compute_distance(
                self._robot_x, self._robot_y,
                c["x"], c["y"],
            )
            az = compute_azimuth(
                self._robot_x, self._robot_y, self._robot_yaw,
                c["x"], c["y"],
            )
            targets.append({
                "x": c["x"],
                "y": c["y"],
                "z": c.get("z", 0.0),
                "distance": round(dist, 3),
                "azimuth": round(az, 4),
                "size": c.get("size", 0.0),
                "n_points": c.get("n_points", 0),
                "in_forward_fov": is_in_forward_fov(az, self.fov_half_angle_deg),
            })

        # 2) 发布 /target_3d
        self._publish_targets(targets, msg.header.stamp.sec)

        # 3) 驱动 Yaw FSM
        cmd = self.yaw_ctrl.update(targets, self._robot_yaw, now)
        self._exec_yaw(cmd)

        # 调试日志
        n_in_fov = sum(1 for t in targets if t["in_forward_fov"])
        n_out_fov = len(targets) - n_in_fov
        if targets:
            self.get_logger().debug(
                f"targets={len(targets)} in_fov={n_in_fov} out_fov={n_out_fov} "
                f"yaw_state={self.yaw_ctrl.state.value}"
            )

    # ─────────────────────────────────────
    # MarkerArray 解析
    # ─────────────────────────────────────
    @staticmethod
    def _parse_markers(msg: MarkerArray) -> list[dict[str, float]]:
        """从 MarkerArray 提取聚类 centroid。

        每个聚类对应一对 CUBE (id=i*2) + TEXT (id=i*2+1)。
        只处理 CUBE marker（ns="dynamic_clusters"，action=ADD）。

        Returns:
            [{"x", "y", "z", "size", "n_points"}, ...]
        """
        clusters: list[dict[str, float]] = []
        for m in msg.markers:
            if m.ns != "dynamic_clusters":
                continue
            if m.action != Marker.ADD:
                continue
            if m.type != Marker.CUBE:
                continue

            # 提取 n_points 从 id 推算（和 TEXT marker 配对）
            # TEXT marker id = CUBE id + 1，但这里我们直接从 scale 反推足够
            n_points = 0
            # 尝试从后面的 TEXT marker 获取 pts 信息
            text_id = m.id + 1
            for t in msg.markers:
                if t.id == text_id and t.type == Marker.TEXT_VIEW_FACING:
                    pts_match = re.search(r"\((\d+)pts\)", t.text or "")
                    if pts_match:
                        n_points = int(pts_match.group(1))
                    break

            clusters.append({
                "x": float(m.pose.position.x),
                "y": float(m.pose.position.y),
                "z": float(m.pose.position.z),
                "size": float(max(m.scale.x, m.scale.y, m.scale.z)),
                "n_points": n_points,
            })

        return clusters

    # ─────────────────────────────────────
    # 发布 /target_3d
    # ─────────────────────────────────────
    def _publish_targets(
        self, targets: list[dict[str, Any]], stamp_sec: int
    ) -> None:
        """发布目标 3D 数据。支持原生消息或 JSON 降级。"""
        if _HAS_NATIVE_MSG:
            self._publish_native(targets, stamp_sec)
        else:
            self._publish_json(targets)

    def _publish_native(
        self, targets: list[dict[str, Any]], stamp_sec: int
    ) -> None:
        """发布原生 Target3DArray 消息。"""
        from builtin_interfaces.msg import Time as RosTime
        from std_msgs.msg import Header as RosHeader

        msg = Target3DArray()
        msg.header = RosHeader(
            stamp=RosTime(sec=stamp_sec, nanosec=0),
            frame_id=FRAME_ID,
        )
        for t in targets:
            td = Target3D()
            td.x = float(t["x"])
            td.y = float(t["y"])
            td.z = float(t["z"])
            td.distance = float(t["distance"])
            td.azimuth = float(t["azimuth"])
            td.size = float(t["size"])
            td.n_points = int(t["n_points"])
            td.in_forward_fov = bool(t["in_forward_fov"])
            msg.targets.append(td)

        self._target_pub.publish(msg)

    def _publish_json(self, targets: list[dict[str, Any]]) -> None:
        """降级：发布 JSON 字符串到 /target_3d。"""
        payload = {
            "targets": [
                {
                    "x": t["x"],
                    "y": t["y"],
                    "z": t["z"],
                    "distance": t["distance"],
                    "azimuth": t["azimuth"],
                    "size": t["size"],
                    "n_points": t["n_points"],
                    "in_forward_fov": t["in_forward_fov"],
                }
                for t in targets
            ],
        }
        self._target_pub.publish(String(data=json.dumps(payload)))

    # ─────────────────────────────────────
    # Yaw 指令执行
    # ─────────────────────────────────────
    def _exec_yaw(self, cmd: YawCommand) -> None:
        """执行 YawController 产出的指令。"""
        if cmd.stop:
            self._send_stop_move()
            return

        if cmd.angular_z == 0.0:
            return  # 无动作

        self._send_rotate(cmd.angular_z)
        if cmd.state != self.yaw_ctrl.state:
            self.get_logger().info(
                f"Yaw FSM: {cmd.state.value} → target_azimuth={self.yaw_ctrl.target_azimuth:.2f}rad"
            )

    def _send_rotate(self, angular_z: float) -> None:
        """发送旋转指令（Sport API Move, api_id=1008，仅 z 非零）。"""
        req = Request()
        req.header.identity.api_id = 1008
        req.parameter = json.dumps({"x": 0.0, "y": 0.0, "z": float(angular_z)})
        self._sport_pub.publish(req)

    def _send_stop_move(self) -> None:
        """发送停止指令（Sport API StopMove, api_id=1003）。"""
        req = Request()
        req.header.identity.api_id = 1003
        self._sport_pub.publish(req)
        self.get_logger().info("Yaw FSM: STOP (目标已对齐或超时)")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TargetTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

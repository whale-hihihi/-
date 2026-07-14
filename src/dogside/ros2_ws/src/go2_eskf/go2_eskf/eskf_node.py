#!/usr/bin/env python3
"""ESKF ROS2 包装节点 — 多源传感器 3D 目标位姿估计。

订阅:
    /target_3d (Target3DArray) — LiDAR 3D 聚类中心
    /camera/image_raw (Image) — RGB 帧（视觉 bbox 重投影待上游 YOLO 输出）
    /depth/image_raw (Image) — 单目深度图

发布:
    /target_tracked_3d (TrackingCommand) — ESKF 滤波后的 3D 位姿
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from go2_patrol_msgs.msg import Target3DArray, TrackingCommand

import numpy as np
import sys, os, time

# 把 multimodal_auth 纳入 import 路径
_HERE = os.path.dirname(os.path.abspath(__file__))
_MULTIMODAL = os.path.join(_HERE, "..", "..", "..", "..", "multimodal_auth")
if os.path.isdir(_MULTIMODAL) and _MULTIMODAL not in sys.path:
    sys.path.insert(0, _MULTIMODAL)

from models.filtering.eskf import ErrorStateKalmanFilter, MeasurementBuffer, ESKFState


class ESKFNode(Node):
    """ESKF ROS2 包装节点。"""

    def __init__(self):
        super().__init__("go2_eskf")

        # ── 参数 ──
        self.declare_parameter("update_rate_hz", 30)
        self.declare_parameter("camera_topic", "/camera/image_raw")
        self.declare_parameter("depth_topic", "/depth/image_raw")
        self.declare_parameter("target_3d_topic", "/target_3d")
        self.declare_parameter("camera_fx", 700.0)
        self.declare_parameter("camera_fy", 700.0)
        self.declare_parameter("camera_cx", 320.0)
        self.declare_parameter("camera_cy", 240.0)

        fx = self.get_parameter("camera_fx").value
        fy = self.get_parameter("camera_fy").value
        cx = self.get_parameter("camera_cx").value
        cy = self.get_parameter("camera_cy").value
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        self._eskf = ErrorStateKalmanFilter(camera_intrinsics=K)
        self._buffer = MeasurementBuffer(max_size=200)

        # ── 订阅 ──
        self._sub_target = self.create_subscription(
            Target3DArray,
            self.get_parameter("target_3d_topic").value,
            self._on_target_3d,
            10,
        )
        self._sub_rgb = self.create_subscription(
            Image,
            self.get_parameter("camera_topic").value,
            self._on_rgb,
            10,
        )
        self._sub_depth = self.create_subscription(
            Image,
            self.get_parameter("depth_topic").value,
            self._on_depth,
            10,
        )

        # ── 发布 ──
        self._pub_tracked = self.create_publisher(TrackingCommand, "/target_tracked_3d", 10)

        # ── 定时器 ──
        rate = self.get_parameter("update_rate_hz").value
        self._timer = self.create_timer(1.0 / rate, self._update_loop)

        self._latest_rgb_timestamp: float = 0.0
        self._latest_depth_timestamp: float = 0.0

        self.get_logger().info("ESKF node started (Phase 3)")

    def _on_target_3d(self, msg: Target3DArray):
        t = time.time()
        for target in msg.targets:
            self._buffer.add("lidar", {
                "position": np.array([target.x, target.y, target.z]),
            }, timestamp=t)

    def _on_rgb(self, msg: Image):
        self._latest_rgb_timestamp = time.time()

    def _on_depth(self, msg: Image):
        self._latest_depth_timestamp = time.time()

    def _update_loop(self):
        t_now = time.time()
        t_last = self._eskf._t_last_update if self._eskf._t_last_update > 0 else t_now - 0.1

        measurements = self._buffer.drain(t_last, t_now)
        has_measurement = False
        for m in measurements:
            try:
                if m.sensor_type == "lidar":
                    self._eskf.update_lidar(m.data["position"], m.timestamp)
                elif m.sensor_type == "vision":
                    self._eskf.update_vision(m.data["bbox_center"], m.timestamp)
                elif m.sensor_type == "depth":
                    self._eskf.update_depth(m.data["depth_value"], m.timestamp)
                has_measurement = True
            except Exception as e:
                self.get_logger().warn(f"ESKF update failed ({m.sensor_type}): {e}")

        if not has_measurement:
            dt = t_now - t_last
            if 0.0 < dt < 1.0:
                self._eskf.predict(dt)
            self._eskf.mark_miss()

        # 发布状态
        state: ESKFState = self._eskf.get_state()
        cmd = TrackingCommand()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = "odom"
        cmd.position = state.position.tolist()
        cmd.velocity = state.velocity.tolist()
        cmd.covariance = self._eskf.P[0:6, 0:6].ravel().tolist()
        cmd.distance = state.distance
        cmd.azimuth = state.azimuth
        cmd.is_tracking = state.is_tracking
        cmd.track_id = state.track_id or ""

        self._pub_tracked.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = ESKFNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

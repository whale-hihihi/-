#!/usr/bin/env python3
"""Depth Anything V2 ROS2 包装节点 — 单目深度估计。

订阅:
    /camera/image_raw (Image) — RGB 帧

发布:
    /depth/image_raw (Image, 32FC1) — 相对深度图
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import numpy as np
import sys, os

_HERE = os.path.dirname(os.path.abspath(__file__))
_MULTIMODAL = os.path.join(_HERE, "..", "..", "..", "..", "multimodal_auth")
if os.path.isdir(_MULTIMODAL) and _MULTIMODAL not in sys.path:
    sys.path.insert(0, _MULTIMODAL)


class DepthNode(Node):
    """Depth Anything V2 ROS2 包装节点。"""

    def __init__(self):
        super().__init__("go2_depth")

        self.declare_parameter("model_path", "models/depth_anything_v2_vits.onnx")
        self.declare_parameter("backend", "onnx")
        self.declare_parameter("camera_topic", "/camera/image_raw")
        self.declare_parameter("publish_rate_hz", 15.0)

        self._bridge = CvBridge()
        self._latest_rgb: np.ndarray | None = None

        self._sub = self.create_subscription(
            Image,
            self.get_parameter("camera_topic").value,
            self._on_rgb,
            10,
        )
        self._pub = self.create_publisher(Image, "/depth/image_raw", 10)

        # 惰性加载模型（首次推理时）
        self._model = None
        self._cal = None

        rate = self.get_parameter("publish_rate_hz").value
        self._timer = self.create_timer(1.0 / rate, self._publish_depth)

        self.get_logger().info("Depth node started (Phase 3)")

    def _on_rgb(self, msg: Image):
        try:
            self._latest_rgb = self._bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception:
            pass

    def _publish_depth(self):
        if self._latest_rgb is None:
            return

        # 惰性初始化模型
        if self._model is None:
            try:
                from models.depth.depth_anything_v2 import DepthAnythingV2
                self._model = DepthAnythingV2(
                    model_path=self.get_parameter("model_path").value,
                    backend=self.get_parameter("backend").value,
                )
                self.get_logger().info("Depth Anything V2 model loaded")
            except Exception as e:
                self.get_logger().warn(f"Depth model not available: {e}")
                return

        if not self._model.is_ready():
            return

        try:
            depth_rel = self._model.infer(self._latest_rgb)

            # 发布为 32FC1 编码的 Image
            depth_msg = self._bridge.cv2_to_imgmsg(depth_rel, encoding="32FC1")
            depth_msg.header.stamp = self.get_clock().now().to_msg()
            depth_msg.header.frame_id = "camera_optical_frame"
            self._pub.publish(depth_msg)
        except Exception as e:
            self.get_logger().warn(f"Depth inference failed: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = DepthNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

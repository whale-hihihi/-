#!/usr/bin/env python3
"""LiDAR 防区入侵检测节点。

订阅 odom 帧点云（默认 /dynamic_points，前端 go2_dynamic_detector 背景差分后的
动点；前端未运行时可 --topic point_cloud2 回退直连 go2_ros2_sdk 原始流），做高度
带过滤→栅格聚类→人体尺寸过滤→跨帧跟踪确认→围栏判定，命中 forbidden/restricted
围栏即向 comm_server 发 detection（class_label="person"），由 comm_server 既有
管线自动分类+告警。

架构：rclpy.spin 跑在守护线程，WebSocket 客户端跑在另一守护线程（asyncio），
跨线程用线程安全的 queue.Queue 传递上报消息。与 dds_web_bridge 并存，互不干扰。

注意：comm_server 会用注册 client_id 覆盖 msg.dog_id，故必须注册为
"<dog_id>-lidar"——注册成裸 dog_id 会顶掉 dds_web_bridge 的连接、导致指令送不到狗。

用法：
  ros2 run go2_lidar_intrusion intrusion_detector \
      --comm-url ws://127.0.0.1:8001 --dog-id go2-001 \
      --fence-path /path/to/fences --topic dynamic_points
"""
from __future__ import annotations

import argparse
import asyncio
import json
import queue
import signal
import sys
import threading
import time

import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py.point_cloud2 import read_points
except ImportError as e:  # 无 ROS2 环境无法运行本节点（纯算法模块仍可单测）
    print(f"需要 ROS2 环境：{e}", file=sys.stderr)
    raise

try:
    import websockets
except ImportError:
    print("pip3 install websockets", file=sys.stderr)
    sys.exit(1)

from .fence_geo import FenceSet
from .tracker import Tracker
from .detector import LidarIntrusionDetector


class LidarIntrusionNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("go2_lidar_intrusion")
        self.args = args

        fence = FenceSet.load(args.fence_path) if args.fence_path else FenceSet()
        self.get_logger().info(
            f"loaded {len(fence.fences)} fence(s) from {args.fence_path or '<none>'}"
        )
        tracker = Tracker(
            gate_m=args.gate_m, min_hits=args.min_hits, max_misses=args.max_misses
        )
        self.detector = LidarIntrusionDetector(
            fence_set=fence,
            tracker=tracker,
            z_min=args.z_min, z_max=args.z_max, range_max=args.range_max,
            cell=args.cell, min_pts=args.min_pts,
            size_min=args.size_min, size_max=args.size_max,
        )

        self._out: queue.Queue = queue.Queue(maxsize=8)
        self._active_tids: set[int] = set()

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(PointCloud2, args.topic, self._on_cloud, qos)
        self.get_logger().info(
            f"subscribed {args.topic}; comm={args.comm_url}; dog={args.dog_id}"
        )

    # ── 回调（spin 线程）──
    def _on_cloud(self, msg: PointCloud2) -> None:
        t_recv = time.time()
        try:
            raw = list(read_points(msg, field_names=("x", "y", "z"), skip_nans=True))
        except Exception as e:  # noqa: BLE001
            self.get_logger().debug(f"read_points failed: {e}")
            return
        pts = np.asarray(raw, dtype=np.float64).reshape(-1, 3)
        intrusions = self.detector.process(pts)
        self._report(intrusions, t_recv)

    def _report(self, intrusions: list, t_recv: float) -> None:
        """边沿触发：仅当入侵目标集合变化时上报，避免告警洪泛。

        - 入侵出现/消失/增减 → 立即发 detection（空列表代表清空，前端消标记）
        - 持续存在且不变 → 不重发（comm_server 对每条 HIGH detection 都会新建 alert）
        """
        cur_tids = {i.track_id for i in intrusions}
        if cur_tids == self._active_tids:
            return
        self._active_tids = cur_tids

        dets = [
            {
                "class_id": 0,
                "class_label": "person",
                "confidence": self.args.confidence,
                "track_id": i.track_id,
                "fence": i.fence_name,
                "level": i.level,
                "position": {"x": i.x, "y": i.y},
            }
            for i in intrusions
        ]
        msg = {
            "type": "detection",
            "dog_id": self.args.dog_id,
            "data": {
                "inference_ms": round((time.time() - t_recv) * 1000, 1),
                "frame_timestamp": t_recv,
                "detections": dets,
            },
        }
        self._enqueue(msg)

    def _enqueue(self, msg: dict) -> None:
        try:
            self._out.put_nowait(msg)
        except queue.Full:
            try:  # 队列满则丢最旧，保留最新状态
                self._out.get_nowait()
                self._out.put_nowait(msg)
            except queue.Empty:
                pass


async def _ws_run(args: argparse.Namespace, out_q: queue.Queue, stop_evt: threading.Event) -> None:
    """WebSocket 客户端循环（守护线程内 asyncio）。"""
    client_id = f"{args.dog_id}-lidar"
    while not stop_evt.is_set():
        try:
            async with websockets.connect(args.comm_url, ping_interval=20) as ws:
                await ws.send(json.dumps({
                    "type": "register",
                    "client_type": "dog",
                    "client_id": client_id,
                }))
                ack = await ws.recv()
                print(f"[LIDAR] registered as {client_id}: {ack}")
                while not stop_evt.is_set():
                    try:
                        msg = await asyncio.to_thread(out_q.get, True, 0.5)
                    except queue.Empty:
                        continue
                    await ws.send(json.dumps(msg))
                    tag = "CLEAR" if not msg["data"]["detections"] else f"{len(msg['data']['detections'])} intruder(s)"
                    print(f"[LIDAR] sent detection: {tag}")
        except (ConnectionRefusedError, websockets.ConnectionClosed, OSError) as e:
            print(f"[LIDAR] ws error: {e}, retry in 3s")
            await asyncio.sleep(3)


def main() -> None:
    p = argparse.ArgumentParser(description="Go2 LiDAR 防区入侵检测")
    p.add_argument("--comm-url", default="ws://127.0.0.1:8001", help="comm_server WebSocket URL")
    p.add_argument("--dog-id", default="go2-001")
    p.add_argument("--topic", default="dynamic_points",
                   help="订阅的点云话题；默认 dynamic_points（前端 go2_dynamic_detector 背景差分后的动点）。"
                        "前端未运行时可回退 point_cloud2 直连 go2_ros2_sdk 原始点云（无背景差分，误报更多）")
    p.add_argument("--fence-path", default="", help="围栏 GeoJSON 文件或目录")
    p.add_argument("--confidence", type=float, default=0.85,
                   help="detection 置信度；×0.7≥0.5 → HIGH 自动告警，需 ≥0.714")
    # 检测参数
    p.add_argument("--z-min", type=float, default=0.3)
    p.add_argument("--z-max", type=float, default=1.8)
    p.add_argument("--range-max", type=float, default=12.0)
    p.add_argument("--cell", type=float, default=0.15, help="聚类栅格边长(米)")
    p.add_argument("--min-pts", type=int, default=8)
    p.add_argument("--size-min", type=float, default=0.3)
    p.add_argument("--size-max", type=float, default=1.0)
    # 跟踪参数
    p.add_argument("--gate-m", type=float, default=0.6)
    p.add_argument("--min-hits", type=int, default=3, help="确认所需连续命中帧数")
    p.add_argument("--max-misses", type=int, default=2)
    args = p.parse_args()

    rclpy.init()
    node = LidarIntrusionNode(args)

    stop_evt = threading.Event()
    ws_thread = threading.Thread(
        target=lambda: asyncio.run(_ws_run(args, node._out, stop_evt)),
        daemon=True,
    )
    ws_thread.start()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    def shutdown(_sig, _frame):
        print("\n[LIDAR] shutting down...")
        stop_evt.set()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    try:
        while not stop_evt.is_set():
            time.sleep(0.5)
    except KeyboardInterrupt:
        stop_evt.set()
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()

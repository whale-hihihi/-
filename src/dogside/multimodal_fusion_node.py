#!/usr/bin/env python3
"""
多模态融合节点 — 在狗端本地计算 步态/人脸/体型/热成像/着装 五模态分数 + 融合分，
通过 WebSocket 把 `multimodal_score` 消息推送给 comm_server（与 telemetry/detection 同一通道）。

为什么在狗端算：RGB 帧 / 热成像帧 / IMU 步态序列等原始数据只在狗端本地可得，
转发到服务器不现实；融合结果只是一个标量 + 5 个模态分 + best_match，只需这个结果进 Web。

设计：
  - face / body 复用本目录 face_body_features（ArcFace + 身体横纵比，已在 Go2 跑通）。
  - gait / thermal / dress 复用 multimodal_auth（OpenGait 步态 / 热成像 / 着装过滤）。
  - 各模态分数写入 multimodal_auth 的 Blackboard；FusionScorer 加权融合得 s_total。
  - 缺失模态 → 该分置 None，融合时按归一化权重处理（与 fusion_scorer.compute_total 语义一致）。

用法：
  # 实机（订阅 ROS 话题，跑真实推理）
  python3 multimodal_fusion_node.py --comm-url ws://VM_IP:8001 --dog-id go2-001

  # Mock 模式（不需要 ROS/传感器/模型，产出合理分数，用于打通 comm_server→前端链路联调）
  python3 multimodal_fusion_node.py --mock --dog-id go2-001

依赖：websockets。实机模式另需 rclpy / cv_bridge / onnxruntime / insightface / torch。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

# 把本目录与 multimodal_auth 纳入 import 路径
_HERE = os.path.dirname(os.path.abspath(__file__))
for p in (_HERE, os.path.join(_HERE, "multimodal_auth")):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import websockets
except ImportError:
    print("ERROR: websockets 未安装。pip3 install websockets")
    sys.exit(1)

# multimodal_auth 的 Blackboard + FusionScorer（弱依赖：实机/mock 都用）
_blackboard = None
_scorer = None
try:
    from src.data.interfaces.blackboard_interface import get_blackboard, write_feature  # type: ignore
    from src.business.fusion_engine.fusion_scorer import FusionScorer  # type: ignore
    _blackboard = get_blackboard()
    _scorer = FusionScorer(_blackboard)
except Exception as e:  # multimodal_auth 不可用时仍可跑 mock（不融合，直接发预设分）
    print(f"[WARN] multimodal_auth 未就绪（{e}），将使用独立评分路径")

# face/body（实机推理用，按需导入）
_FACE_EXT = None
try:
    from face_embedding import FaceEmbeddingExtractor  # type: ignore
    from body_ratio import BodyRatioExtractor  # type: ignore
    _FACE_EXT = (FaceEmbeddingExtractor, BodyRatioExtractor)
except Exception:
    pass

# modality 常量（与 multimodal_auth ALL_MODALITIES 对齐）
M_FACE, M_BODY, M_GAIT, M_THERMAL, M_DRESS = "face", "body", "gait", "thermal", "dress"


class MultimodalFusionNode:
    """多模态融合生产者。mock=True 时不依赖 ROS/传感器。"""

    def __init__(self, comm_url: str, dog_id: str, mock: bool = False,
                 camera_topic: str = "/camera/image_raw",
                 thermal_topic: str = "/thermal/image_raw"):
        self.comm_url = comm_url
        self.dog_id = dog_id
        self.mock = mock
        self.camera_topic = camera_topic
        self.thermal_topic = thermal_topic

        # WhitelistMatcher 初始化（Task 3.1）
        self._wl = None
        self._init_whitelist_matcher()
        self._send_queue: asyncio.Queue | None = None
        self._ext = None  # face/body 提取器实例（实机）

        # 实机模式尝试初始化 ROS 节点
        self.node = None
        if not mock:
            self._init_ros()

    def _init_whitelist_matcher(self):
        """初始化白名单级联检索匹配器（Task 3.1）。"""
        try:
            from src.business.whitelist_management.matcher import WhitelistMatcher
            self._wl = WhitelistMatcher(blackboard=_blackboard)
            # 尝试从磁盘加载预建 HNSW 索引
            try:
                from src.data.interfaces.config import WHITELIST_DATA_DIR
                import os as _os
                if _os.path.isdir(WHITELIST_DATA_DIR):
                    for modality in ["face", "body", "gait", "thermal"]:
                        idx = self._wl._indexes.get(modality) if hasattr(self._wl, '_indexes') else None
                        if idx is not None and hasattr(idx, "load"):
                            idx.load(_os.path.join(WHITELIST_DATA_DIR, f"{modality}_index.pkl"))
                    print(f"[INFO] WhitelistMatcher 已就绪（索引目录: {WHITELIST_DATA_DIR}）")
            except Exception:
                print("[INFO] WhitelistMatcher 已就绪（空索引，待注册白名单人员）")
        except Exception as e:
            print(f"[WARN] WhitelistMatcher 未就绪（{e}），best_match 置空")

    # ── ROS 初始化（实机）──
    def _init_ros(self):
        try:
            import rclpy  # type: ignore
            from rclpy.node import Node  # type: ignore
            from sensor_msgs.msg import Image  # type: ignore
            from cv_bridge import CvBridge  # type: ignore
            from unitree_go.msg import SportModeState  # type: ignore
        except Exception as e:
            print(f"[WARN] ROS/cv_bridge 不可用（{e}），实机话题订阅禁用；可用 --mock 联调")
            return

        rclpy.init(args=None)
        self.node = Node("multimodal_fusion")
        self._bridge = CvBridge()
        self._latest_rgb = None
        self._latest_thermal = None
        self._gait_buf = []  # 步态序列缓存
        self._latest_targets: dict[str, float] = {}  # {track_id: distance} 来自 LiDAR 目标追踪

        self.node.create_subscription(Image, self.camera_topic, self._on_rgb, 10)
        self.node.create_subscription(Image, self.thermal_topic, self._on_thermal, 10)
        self.node.create_subscription(SportModeState, "/sportmodestate", self._on_sport, 10)

        # 订阅 /target_3d（go2_target_tracker 发布的目标 3D 坐标）
        # 优先尝试原生消息；不可用时降级为 std_msgs/String + JSON
        try:
            from go2_patrol_msgs.msg import Target3DArray  # type: ignore
            self.node.create_subscription(
                Target3DArray, "/target_3d", self._on_target_3d_native, 10
            )
            print("[ROS] 订阅 /target_3d (原生 Target3DArray)")
        except ImportError:
            from std_msgs.msg import String  # type: ignore
            self.node.create_subscription(
                String, "/target_3d", self._on_target_3d_json, 10
            )
            print("[ROS] 订阅 /target_3d (降级 String/JSON)")

        print(f"[ROS] 订阅 {self.camera_topic} / {self.thermal_topic} / /sportmodestate / /target_3d")

    def _on_rgb(self, msg):
        try:
            self._latest_rgb = self._bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception:
            pass

    def _on_thermal(self, msg):
        try:
            self._latest_thermal = self._bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception:
            pass

    def _on_sport(self, msg):
        # 用速度+gait_type 构造简易步态序列（完整方案由 gait_recognition 在剪影序列上跑）
        try:
            self._gait_buf.append((msg.velocity[0], msg.velocity[1], msg.gait_type))
            if len(self._gait_buf) > 120:
                self._gait_buf = self._gait_buf[-120:]
        except Exception:
            pass

    def _on_target_3d_native(self, msg):
        """原生 Target3DArray 回调：提取每目标的距离。"""
        try:
            for t in msg.targets:
                # 用聚类 index 生成临时 track_id（格式 "L-0", "L-1", ...）
                # go2_target_tracker 暂不输出持久 track_id，由后续阶段三 ByteTrack 统一
                tid = f"L-{msg.targets.index(t)}"
                self._latest_targets[tid] = float(t.distance)
        except Exception:
            pass

    def _on_target_3d_json(self, msg):
        """JSON 降级回调：解析 {"targets": [{"distance": ..., ...}, ...]}。"""
        try:
            data = json.loads(msg.data)
            new_targets: dict[str, float] = {}
            for i, t in enumerate(data.get("targets", [])):
                tid = t.get("track_id") or f"L-{i}"
                dist = t.get("distance")
                if dist is not None:
                    new_targets[tid] = float(dist)
            self._latest_targets = new_targets
        except Exception:
            pass

    # ── 各模态评分（写入 Blackboard）──
    def _score_face_body(self, track_id: str, rgb_crop):
        """face/body：复用 face_body_features（ArcFace + 身体横纵比）。"""
        if rgb_crop is None or _FACE_EXT is None or self._ext is None:
            return
        try:
            face_ext, body_ext = self._ext
            s_face, q_face = face_ext.process(track_id, rgb_crop)
            if s_face > 0:
                write_feature(track_id, M_FACE, float(s_face), {"Q_face": float(q_face)})
            h, w = rgb_crop.shape[:2]
            s_body = body_ext.process(track_id, (0, 0, w, h))
            write_feature(track_id, M_BODY, float(s_body))
        except Exception as e:
            print(f"[score] face/body 失败: {e}")

    def _score_gait(self, track_id: str):
        """步态：序列足够长时调用 multimodal_auth gait_recognition。"""
        try:
            from src.business.gait_recognition.processor import GaitRecognitionProcessor  # type: ignore
            if not hasattr(self, "_gait_proc"):
                self._gait_proc = GaitRecognitionProcessor()
            if len(self._gait_buf) >= 30:
                score = self._gait_proc.score_sequence(track_id, self._gait_buf)  # 按实际 API 调整
                if score is not None:
                    write_feature(track_id, M_GAIT, float(score))
        except Exception:
            pass  # 步态模型/序列不可用 → 该模态置空，融合按归一化权重处理

    def _score_thermal(self, track_id: str, thermal_crop):
        try:
            from src.business.thermal_recognition.processor import ThermalRecognitionProcessor  # type: ignore
            if not hasattr(self, "_th_proc"):
                self._th_proc = ThermalRecognitionProcessor()
            if thermal_crop is not None:
                score = self._th_proc.score(track_id, thermal_crop)
                if score is not None:
                    write_feature(track_id, M_THERMAL, float(score))
        except Exception:
            pass

    def _score_dress(self, track_id: str, rgb_crop):
        try:
            from src.business.dress_filter.processor import DressFilterProcessor  # type: ignore
            if not hasattr(self, "_dress_proc"):
                self._dress_proc = DressFilterProcessor()
            if rgb_crop is not None:
                score = self._dress_proc.score(track_id, rgb_crop)
                if score is not None:
                    write_feature(track_id, M_DRESS, float(score))
        except Exception:
            pass

    # ── 融合 + 构造消息 ──
    def _build_score_message(self, track_id: str, distance: float | None) -> dict | None:
        """调 FusionScorer 融合，读回 session 构造 multimodal_score 消息。无任何模态分时返回 None。"""
        if _scorer is None or _blackboard is None:
            return None
        q_face = None
        sess0 = _blackboard.read(track_id)
        if sess0 and M_FACE in sess0.meta:
            q_face = sess0.meta[M_FACE].get("Q_face")
        s_total = _scorer.score_session(track_id, distance=distance, q_face=q_face)
        sess = _blackboard.read(track_id)
        if sess is None or s_total is None:
            return None

        scores = {k: (None if v is None else round(float(v), 4)) for k, v in sess.scores.items()}
        best_match = None
        # Task 3.1: 使用真实 WhitelistMatcher（在 __init__ 中已初始化）
        if self._wl is not None:
            try:
                best_match = self._wl.best_match(track_id)
            except Exception as _e:
                print(f"[WARN] WhitelistMatcher.best_match 异常: {_e}")
                best_match = None

        decision = "UNKNOWN"
        if best_match and best_match.get("score", 0) >= 0.5:
            decision = "AUTHORIZED"
        elif sess.s_total is not None and sess.s_total < 0.4:
            decision = "REJECTED"

        return {
            "type": "multimodal_score",
            "dog_id": self.dog_id,
            "data": {
                "track_id": track_id,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "scores": scores,
                "weights": {k: round(float(v), 4) for k, v in (sess.fusion_weights or {}).items()},
                "fusion": round(float(s_total), 4),
                "quality": {"q_face": round(float(q_face), 4) if q_face is not None else None},
                "best_match": best_match,
                "decision": decision,
            },
        }

    # ── 周期发射 ──
    async def _emit_loop(self, ws):
        tick = 0
        # Mock 模式下模拟的多目标数量
        _MOCK_TRACK_IDS = ["T-001", "T-002", "T-003"]

        while True:
            if self.mock:
                # Task 3.6: 多目标 Mock — 模拟 3 个独立 track
                for tid in _MOCK_TRACK_IDS:
                    # 每个 track 略有不同的分数偏移以模拟真实多目标场景
                    self._mock_tick(tid, tick + hash(tid) % 100)
                    msg = self._build_score_message(tid, distance=None)
                    if msg is not None:
                        await self._enqueue(ws, msg)
            else:
                # 实机：从 LiDAR 目标追踪获取活跃目标 → 逐个评分
                active_ids = dict(self._latest_targets) if self._latest_targets else {}
                if not active_ids:
                    # 无 LiDAR 目标 → 回退到惯导单目标（距离未知，保守 FAR 权重）
                    active_ids = {"T-001": None}

                crop = getattr(self, "_latest_rgb", None)
                thermal = getattr(self, "_latest_thermal", None)

                for track_id, distance in active_ids.items():
                    self._score_face_body(track_id, crop)
                    self._score_gait(track_id)
                    self._score_thermal(track_id, thermal)
                    self._score_dress(track_id, crop)

                    msg = self._build_score_message(track_id, distance=distance)
                    if msg is not None:
                        await self._enqueue(ws, msg)
            tick += 1
            await asyncio.sleep(1.0)

    def _mock_tick(self, track_id: str, tick: int):
        """Mock：直接写 Blackboard 合理分数（用于联调，无 ROS/模型依赖）。"""
        if _blackboard is None:
            return
        jitter = 0.02 * ((tick % 7) - 3)
        write_feature(track_id, M_FACE,   max(0.0, min(1.0, 0.82 + jitter)), {"Q_face": 0.62})
        write_feature(track_id, M_BODY,   max(0.0, min(1.0, 0.71 + jitter)))
        write_feature(track_id, M_GAIT,   max(0.0, min(1.0, 0.89 + jitter)))
        write_feature(track_id, M_THERMAL,max(0.0, min(1.0, 0.76 + jitter)))
        write_feature(track_id, M_DRESS,  max(0.0, min(1.0, 0.90 + jitter)))

    async def _enqueue(self, ws, msg: dict):
        try:
            await ws.send(json.dumps(msg))
        except websockets.ConnectionClosed:
            pass

    # ── WS 客户端（同 dds_web_bridge 风格）──
    async def run(self):
        while True:
            try:
                async with websockets.connect(self.comm_url, ping_interval=30) as ws:
                    await ws.send(json.dumps({
                        "type": "register", "client_type": "dog", "client_id": self.dog_id,
                    }))
                    print(f"[WS] 已连接 {self.comm_url}（dog_id={self.dog_id}, mock={self.mock}）")
                    await self._emit_loop(ws)
            except (ConnectionRefusedError, websockets.ConnectionClosed, OSError) as e:
                print(f"[WS] 连接失败（{e}），3s 后重试…")
                await asyncio.sleep(3)

    def start(self):
        # 实机模式：rclpy spin 在子线程，主线程跑 asyncio WS
        if self.node is not None:
            import threading
            import rclpy  # type: ignore
            def _spin():
                while rclpy.ok():
                    rclpy.spin_once(self.node, timeout_sec=0.1)
            threading.Thread(target=_spin, daemon=True).start()
            # 初始化 face/body 提取器
            if _FACE_EXT is not None:
                try:
                    FaceExt, BodyExt = _FACE_EXT
                    model = os.path.join(_HERE, "face_body_features", "models", "w600k_r50.onnx")
                    wl = os.path.join(_HERE, "face_body_features", "data", "face_whitelist.json")
                    self._ext = (FaceExt(model, wl, use_gpu=False), BodyExt(
                        os.path.join(_HERE, "face_body_features", "data", "body_whitelist.json")))
                except Exception as e:
                    print(f"[WARN] face/body 提取器初始化失败: {e}")
        try:
            asyncio.run(self.run())
        except KeyboardInterrupt:
            print("退出")


def main():
    ap = argparse.ArgumentParser(description="多模态融合节点（产出 multimodal_score 推送 comm_server）")
    ap.add_argument("--comm-url", default="ws://127.0.0.1:8001")
    ap.add_argument("--dog-id", default="go2-001")
    ap.add_argument("--mock", action="store_true", help="不依赖 ROS/传感器/模型，产出合理分数用于联调")
    ap.add_argument("--camera-topic", default="/camera/image_raw")
    ap.add_argument("--thermal-topic", default="/thermal/image_raw")
    args = ap.parse_args()

    node = MultimodalFusionNode(
        comm_url=args.comm_url, dog_id=args.dog_id, mock=args.mock,
        camera_topic=args.camera_topic, thermal_topic=args.thermal_topic,
    )
    node.start()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
多模态融合分数发布器（狗端）— 阶段 2 核心组件

职责：把多模态身份识别的各模态分数喂进移植自 `后端/` 的真实融合引擎
（Blackboard + FusionScorer），算出 S_Total，再经 WebSocket 把
`multimodal_score` 消息推给 comm_server，最终上屏前端工作台。

融合计算用的是 `multimodal_auth` 包里的真·FusionScorer（纯 Python，无需
GPU/传感器/模型文件，已验证可独立运行）。各模态分数的"来源"通过
ScoreSource 解耦：

  --mode mock   生成合成分数（无狗/演示/联调用，分数走真实融合数学）
  --mode live   真实狗：接入 face_body_features(人脸/身体) + thermal + gait
                处理器产出分数（live 模式的接入点见 _LiveScoreSource 占位）

与现有协议的关系：只**新增** `multimodal_score` 消息类型，不改 telemetry /
detection / command 等任何现有通道。

用法:
  # 演示/联调（无需真实狗，连本地 comm_server）
  python3 multimodal_publisher.py --mode mock --ws-url ws://localhost:8001 --dog-id go2-001

  # 真实狗（live 模式需先实现各模态分数采集，见 _LiveScoreSource）
  python3 multimodal_publisher.py --mode live --ws-url ws://comm_server:8001 --dog-id go2-001
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

# ── 接入 multimodal_auth 融合引擎 ──────────────────────────────────
# 包根是 multimodal_auth/（内部用 `from src.xxx import`），把包根加入 sys.path。
_HERE = os.path.dirname(os.path.abspath(__file__))
_AUTH_ROOT = os.path.join(_HERE, "multimodal_auth")
if _AUTH_ROOT not in sys.path:
    sys.path.insert(0, _AUTH_ROOT)

from src.data.interfaces.blackboard_interface import get_blackboard  # noqa: E402
from src.data.interfaces.config import ALL_MODALITIES, THETA_ALARM, THETA_PASS  # noqa: E402
from src.business.fusion_engine.fusion_scorer import get_fusion_scorer  # noqa: E402

try:
    import websockets
except ImportError as exc:  # pragma: no cover
    raise SystemExit("缺少依赖：pip install websockets") from exc


# ── 融合计算（真·FusionScorer）──────────────────────────────────────
class FusionComputer:
    """把各模态分数写入黑板 → FusionScorer 加权求和 → 取回结构化结果。"""

    def __init__(self):
        self.bb = get_blackboard()
        self.scorer = get_fusion_scorer()

    def compute(
        self,
        track_id: str,
        scores: dict[str, float | None],
        distance: float,
        q_face: float | None,
        best_match: dict | None = None,
    ) -> dict:
        """返回与前端 MultimodalScore 契约一致的 payload。"""
        # 1) 写入各模态分数（缺失模态不写 → compute_total 按归一化权重处理）
        for modality, value in scores.items():
            if value is None or modality not in ALL_MODALITIES:
                continue
            meta = {"Q_face": q_face} if modality == "face" and q_face is not None else None
            self.bb.write_feature(track_id, modality, float(value), meta=meta)

        # 2) 融合打分（distance 决定权重档位：近场人脸主导，远场步态主导）
        s_total = self.scorer.score_session(track_id, distance=distance, q_face=q_face)
        if s_total is None:
            s_total = 0.0

        # 3) 取回黑板里的明细（score_session 把结果回写 TrackSession，不通过返回值）
        sess = self.bb.read(track_id)
        weights = (sess.fusion_weights if sess else {}) or {}

        # 4) 判定（与 fusion_engine 的红绿灯阈值一致）
        if s_total >= THETA_PASS:
            decision = "AUTHORIZED"
        elif s_total < THETA_ALARM:
            decision = "REJECTED"
        else:
            decision = "UNKNOWN"

        return {
            "track_id": track_id,
            "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            "scores": {m: (None if scores.get(m) is None else round(float(scores[m]), 4))
                       for m in ("face", "body", "gait", "thermal")},
            "weights": {m: round(float(weights.get(m, 0.0)), 4) for m in ("face", "body", "gait", "thermal")},
            "fusion": round(float(s_total), 4),
            "quality": {"q_face": round(q_face, 4) if q_face is not None else None},
            "best_match": best_match,
            "decision": decision,
            "distance": round(distance, 2),
        }


# ── 分数来源（解耦：mock / live）────────────────────────────────────
@dataclass
class Tick:
    """单个采样周期的产物。"""
    track_id: str
    scores: dict[str, float | None]
    distance: float
    q_face: float | None
    best_match: dict | None = None


class _MockScoreSource:
    """合成分数源：模拟一个白名单人员的近场识别，分数缓慢漂移，使上屏有动感。

    无需真实传感器——分数仍会过真实的 FusionScorer，所以融合数学是真实的。
    """

    def __init__(self, track_id: str = "T-001"):
        self.track_id = track_id
        # 锚定在"白名单成员"基线（融合 ~0.78 → AUTHORIZED）
        self._baseline = {"face": 0.82, "body": 0.71, "gait": 0.66, "thermal": 0.60}
        self._state = dict(self._baseline)
        self._step = 0

    def next(self) -> Tick:
        self._step += 1
        # 缓慢随机游走 ±0.04，偶发更大扰动模拟遮挡/姿态变化
        for k in self._state:
            drift = random.uniform(-0.04, 0.04)
            if random.random() < 0.05:
                drift = random.uniform(-0.18, 0.18)
            self._state[k] = max(0.05, min(0.99, self._state[k] + drift))

        q_face = max(0.0, min(1.0, self._state["face"] * 0.9 + random.uniform(-0.03, 0.03)))
        # 当人脸分高时挂一个白名单匹配，否则未知
        best_match = None
        if self._state["face"] > 0.7:
            best_match = {"whitelist_id": "wl-014", "name": "操作员·张三",
                          "score": round(self._state["face"], 4)}
        return Tick(
            track_id=self.track_id,
            scores=dict(self._state),
            distance=round(random.uniform(3.0, 5.0), 2),
            q_face=round(q_face, 4),
            best_match=best_match,
        )


class _LiveScoreSource:
    """真实狗分数源占位。

    live 模式下应在此接入：
      face / body → src/dogside/face_body_features（ArcFace + 身体比例，已可用）
      thermal     → multimodal_auth business/thermal_recognition（纯 CV 特征，可用）
      gait        → multimodal_auth models/gait（需先修复 gait_encoder 的 broken import
                    并备 GaitSet 检查点 + torch）
    各处理器把分数写入后，由 FusionComputer 统一融合。当前仅返回 None 占位。
    """

    def __init__(self, track_id: str = "T-001"):
        raise NotImplementedError(
            "live 模式待接入真实模态分数源（face_body_features/thermal/gait）；"
            "当前先用 --mode mock 验证融合链路。"
        )

    def next(self) -> Tick:  # pragma: no cover
        raise NotImplementedError


# ── WebSocket 发布 ──────────────────────────────────────────────────
async def publish(
    ws_url: str,
    dog_id: str,
    source,
    interval: float,
    on_tick: Callable[[dict], None] | None = None,
):
    computer = FusionComputer()
    print(f"[multimodal_publisher] 连接 {ws_url}  (dog_id={dog_id}, interval={interval}s)")
    async with websockets.connect(ws_url, max_size=None) as ws:
        # 注册为 dog 客户端（与 dds_web_bridge 同一协议）
        await ws.send(json.dumps({
            "type": "register",
            "client_type": "dog",
            "client_id": dog_id,
        }))
        print(f"[multimodal_publisher] 已注册为 dog，开始推送 multimodal_score …")

        while True:
            tick = source.next()
            payload = computer.compute(
                track_id=tick.track_id,
                scores=tick.scores,
                distance=tick.distance,
                q_face=tick.q_face,
                best_match=tick.best_match,
            )
            msg = {"type": "multimodal_score", "data": payload}
            await ws.send(json.dumps(msg))
            if on_tick:
                on_tick(payload)
            await asyncio.sleep(interval)


def _print_tick(p: dict):
    name = (p.get("best_match") or {}).get("name", "—")
    sc = p["scores"]
    print(
        f"  [{p['timestamp'][-8:]}] {p['track_id']} "
        f"face={sc['face']} body={sc['body']} gait={sc['gait']} thermal={sc['thermal']} "
        f"→ fusion={p['fusion']} ({p['decision']})  匹配={name}"
    )


def main():
    ap = argparse.ArgumentParser(description="多模态融合分数发布器（狗端）")
    ap.add_argument("--mode", choices=["mock", "live"], default="mock", help="分数来源：mock=合成(演示), live=真实狗")
    ap.add_argument("--ws-url", default="ws://localhost:8001", help="comm_server WebSocket 地址")
    ap.add_argument("--dog-id", default="go2-001", help="本狗在系统中的 ID")
    ap.add_argument("--track-id", default="T-001", help="默认追踪目标 ID")
    ap.add_argument("--interval", type=float, default=2.0, help="推送间隔(秒)")
    args = ap.parse_args()

    source = _MockScoreSource(args.track_id) if args.mode == "mock" else _LiveScoreSource(args.track_id)

    try:
        asyncio.run(publish(args.ws_url, args.dog_id, source, args.interval, _print_tick))
    except KeyboardInterrupt:
        print("\n[multimodal_publisher] 已停止")


if __name__ == "__main__":
    main()

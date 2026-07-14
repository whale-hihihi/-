"""黑板与会话级共享数据类型。

定义 TrackSession：四模态评分会话数据结构，是黑板与下游融合/判决模块的统一载体。
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque


# 决策历史最大长度（防 list 无界增长；任务4.2 LR-006 修复）
# 1000 条 ≈ 30fps × 33s 的本地决策记录，足够审计/回放使用
DECISION_HISTORY_MAXLEN: int = 1000


@dataclass
class TrackSession:
    """单个 track_id 在黑板上的会话状态。

    存放四模态相似度分数、附加元数据、距离估计、融合分数与最终判决。
    黑板（blackboard_interface.Blackboard）以 Dict[track_id, TrackSession] 形式持有。
    """

    track_id: str
    # 四模态分数: {"gait": float, "thermal": float, "body": float, "face": float}
    scores: dict[str, float] = field(default_factory=dict)
    # 各模态附加信息，例如 {"face": {"Q_face": 0.8}, "gait": {"consensus": 0.85}}
    meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    # 最近一次写入时间戳（秒）
    last_update: float = field(default_factory=time.time)
    # 该 track 累计写入次数（用于热身/抖动判定）
    frame_count: int = 0

    # 距离估计（米）。来源由 distance_source 标识：bbox 估算 / LiDAR 直接读数
    distance: float | None = None
    distance_source: str = "bbox"

    # 融合评分结果
    s_total: float | None = None
    # 该次融合使用的权重（便于审计与可解释性）
    fusion_weights: dict[str, float] = field(default_factory=dict)
    # 加权融合时实际参与的有效模态集合
    active_modalities: tuple[str, ...] = ()

    # 三色灯判决
    decision: str | None = None  # "GREEN" / "YELLOW" / "RED" / None
    # 决策历史，有界队列防内存增长（任务4.2 LR-006 发现 list 无界增长问题）
    decision_history: Deque[str] = field(
        default_factory=lambda: deque(maxlen=DECISION_HISTORY_MAXLEN)
    )
    # 命中的白名单身份（GREEN 时填入）
    matched_identity: str | None = None

    def update_score(self, modality: str, score: float, meta: dict | None = None) -> None:
        """写入或覆盖某模态分数与元数据。"""
        self.scores[modality] = float(score)
        if meta:
            self.meta[modality] = dict(meta)
        self.last_update = time.time()
        self.frame_count += 1

    def get_score(self, modality: str, default: float = 0.0) -> float:
        return self.scores.get(modality, default)

    def has_modality(self, modality: str) -> bool:
        return modality in self.scores

    def available_modalities(self) -> tuple[str, ...]:
        return tuple(self.scores.keys())

    def snapshot(self) -> dict[str, Any]:
        """返回只读快照，便于日志/序列化。"""
        return {
            "track_id": self.track_id,
            "scores": dict(self.scores),
            "meta": {k: dict(v) for k, v in self.meta.items()},
            "distance": self.distance,
            "distance_source": self.distance_source,
            "s_total": self.s_total,
            "fusion_weights": dict(self.fusion_weights),
            "decision": self.decision,
            "matched_identity": self.matched_identity,
            "frame_count": self.frame_count,
            "last_update": self.last_update,
        }

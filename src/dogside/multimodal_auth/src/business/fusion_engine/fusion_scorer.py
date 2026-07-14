"""四模态融合评分引擎。

工作流：读黑板 → 查询距离区间权重 → 用 Q_face 触发近场权重回流 →
四模态加权求和 → 把 S_Total / fusion_weights / active_modalities 回写黑板。

依赖：
    - src.data.interfaces.blackboard_interface.Blackboard
    - src.business.fusion_engine.weights
"""
from __future__ import annotations

from typing import Any

from src.data.interfaces.blackboard_interface import Blackboard, get_blackboard
from src.data.interfaces.config import ALL_MODALITIES, MODALITY_FACE
from src.data.interfaces.types import TrackSession
from src.business.fusion_engine.weights import (
    WeightSet,
    compute_dynamic_weights,
    get_base_weights,
)


class FusionScorer:
    """融合评分引擎。

    线程安全：所有写操作通过 Blackboard.update_session 在黑板锁内进行。
    """

    def __init__(self, blackboard: Blackboard | None = None):
        self.blackboard = blackboard or get_blackboard()

    # ───────── 主流程 ─────────
    def score_session(
        self,
        track_id: str,
        distance: float | None = None,
        q_face: float | None = None,
        enforce_distance: bool = False,
    ) -> float | None:
        """对单个 track_id 计算并写回融合分数。

        Args:
            track_id: 目标 track ID。
            distance: 显式距离（米）。None 时使用 TrackSession 中已存的 distance。
            q_face: 显式人脸质量。None 时从 session.meta['face']['Q_face'] 读取。
            enforce_distance: True 时若 distance 仍为 None，则拒绝评分（返回 None）；
                False 时把距离未知按远距离保守处理。

        Returns:
            S_Total ∈ [0, 1]，或 None 表示该 track 不可评分
            （不存在、无任何模态分数、或 enforce_distance 下距离缺失）。
        """
        captured: dict[str, Any] = {"s_total": None}

        def _update(session: TrackSession) -> None:
            captured["s_total"] = self._compute_into(session, distance, q_face, enforce_distance)

        ok = self.blackboard.update_session(track_id, _update)
        if not ok:
            return None
        return captured["s_total"]

    def score_all_active(
        self,
        distance_map: dict[str, float] | None = None,
        q_face_map: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """对黑板中所有活跃 track 批量评分。

        Args:
            distance_map: 可选的 {track_id: distance} 显式覆盖。
            q_face_map: 可选的 {track_id: Q_face} 显式覆盖。

        Returns:
            {track_id: S_Total}，跳过返回 None 的 track。
        """
        track_ids = list(self.blackboard.read_all().keys())
        results: dict[str, float] = {}
        for tid in track_ids:
            d = distance_map.get(tid) if distance_map else None
            q = q_face_map.get(tid) if q_face_map else None
            s = self.score_session(tid, distance=d, q_face=q)
            if s is not None:
                results[tid] = s
        return results

    # ───────── 纯函数核心（无副作用，便于单测）─────────
    @staticmethod
    def compute_total(
        scores: dict[str, float],
        weights: WeightSet,
    ) -> tuple[float, tuple[str, ...]]:
        """加权求和：缺失模态视为 0 分参与加权（按归一化权重）。

        Returns:
            (s_total, active_modalities)。active_modalities 仅包含实际写入分数
            且权重 > 0 的模态。
        """
        s_total = 0.0
        active: list[str] = []
        w_dict = weights.as_dict()
        for modality in ALL_MODALITIES:
            w = w_dict[modality]
            if w <= 0.0:
                continue
            if modality not in scores:
                continue
            s_total += w * float(scores[modality])
            active.append(modality)
        return s_total, tuple(active)

    # ───────── 内部：在锁内对 session 进行就地计算与回写 ─────────
    def _compute_into(
        self,
        session: TrackSession,
        distance_override: float | None,
        q_face_override: float | None,
        enforce_distance: bool,
    ) -> float | None:
        # 1) 距离解析
        d = distance_override if distance_override is not None else session.distance
        if d is None:
            if enforce_distance:
                return None
            # 距离未知 → 保守按远距离处理
            d = float("inf")
        if d <= 0:
            d = float("inf")
        session.distance = d
        session.distance_source = "override" if distance_override is not None else session.distance_source

        # 2) Q_face 解析
        q = q_face_override
        if q is None:
            face_meta = session.meta.get(MODALITY_FACE, {})
            q = face_meta.get("Q_face")

        # 3) 动态权重（包含近场 Q_face 回流）
        weights = compute_dynamic_weights(d, q)

        # 4) 应用外部 weight_adjustments（任务 B2.4 软过滤）
        #    来源：DressFilterProcessor 在 session.meta['dress']['weight_adjustments'] 写入
        #    格式：{"thermal": 0.5, "gait": 0.5} → 权重 × 0.5
        #    注意：调整后总权重可能 < 1，由 compute_total 按归一化权重处理。
        weights = self._apply_external_adjustments(weights, session)

        # 5) 没有任何模态分数 → 不可评分
        if not session.scores:
            return None

        # 6) 加权求和并回写
        s_total, active = self.compute_total(session.scores, weights)
        session.fusion_weights = weights.as_dict()
        session.active_modalities = active
        session.s_total = s_total
        return s_total

    @staticmethod
    def _apply_external_adjustments(
        weights: WeightSet,
        session: TrackSession,
    ) -> WeightSet:
        """读取 session.meta 中的 weight_adjustments，应用模态权重调整。

        支持多个来源（dress / fence 等）：每个 meta 下的 weight_adjustments
        字段是 {modality: multiplier}。多个来源的 multiplier 相乘。

        调整后不强制归一化（保留为原始权重，让 compute_total 按归一化处理）。
        """
        adjustments: dict[str, float] = {}
        for modality_name, modality_meta in session.meta.items():
            if not isinstance(modality_meta, dict):
                continue
            adj = modality_meta.get("weight_adjustments")
            if not isinstance(adj, dict):
                continue
            for m, mult in adj.items():
                try:
                    mult_f = float(mult)
                except (TypeError, ValueError):
                    continue
                adjustments[m] = adjustments.get(m, 1.0) * mult_f

        if not adjustments:
            return weights

        w_dict = weights.as_dict()
        for m, mult in adjustments.items():
            if m in w_dict and 0.0 <= mult <= 1.0:
                w_dict[m] *= mult
        return WeightSet(**w_dict)


# ───────── 模块级单例与便捷函数 ─────────
_default_scorer: FusionScorer | None = None


def get_fusion_scorer() -> FusionScorer:
    global _default_scorer
    if _default_scorer is None:
        _default_scorer = FusionScorer()
    return _default_scorer


def score_track(
    track_id: str,
    distance: float | None = None,
    q_face: float | None = None,
    enforce_distance: bool = False,
) -> float | None:
    return get_fusion_scorer().score_session(
        track_id, distance=distance, q_face=q_face, enforce_distance=enforce_distance
    )


def score_all(
    distance_map: dict[str, float] | None = None,
    q_face_map: dict[str, float] | None = None,
) -> dict[str, float]:
    return get_fusion_scorer().score_all_active(distance_map, q_face_map)


__all__ = [
    "FusionScorer",
    "get_fusion_scorer",
    "score_track",
    "score_all",
]

"""白名单级联检索匹配器（Task 3.1 — 总编排器）。

技术路线 §10 四级联：
    Step 0: 读取 Blackboard session → scores + fusion_weights
    Step 1: 各模态 HNSW 粗排 → top-K 候选人
    Step 2: 权重驱动交叉剪枝 → ≤20 人短名单
    Step 3: 步态共识精排 → k-NN 投票（仅对短名单）
    Step 4: 加权平均积分（无步态时回退）

对外暴露：
    best_match(track_id) → {person_id, score, modality_votes, method}
    match_multi_track(track_ids) → {track_id: match_result}

这是 multimodal_fusion_node.py 试图导入的 WhitelistMatcher 类。
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

from src.data.interfaces.blackboard_interface import Blackboard, get_blackboard

logger = logging.getLogger(__name__)


class WhitelistMatcher:
    """白名单级联检索匹配器。

    Args:
        face_index: 人脸 HNSW 索引。
        body_index: 身体 HNSW 索引。
        gait_index: 步态 HNSW 索引。
        thermal_index: 热成像 HNSW 索引。
        gait_whitelist: GaitWhitelist 实例（共识精排用）。
        consensus_reranker: ConsensusReranker 实例。
        blackboard: Blackboard 实例。
        hnsw_top_k: 各模态 HNSW 粗排取前 K。
        shortlist_max: 交叉剪枝后短名单最大人数。
        modality_order: 可选的模态处理顺序。
    """

    def __init__(
        self,
        face_index: Any = None,
        body_index: Any = None,
        gait_index: Any = None,
        thermal_index: Any = None,
        gait_whitelist: Any = None,
        consensus_reranker: Any = None,
        blackboard: Blackboard | None = None,
        hnsw_top_k: int = 20,
        shortlist_max: int = 20,
        modality_order: list[str] | None = None,
    ):
        self.blackboard = blackboard or get_blackboard()
        self.hnsw_top_k = int(hnsw_top_k)
        self.shortlist_max = int(shortlist_max)

        # 模态索引
        self._indexes: dict[str, Any] = {
            "face": face_index,
            "body": body_index,
            "gait": gait_index,
            "thermal": thermal_index,
        }
        # 移除 None 索引
        self._indexes = {k: v for k, v in self._indexes.items() if v is not None}

        self.gait_whitelist = gait_whitelist
        self.consensus_reranker = consensus_reranker
        self.modality_order = modality_order or ["face", "body", "gait", "thermal"]

        # 延迟创建共识精排器
        if self.consensus_reranker is None and self.gait_whitelist is not None:
            from src.business.whitelist_management.consensus_reranker import ConsensusReranker
            self.consensus_reranker = ConsensusReranker(self.gait_whitelist)

        # 特征提取维度（从配置读取，写死默认值作为回退）
        self._feature_dims = {
            "face": 512,      # ArcFace w600k_r50
            "body": 1,        # height/width ratio scalar
            "gait": 256,      # GaitSet
            "thermal": None,  # variable dim from LBP+HOG+temp
        }

    # ───────── 主入口 ─────────

    def best_match(self, track_id: str) -> dict | None:
        """四级联检索 → 最佳匹配身份。

        Args:
            track_id: 目标 track ID。

        Returns:
            {"person_id": str|None, "score": float, "modality_votes": {...},
             "method": "consensus_rerank"|"weighted_average"|"no_candidates"}
            或无活跃模态分数时返回 None。
        """
        session = self.blackboard.read(track_id)
        if session is None:
            return None

        scores = session.scores
        if not scores:
            return None

        # Step 0: 获取当前融合权重（优先用已计算的，否则按距离查表）
        fusion_weights = session.fusion_weights or self._get_base_weights(session.distance)

        # Step 1: 各模态 HNSW 粗排
        modality_candidates: dict[str, list[str]] = {}
        for modality in self.modality_order:
            feature = self._get_feature(track_id, modality)
            if feature is None:
                continue
            index = self._indexes.get(modality)
            if index is not None:
                try:
                    results = index.search(feature, k=self.hnsw_top_k)
                    if results:
                        modality_candidates[modality] = [pid for pid, _ in results]
                except Exception as e:
                    logger.debug("HNSW search failed for %s/%s: %s", track_id, modality, e)

        if not modality_candidates:
            return {"person_id": None, "score": 0.0, "modality_votes": {},
                    "method": "no_candidates"}

        # Step 2: 权重驱动交叉剪枝
        from src.business.whitelist_management.cross_modal_pruner import prune_by_fusion_weights
        shortlist = prune_by_fusion_weights(
            modality_candidates,
            fusion_weights,
            modality_order=self.modality_order,
            max_shortlist=self.shortlist_max,
        )
        if not shortlist:
            return {"person_id": None, "score": 0.0, "modality_votes": {},
                    "method": "empty_shortlist"}

        # Step 3: 步态共识精排
        if self.consensus_reranker is not None:
            gait_embs = self._get_gait_embeddings(track_id)
            if gait_embs is not None and len(gait_embs) > 0:
                result = self.consensus_reranker.rerank(gait_embs, shortlist)
                if result.get("person_id") is not None:
                    return result

        # Step 4: 加权平均积分（回退）
        best = self._score_shortlist(track_id, shortlist, modality_candidates)
        if best.get("method") is None:
            best["method"] = "weighted_average"
        if "modality_votes" not in best:
            best["modality_votes"] = {}
        return best

    def match_multi_track(self, track_ids: list[str]) -> dict[str, dict | None]:
        """批量多 track 匹配。"""
        return {tid: self.best_match(tid) for tid in track_ids}

    # ───────── 注册 API ─────────

    def register_person(
        self,
        person_id: str,
        face_features: np.ndarray | None = None,
        body_features: np.ndarray | None = None,
        gait_features: np.ndarray | None = None,
        thermal_features: np.ndarray | None = None,
    ) -> dict[str, int]:
        """注册一名白名单人员的多模态特征。

        各模态特征经过原型聚合后插入对应 HNSW 索引。
        返回各模态注册的原型数量。
        """
        from src.business.whitelist_management.prototype_aggregator import PrototypeAggregator
        aggregator = PrototypeAggregator(n_prototypes=3)
        counts: dict[str, int] = {}

        modality_map: dict[str, tuple[Any, np.ndarray | None]] = {
            "face": (self._indexes.get("face"), face_features),
            "body": (self._indexes.get("body"), body_features),
            "gait": (self._indexes.get("gait"), gait_features),
            "thermal": (self._indexes.get("thermal"), thermal_features),
        }

        for modality, (index, features) in modality_map.items():
            if index is None or features is None:
                continue
            features = np.asarray(features, dtype=np.float32)
            if features.ndim == 1:
                features = features.reshape(1, -1)
            if features.shape[0] == 0:
                continue
            prototypes = aggregator.fit_person(person_id, features)
            n = index.add_person(person_id, prototypes)
            counts[modality] = n

        return counts

    def remove_person(self, person_id: str) -> bool:
        """删除一名白名单人员。"""
        removed = False
        for index in self._indexes.values():
            if index is not None and index.remove_person(person_id):
                removed = True
        return removed

    def list_persons(self) -> set[str]:
        """列出所有已注册人员。"""
        persons: set[str] = set()
        for index in self._indexes.values():
            if index is not None:
                persons.update(index.list_persons())
        return persons

    # ───────── 内部 ─────────

    def _get_feature(self, track_id: str, modality: str) -> np.ndarray | None:
        """从 Blackboard session.meta[modality]["feature"] 读取特征向量。"""
        session = self.blackboard.read(track_id)
        if session is None:
            return None

        meta_mod = session.meta.get(modality, {})
        if not isinstance(meta_mod, dict):
            return None

        feature_list = meta_mod.get("feature")
        if feature_list is None:
            return None

        feature = np.asarray(feature_list, dtype=np.float32)

        # body 特征：标量 ratio → 转为 1 维向量
        if modality == "body" and feature.ndim == 0:
            feature = feature.reshape(1)

        return feature

    def _get_gait_embeddings(self, track_id: str) -> np.ndarray | None:
        """获取步态嵌入矩阵 (N, 256)。"""
        feature = self._get_feature(track_id, "gait")
        if feature is None:
            return None
        if feature.ndim == 1:
            feature = feature.reshape(1, -1)
        return feature.astype(np.float32)

    def _get_base_weights(self, distance: float | None) -> dict[str, float]:
        """按距离查表获取基础权重。"""
        from src.business.fusion_engine.weights import get_base_weights
        ws = get_base_weights(distance if distance is not None else -1.0)
        return ws.as_dict()

    def _score_shortlist(
        self,
        track_id: str,
        shortlist: list[str],
        modality_candidates: dict[str, list[str]],
    ) -> dict:
        """对短名单做加权平均积分（无步态共识时的回退策略）。"""
        session = self.blackboard.read(track_id)
        if session is None:
            return {"person_id": None, "score": 0.0}

        scores = session.scores
        weights = session.fusion_weights or self._get_base_weights(session.distance)

        best_person = None
        best_score = 0.0

        for person_id in shortlist:
            weighted_sum = 0.0
            weight_total = 0.0
            for modality, candidates in modality_candidates.items():
                if person_id in candidates:
                    w = weights.get(modality, 0.0)
                    s = scores.get(modality, 0.0)
                    weighted_sum += w * s
                    weight_total += w
            if weight_total > 0:
                avg_score = weighted_sum / weight_total
                if avg_score > best_score:
                    best_score = avg_score
                    best_person = person_id

        return {
            "person_id": best_person,
            "score": float(best_score),
            "method": "weighted_average",
        }


__all__ = ["WhitelistMatcher"]

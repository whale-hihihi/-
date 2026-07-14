"""共识精排器（Task 3.1 — 级联检索 Step 3）。

技术路线 §10：仅对短名单（≤20 人）跑步态多向量共识投票（k-NN，K=5、共识率 70%、阈值 0.90）。

复用 GaitWhitelist 的 k-NN + 共识逻辑，但限定仅在短名单范围内投票。
"""
from __future__ import annotations

from typing import Any

import numpy as np


class ConsensusReranker:
    """步态多向量共识投票精排。

    包装 GaitWhitelist，在其 match() 基础上增加短名单限制：
    仅对 cut_list 中的候选人投票，大幅减少计算量。

    Args:
        gait_whitelist: GaitWhitelist 实例（含 gallery 与 k-NN 共识逻辑）。
        threshold: 单次投票的余弦相似度阈值。
        k: k-NN 的 K 值。
        min_consensus: 最低共识支持率。
    """

    def __init__(
        self,
        gait_whitelist: Any,
        threshold: float = 0.90,
        k: int = 5,
        min_consensus: float = 0.70,
    ):
        self.gait_whitelist = gait_whitelist
        self.threshold = float(threshold)
        self.k = int(k)
        self.min_consensus = float(min_consensus)

    def rerank(
        self,
        query_embeddings: np.ndarray,
        shortlist_person_ids: list[str],
    ) -> dict:
        """在短名单范围内跑步态共识投票。

        Args:
            query_embeddings: (N, 256) 步态嵌入向量。
            shortlist_person_ids: 从剪枝步骤产出的候选人 ID 列表。

        Returns:
            {"person_id": str|None, "score": float, "consensus": float, ...}
        """
        if len(shortlist_person_ids) == 0:
            return {"person_id": None, "score": 0.0, "consensus": 0.0,
                    "vote_detail": {}, "method": "consensus_rerank"}

        # 尝试使用 GaitWhitelist 的 match_restricted（如果存在）
        if hasattr(self.gait_whitelist, "match_restricted"):
            result = self.gait_whitelist.match_restricted(
                query_embeddings,
                shortlist_person_ids,
                threshold=self.threshold,
                k=self.k,
                min_consensus=self.min_consensus,
            )
            result["method"] = "consensus_rerank"
            return result

        # 回退：手动在短名单上跑 k-NN 投票
        return self._manual_rerank(query_embeddings, shortlist_person_ids)

    def _manual_rerank(
        self,
        query_embeddings: np.ndarray,
        shortlist_person_ids: list[str],
    ) -> dict:
        """手动 k-NN 共识投票（不依赖 match_restricted）。"""
        gallery = self.gait_whitelist.gallery
        n = len(query_embeddings)

        # 仅对短名单中的人员计算分数
        per_emb_scores: dict[str, list[float]] = {}
        for pid in shortlist_person_ids:
            if pid not in gallery:
                continue
            ref_embs = gallery[pid]
            per_emb_scores[pid] = []
            for emb in query_embeddings:
                sims = [float(np.dot(emb, g) / (
                    np.linalg.norm(emb) * np.linalg.norm(g) + 1e-8
                )) for g in ref_embs]
                topk = sorted(sims)[-self.k:]
                per_emb_scores[pid].append(float(np.mean(topk)))

        if not per_emb_scores:
            return {"person_id": None, "score": 0.0, "consensus": 0.0,
                    "vote_detail": {}, "method": "consensus_rerank"}

        # 投票
        vote_counts: dict[str, int] = {pid: 0 for pid in per_emb_scores}
        for i in range(n):
            best_pid = max(per_emb_scores, key=lambda p: per_emb_scores[p][i])
            if per_emb_scores[best_pid][i] >= self.threshold:
                vote_counts[best_pid] += 1

        best_pid = max(vote_counts, key=vote_counts.get)
        best_votes = vote_counts[best_pid]
        consensus = best_votes / n if n > 0 else 0.0
        scores = {pid: float(np.mean(s)) for pid, s in per_emb_scores.items()}

        matched = None
        if (consensus >= self.min_consensus
                and scores.get(best_pid, 0) >= self.threshold):
            matched = best_pid

        return {
            "person_id": matched,
            "score": float(scores.get(best_pid, 0.0)),
            "consensus": float(consensus),
            "scores": scores,
            "vote_detail": {pid: {"votes": v, "pass_rate": v / n if n > 0 else 0.0}
                            for pid, v in vote_counts.items()},
            "method": "consensus_rerank",
        }


__all__ = ["ConsensusReranker"]

"""原型聚合器（Task 3.1 — 级联检索 Step 0）。

技术路线 §10：注册时将每人多向量聚合成 K 个原型（质心 / exemplar），消除冗余。
K-Means 聚类 → 保留 K 个聚类中心作为该人的原型向量，插入 HNSW 索引。

注册时运行（非每帧），因此可容忍 sklearn 依赖。
"""
from __future__ import annotations

import numpy as np


class PrototypeAggregator:
    """K-Means 聚类，将每人 N 个 embedding 压缩为 K 个原型（质心）。

    Args:
        n_prototypes: 每人的原型数量 K。
        random_state: K-Means 随机种子。
    """

    def __init__(self, n_prototypes: int = 3, random_state: int = 42):
        self.n_prototypes = int(n_prototypes)
        self.random_state = random_state

    def fit_person(self, person_id: str, embeddings: np.ndarray) -> np.ndarray:
        """对单人多向量做聚类 → K 个原型质心。

        Args:
            person_id: 人员标识（仅用于日志）。
            embeddings: (N, D) 形状的嵌入向量矩阵。

        Returns:
            (K, D) 原型矩阵，K = min(N, n_prototypes)。
        """
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2:
            raise ValueError(f"embeddings must be 2D, got shape {embeddings.shape}")

        n_samples, dim = embeddings.shape
        k = min(n_samples, self.n_prototypes)

        if k == 1:
            # 只有一个样本 → 原型就是它自己
            mean = embeddings.mean(axis=0, keepdims=True)
            norm = np.linalg.norm(mean, axis=1, keepdims=True)
            norm[norm < 1e-12] = 1.0
            return (mean / norm).astype(np.float32)

        # 尝试使用 sklearn MiniBatchKMeans
        try:
            from sklearn.cluster import MiniBatchKMeans
            kmeans = MiniBatchKMeans(
                n_clusters=k,
                random_state=self.random_state,
                n_init=3,
                max_iter=100,
                batch_size=min(100, n_samples),
            )
            kmeans.fit(embeddings)
            prototypes = kmeans.cluster_centers_
        except ImportError:
            # sklearn 不可用 → 回退到 farthest-point 采样 + 均值
            prototypes = self._farthest_point_sampling(embeddings, k)

        # L2 归一化原型（余弦相似度检索需要）
        prototypes = np.asarray(prototypes, dtype=np.float32)
        norms = np.linalg.norm(prototypes, axis=1, keepdims=True)
        norms[norms < 1e-12] = 1.0
        return (prototypes / norms).astype(np.float32)

    def fit_all(self, gallery: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """批量聚合：{person_id: (N, D)} → {person_id: (K, D)}。"""
        return {
            pid: self.fit_person(pid, embs)
            for pid, embs in gallery.items()
        }

    @staticmethod
    def add_embedding(
        person_prototypes: np.ndarray,
        new_emb: np.ndarray,
    ) -> np.ndarray:
        """在线增量：将新 embedding 合并到最近原型并重算质心。

        Args:
            person_prototypes: (K, D) 已有原型。
            new_emb: (D,) 新嵌入向量。

        Returns:
            (K, D) 更新后的原型。
        """
        prototypes = np.asarray(person_prototypes, dtype=np.float32)
        new_emb = np.asarray(new_emb, dtype=np.float32)

        # 找最近原型
        sims = np.dot(prototypes, new_emb)
        nearest_idx = int(np.argmax(sims))

        # 简单策略：把新向量追加到最近原型并求均值
        prototypes[nearest_idx] = (
            prototypes[nearest_idx] * 0.5 + new_emb * 0.5
        )
        # 重新 L2 归一化
        norm = float(np.linalg.norm(prototypes[nearest_idx]))
        if norm > 1e-12:
            prototypes[nearest_idx] /= norm
        return prototypes

    # ───────── 回退算法 ─────────

    @staticmethod
    def _farthest_point_sampling(
        embeddings: np.ndarray,
        k: int,
    ) -> np.ndarray:
        """Farthest-point 采样选 k 个 exemplar，然后每个点分配最近 exemplar 求均值。"""
        n, d = embeddings.shape
        if k >= n:
            return embeddings.copy()

        # 随机选第一个中心
        indices = [np.random.randint(n)]
        dists = np.full(n, np.inf, dtype=np.float32)

        for _ in range(k - 1):
            last = embeddings[indices[-1]]
            new_dists = 1.0 - np.dot(embeddings, last)  # 余弦距离近似
            dists = np.minimum(dists, new_dists)
            next_idx = int(np.argmax(dists))
            indices.append(next_idx)

        # 分配每个点到最近 exemplar 并求均值
        prototypes = np.zeros((k, d), dtype=np.float32)
        counts = np.zeros(k, dtype=np.int32)
        for i in range(n):
            sims = [float(np.dot(embeddings[i], embeddings[j])) for j in indices]
            best = int(np.argmax(sims))
            prototypes[best] += embeddings[i]
            counts[best] += 1

        for j in range(k):
            if counts[j] > 0:
                prototypes[j] /= counts[j]
        return prototypes


__all__ = ["PrototypeAggregator"]

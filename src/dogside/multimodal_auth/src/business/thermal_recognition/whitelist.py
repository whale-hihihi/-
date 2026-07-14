"""热辐射特征白名单。

src/models/thermal/feature_extractor.py 只暴露 extract_feature(roi) → ndarray，
没有相似度计算和白名单管理。本模块补齐这部分业务能力：
JSON 存储 + 卡方距离（默认）/ 余弦相似度（备选）查询 + 增删注册。

技术路线 §8：S_thermal = 1 / (1 + χ² · λ_sens)，λ_sens 为灵敏度参数。

特征维度：LBP(1888) + Temp(96) + HOG(?) = 多千维，已 L2 归一化。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def _chi_squared_distance(a: np.ndarray, b: np.ndarray, eps: float = 1e-10) -> float:
    """卡方距离 χ² = Σ (h1_i - h2_i)² / (h1_i + h2_i + ε)。

    特征向量（LBP 直方图、温度统计、HOG）分量非负，卡方天然适用于
    直方图类特征的比较。对于 L2 归一化后可能出现微小负值的向量，
    自动做平移使全体非负。

    Args:
        a: 查询特征向量 (已 L2 归一化)
        b: 参考特征向量 (已 L2 归一化)
        eps: 数值稳定项
    Returns:
        χ² 距离，越小越相似
    """
    # 确保非负（L2 归一化后可能产生微小负值）
    offset = float(min(float(a.min()), float(b.min())))
    if offset < 0:
        a = a - offset
        b = b - offset
    diff = a - b
    denom = a + b + eps
    return float(np.sum(diff * diff / denom))


class ThermalWhitelist:
    """热辐射纹理特征白名单。

    Args:
        whitelist_path: JSON 白名单文件路径。
        metric: 距离度量，\"chi2\"（默认）或 \"cosine\"（备选）。
        lambda_sens: χ² 灵敏度参数（仅 metric=\"chi2\" 时生效）。
    """

    def __init__(
        self,
        whitelist_path: str | Path | None = None,
        metric: str = "chi2",
        lambda_sens: float = 0.5,
    ):
        self.path: str | None = str(whitelist_path) if whitelist_path else None
        self.metric: str = metric
        self.lambda_sens: float = float(lambda_sens)
        # gallery: {person_id: np.ndarray (extracted_feature, L2-normed)}
        self.gallery: dict[str, np.ndarray] = {}
        if self.path and os.path.exists(self.path):
            self._load()

    # ───────── 加载 / 保存 ─────────
    def _load(self) -> None:
        with open(self.path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for pid, feature in data.items():
            arr = np.asarray(feature, dtype=np.float32)
            self.gallery[pid] = self._l2norm(arr)

    def save(self, path: str | Path | None = None) -> None:
        """持久化白名单到 JSON。"""
        target = path or self.path
        if not target:
            raise ValueError("save() 需要提供 path 参数或构造时指定 whitelist_path")
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(
                {pid: emb.tolist() for pid, emb in self.gallery.items()},
                f, ensure_ascii=False,
            )
        self.path = str(target)

    # ───────── 注册 / 删除 ─────────
    def register(self, person_id: str, feature: np.ndarray) -> int:
        """注册一个特征向量（覆盖同 ID 的旧值）。返回当前 gallery 大小。"""
        self.gallery[person_id] = self._l2norm(np.asarray(feature, dtype=np.float32))
        return len(self.gallery)

    def register_mean(self, person_id: str, features: list[np.ndarray]) -> int:
        """注册多个特征的均值（白名单注册时推荐）。"""
        if not features:
            raise ValueError("features 不能为空")
        stacked = np.stack([np.asarray(f, dtype=np.float32) for f in features])
        mean = stacked.mean(axis=0)
        return self.register(person_id, mean)

    def unregister(self, person_id: str) -> bool:
        if person_id in self.gallery:
            del self.gallery[person_id]
            return True
        return False

    def list_members(self) -> list[str]:
        return list(self.gallery.keys())

    # ───────── 查询 ─────────
    def match(self, feature: np.ndarray, metric: str | None = None) -> dict:
        """返回最佳匹配。

        Args:
            feature: 查询特征向量。
            metric: 距离度量，None 时使用实例默认 metric。

        Returns:
            {"person_id": str|None, "score": float∈[0,1], "raw_similarity": float,
             "scores": {person_id: score}, "metric": str}
            - metric="chi2": score = 1/(1+χ²·λ_sens)，raw_similarity 为 χ² 值
            - metric="cosine": score = (raw_similarity+1)/2 映射到 [0,1]
            gallery 为空时返回 {"person_id": None, "score": 0.0, ...}
        """
        if not self.gallery:
            return {"person_id": None, "score": 0.0, "raw_similarity": 0.0,
                    "scores": {}, "metric": metric or self.metric}

        _metric = metric or self.metric
        query = self._l2norm(np.asarray(feature, dtype=np.float32))
        scores: dict[str, float] = {}
        for pid, ref in self.gallery.items():
            if _metric == "chi2":
                scores[pid] = _chi_squared_distance(query, ref)
            else:
                scores[pid] = _cosine_similarity(query, ref)

        if _metric == "chi2":
            # 卡方距离：越小越相似
            best_pid = min(scores, key=scores.get)
            chi2_val = scores[best_pid]
            s_thermal = 1.0 / (1.0 + chi2_val * self.lambda_sens)
            return {
                "person_id": best_pid,
                "score": float(s_thermal),
                "raw_similarity": float(chi2_val),
                "scores": scores,
                "metric": "chi2",
            }
        else:
            # 余弦相似度：越大越相似
            best_pid = max(scores, key=scores.get)
            raw_sim = scores[best_pid]
            s_thermal = max(0.0, min(1.0, (raw_sim + 1.0) / 2.0))
            return {
                "person_id": best_pid,
                "score": float(s_thermal),
                "raw_similarity": float(raw_sim),
                "scores": scores,
                "metric": "cosine",
            }

    # ───────── 工具 ─────────
    @staticmethod
    def _l2norm(x: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(x))
        if norm < 1e-12:
            return x.astype(np.float32)
        return (x / norm).astype(np.float32)


__all__ = ["ThermalWhitelist"]

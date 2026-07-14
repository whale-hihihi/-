"""装束白名单存储（任务 B2.3）。

每人录入 N 套日常装束模板（默认 3 套：春夏/秋冬/正式）。
模板由 HSV 直方图 + DressAttributes 组成。

存储格式：data/whitelist/dress/<person_id>.json
    {
        "person_id": "A",
        "outfits": [
            {
                "label": "春夏-T恤",
                "histogram": [...512 floats...],
                "attributes": {"sleeve_length": 0.2, "layer_count": 0.3, ...},
                "weight": 1.0
            },
            ...
        ]
    }
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.models.dress.attribute_classifier import DressAttributes
from src.models.dress.color_histogram import (
    DEFAULT_BINS,
    cosine_similarity,
)


def _histogram_score(query: np.ndarray, template: np.ndarray) -> float:
    """直方图匹配分数。

    直方图向量非负，cosine_similarity 自然落在 [0,1]：
        完全相同 → 1.0
        正交（完全不同颜色）→ 0.0

    比 color_histogram.histogram_match_score（(sim+1)/2）更直观，
    后者对非负向量恒 ≥ 0.5，会让"完全不匹配"也得 0.5 分。
    """
    sim = cosine_similarity(query, template)
    return max(0.0, min(1.0, sim))


@dataclass
class DressOutfit:
    """单套装束模板。"""

    label: str
    histogram: np.ndarray  # (512,) float32
    attributes: DressAttributes
    weight: float = 1.0  # 多套模板的加权（如正式 > 休闲）

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "histogram": self.histogram.tolist(),
            "attributes": self.attributes.to_dict(),
            "weight": self.weight,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DressOutfit":
        return cls(
            label=str(d.get("label", "unknown")),
            histogram=np.asarray(d.get("histogram", []), dtype=np.float32),
            attributes=DressAttributes(
                sleeve_length=float(d.get("attributes", {}).get("sleeve_length", 0.5)),
                layer_count=float(d.get("attributes", {}).get("layer_count", 0.5)),
                brightness=float(d.get("attributes", {}).get("brightness", 0.5)),
                edge_density=float(d.get("attributes", {}).get("edge_density", 0.5)),
            ),
            weight=float(d.get("weight", 1.0)),
        )


@dataclass
class PersonDressProfile:
    """一名白名单成员的装束档案。"""

    person_id: str
    outfits: list[DressOutfit] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "person_id": self.person_id,
            "outfits": [o.to_dict() for o in self.outfits],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PersonDressProfile":
        return cls(
            person_id=str(d.get("person_id", "unknown")),
            outfits=[DressOutfit.from_dict(o) for o in d.get("outfits", [])],
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "PersonDressProfile":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# ───────── 白名单查询 ─────────


class DressWhitelist:
    """装束白名单：聚合多成员的装束档案。

    用法：
        wl = DressWhitelist()
        wl.register_person(profile_A)
        wl.register_person(profile_B)

        # 查询：找最匹配的 (person, outfit)
        result = wl.match(query_histogram, query_attributes)
        # → {"person_id": "A", "outfit_label": "春夏-T恤",
        #    "score": 0.85, "histogram_score": 0.9, "attribute_score": 0.7}
    """

    def __init__(
        self,
        histogram_weight: float = 0.7,
        attribute_weight: float = 0.3,
    ):
        self._profiles: dict[str, PersonDressProfile] = {}
        self.histogram_weight = float(histogram_weight)
        self.attribute_weight = float(attribute_weight)

    # ───────── 注册 ─────────
    def register_person(self, profile: PersonDressProfile) -> int:
        """注册/覆盖一个成员档案。返回当前成员总数。"""
        self._profiles[profile.person_id] = profile
        return len(self._profiles)

    def register_outfit(
        self,
        person_id: str,
        outfit: DressOutfit,
    ) -> int:
        """为某成员追加一套装束（不覆盖其他装束）。返回该成员装束数。"""
        if person_id not in self._profiles:
            self._profiles[person_id] = PersonDressProfile(person_id=person_id)
        self._profiles[person_id].outfits.append(outfit)
        return len(self._profiles[person_id].outfits)

    def unregister(self, person_id: str) -> bool:
        if person_id in self._profiles:
            del self._profiles[person_id]
            return True
        return False

    def list_members(self) -> list[str]:
        return list(self._profiles.keys())

    def get_profile(self, person_id: str) -> PersonDressProfile | None:
        return self._profiles.get(person_id)

    # ───────── 持久化 ─────────
    def save_all(self, dir_path: str | Path) -> int:
        """把每个成员档案保存到 dir_path/<person_id>.json。"""
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        n = 0
        for profile in self._profiles.values():
            profile.save(dir_path / f"{profile.person_id}.json")
            n += 1
        return n

    @classmethod
    def load_all(
        cls,
        dir_path: str | Path,
        histogram_weight: float = 0.7,
        attribute_weight: float = 0.3,
    ) -> "DressWhitelist":
        """从 dir_path 加载所有 *.json。"""
        wl = cls(
            histogram_weight=histogram_weight,
            attribute_weight=attribute_weight,
        )
        dir_path = Path(dir_path)
        if not dir_path.is_dir():
            return wl
        for json_path in sorted(dir_path.glob("*.json")):
            try:
                profile = PersonDressProfile.load(json_path)
                wl.register_person(profile)
            except Exception:  # noqa: BLE001
                continue
        return wl

    # ───────── 查询 ─────────
    def match(
        self,
        query_histogram: np.ndarray,
        query_attributes: DressAttributes,
    ) -> dict:
        """找最匹配的成员 + 装束。

        Returns:
            {
                "person_id": str | None,
                "outfit_label": str | None,
                "score": float ∈ [0, 1],
                "histogram_score": float ∈ [0, 1],
                "attribute_score": float ∈ [0, 1],
                "all_scores": {person_id: best_score}
            }
            空白名单时返回 score=0。
        """
        if not self._profiles:
            return {
                "person_id": None,
                "outfit_label": None,
                "score": 0.0,
                "histogram_score": 0.0,
                "attribute_score": 0.0,
                "all_scores": {},
            }

        all_scores: dict[str, float] = {}
        best = None
        for pid, profile in self._profiles.items():
            for outfit in profile.outfits:
                h_score = _histogram_score(query_histogram, outfit.histogram)
                from src.models.dress.attribute_classifier import attributes_match_score
                a_score = attributes_match_score(query_attributes, outfit.attributes)
                combined = (
                    self.histogram_weight * h_score
                    + self.attribute_weight * a_score
                ) * outfit.weight
                # 记录该 person 最佳分数
                if pid not in all_scores or combined > all_scores[pid]:
                    all_scores[pid] = combined
                if best is None or combined > best["score"]:
                    best = {
                        "person_id": pid,
                        "outfit_label": outfit.label,
                        "score": float(combined),
                        "histogram_score": float(h_score),
                        "attribute_score": float(a_score),
                    }
        best["all_scores"] = all_scores
        return best


__all__ = [
    "DressOutfit",
    "PersonDressProfile",
    "DressWhitelist",
]

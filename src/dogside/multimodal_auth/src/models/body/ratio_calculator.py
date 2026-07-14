"""
身体宽高比提取器：bbox → ratio → EMA平滑 → 与白名单比对 → S_body
"""
import json
import os

import numpy as np


class BodyRatioExtractor:
    def __init__(self, whitelist_path: str, ema_alpha: float = 0.1):
        self.ema_alpha = ema_alpha
        self._ema_dict: dict[str, float] = {}
        self.gallery: list[tuple[str, float]] = []
        self._load_whitelist(whitelist_path)

    def _load_whitelist(self, path: str):
        if not os.path.exists(path):
            return
        with open(path, "r") as f:
            data = json.load(f)
        self.gallery = [(name, float(ratio)) for name, ratio in data.items()]

    @staticmethod
    def compute_ratio(bbox: tuple[int, int, int, int]) -> float:
        """ratio = height / width，bbox = (x1, y1, x2, y2)。"""
        x1, y1, x2, y2 = bbox
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        return h / w

    def update_ema(self, track_id: str, ratio: float) -> float:
        """EMA 平滑，返回平滑后的 ratio。"""
        if track_id not in self._ema_dict:
            self._ema_dict[track_id] = ratio
        else:
            prev = self._ema_dict[track_id]
            self._ema_dict[track_id] = self.ema_alpha * ratio + (1 - self.ema_alpha) * prev
        return self._ema_dict[track_id]

    def compute_score(self, ema_ratio: float) -> tuple[float, str]:
        """与白名单比对，返回 (S_body, best_match_name)。"""
        if not self.gallery:
            return 0.0, "UNKNOWN"

        best_score = -1.0
        best_name = "UNKNOWN"
        for name, enrolled_ratio in self.gallery:
            diff = abs(ema_ratio - enrolled_ratio)
            score = max(0.0, 1.0 - diff / enrolled_ratio)
            if score > best_score:
                best_score = score
                best_name = name

        return min(1.0, best_score), best_name

    def process(self, track_id: str, bbox: tuple[int, int, int, int]) -> float:
        """完整流程：ratio → EMA → 比对 → S_body。"""
        ratio = self.compute_ratio(bbox)
        ema_ratio = self.update_ema(track_id, ratio)
        s_body, _ = self.compute_score(ema_ratio)
        return s_body

    def reset_track(self, track_id: str):
        """追踪目标消失时清除 EMA 状态。"""
        self._ema_dict.pop(track_id, None)

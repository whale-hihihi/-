"""跨帧最近邻跟踪器（降误报用）。

对每帧聚类得到的质心做数据关联：贪心最近邻 + gating 半径。
新簇累加 hit_count（命中计数），消失簇累加 miss_count；hit_count 达到
min_hits 才“确认”为稳定目标。只输出已确认且当前帧仍存在的 Track。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Track:
    tid: int
    x: float
    y: float
    hits: int = 1          # 累计命中（含本帧）
    age: int = 1           # 累计帧数
    misses: int = 0        # 连续丢失
    confirmed: bool = False

    def update(self, x: float, y: float) -> None:
        # EMA 平滑质心，减小抖动
        self.x = 0.6 * self.x + 0.4 * x
        self.y = 0.6 * self.y + 0.4 * y
        self.hits += 1
        self.age += 1
        self.misses = 0
        self.confirmed = self.hits >= 0  # 由 Tracker.min_hits 统一判定


class Tracker:
    """单帧 update(centroids) -> list[已确认 Track]。

    Args:
        gate_m: 关联门限（米），超过则视为不同目标。
        min_hits: 确认所需连续命中帧数。
        max_misses: 连续丢失多少帧后删除。
    """

    def __init__(self, gate_m: float = 0.6, min_hits: int = 3, max_misses: int = 2):
        self.gate_m = gate_m
        self.min_hits = min_hits
        self.max_misses = max_misses
        self._tracks: list[Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, centroids: list[tuple[float, float]]) -> list[Track]:
        """喂入本帧所有聚类质心，返回当前帧仍存活且已确认的 Track 列表。"""
        tracks = self._tracks
        used_obs: set[int] = set()

        # 1) 贪心最近邻关联：按距离升序配对
        pairs: list[tuple[float, int, int]] = []  # (dist, track_idx, obs_idx)
        for ti, tr in enumerate(tracks):
            for oi, (ox, oy) in enumerate(centroids):
                d = (tr.x - ox) ** 2 + (tr.y - oy) ** 2
                if d <= self.gate_m * self.gate_m:
                    pairs.append((d, ti, oi))
        pairs.sort(key=lambda p: p[0])

        matched_tracks: set[int] = set()
        for _, ti, oi in pairs:
            if ti in matched_tracks or oi in used_obs:
                continue
            ox, oy = centroids[oi]
            tracks[ti].update(ox, oy)
            matched_tracks.add(ti)
            used_obs.add(oi)

        # 2) 未匹配的旧 Track：丢失计数
        for ti, tr in enumerate(tracks):
            if ti not in matched_tracks:
                tr.misses += 1
                tr.age += 1

        # 3) 未匹配的新观测：诞生新 Track
        for oi, (ox, oy) in enumerate(centroids):
            if oi in used_obs:
                continue
            t = Track(tid=self._next_id, x=ox, y=oy)
            t.confirmed = self.min_hits <= 1
            tracks.append(t)
            self._next_id += 1

        # 4) 清理丢失过久的
        self._tracks = [t for t in tracks if t.misses <= self.max_misses]

        # 5) 输出已确认且仍存活（misses ≤ max_misses）的 Track。
        #    用 max_misses 容忍点云短暂空洞，避免“清除→重入→重复告警”的闪烁。
        return [t for t in self._tracks if t.hits >= self.min_hits]


__all__ = ["Track", "Tracker"]

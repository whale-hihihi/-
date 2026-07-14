"""LiDAR 入侵检测核心（纯函数，无 ROS 依赖，便于单测）。

流程：高度带过滤 → 栅格连通聚类 → 人体尺寸过滤 → 跨帧跟踪确认 → 围栏判定。

输入点云须是 odom（世界）坐标系——go2_ros2_sdk 的 point_cloud2 已是 odom 帧，
聚类质心即世界米坐标，与 fence 多边形坐标系一致。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fence_geo import FenceSet
from .tracker import Tracker


@dataclass
class Intrusion:
    track_id: int
    x: float              # 世界坐标米
    y: float
    size_m: float         # 簇最大外接尺寸
    n_pts: int
    hits: int
    fence_name: str
    level: str


class LidarIntrusionDetector:
    """单帧 process(points_xyz) -> list[Intrusion]。

    Args:
        fence_set: 围栏集合；只对落入 intrude 围栏的确认目标输出。
        tracker:   跨帧跟踪器。
        z_min/z_max: 人体高度带（躯干），过滤地面与高处噪声。
        range_max:   只考虑此半径内的点（米），超出太稀疏。
        cell:        聚类栅格边长（米），≈ DBSCAN 的 eps。
        min_pts:     簇最少点数。
        size_min/size_max: 簇最大外接边长范围（米），过滤非人体目标。
    """

    def __init__(
        self,
        fence_set: FenceSet,
        tracker: Tracker,
        z_min: float = 0.3,
        z_max: float = 1.8,
        range_max: float = 12.0,
        cell: float = 0.15,
        min_pts: int = 8,
        size_min: float = 0.3,
        size_max: float = 1.0,
    ) -> None:
        self.fence_set = fence_set
        self.tracker = tracker
        self.z_min = z_min
        self.z_max = z_max
        self.range_max = range_max
        self.cell = cell
        self.min_pts = min_pts
        self.size_min = size_min
        self.size_max = size_max

    def process(self, points_xyz: np.ndarray) -> list[Intrusion]:
        """points_xyz: (N,3) float，列为 x,y,z（世界/odom 米）。"""
        if points_xyz is None or len(points_xyz) == 0:
            confirmed = self.tracker.update([])
            return self._to_intrusions(confirmed)

        x = points_xyz[:, 0]
        y = points_xyz[:, 1]
        z = points_xyz[:, 2]

        # 1) 高度带 + 距离过滤
        hband = (z >= self.z_min) & (z <= self.z_max)
        rng = (x * x + y * y) <= self.range_max * self.range_max
        mask = hband & rng
        if not np.any(mask):
            confirmed = self.tracker.update([])
            return self._to_intrusions(confirmed)

        xy = np.column_stack([x[mask], y[mask]])

        # 2) 栅格连通聚类 + 3) 人体尺寸过滤
        clusters = _cluster_grid(xy, self.cell, self.min_pts)
        kept = [(cx, cy, size, n) for cx, cy, size, n in clusters
                if self.size_min <= size <= self.size_max]
        centroids = [(cx, cy) for cx, cy, _, _ in kept]

        # 4) 跟踪确认
        confirmed = self.tracker.update(centroids)

        # 5) 围栏判定（最近簇取尺寸/点数）
        return self._to_intrusions(confirmed, kept)

    def _to_intrusions(
        self,
        tracks: list,
        kept_clusters: list[tuple[float, float, float, int]] | None = None,
    ) -> list[Intrusion]:
        kept_clusters = kept_clusters or []
        out: list[Intrusion] = []
        for t in tracks:
            hit = self.fence_set.intrudes(t.x, t.y)
            if hit is None:
                continue
            fence_name, level = hit
            size, n = 0.0, 0
            if kept_clusters:
                best = min(kept_clusters, key=lambda c: (t.x - c[0]) ** 2 + (t.y - c[1]) ** 2)
                size, n = best[2], best[3]
            out.append(Intrusion(
                track_id=t.tid,
                x=round(t.x, 2),
                y=round(t.y, 2),
                size_m=round(size, 2),
                n_pts=n,
                hits=t.hits,
                fence_name=fence_name,
                level=level,
            ))
        return out


def _cluster_grid(
    xy: np.ndarray, cell: float, min_pts: int
) -> list[tuple[float, float, float, int]]:
    """栅格连通域聚类（≈ DBSCAN, eps=cell）。

    返回 [(cx, cy, max_bbox_side, n_pts), ...]。
    """
    if cell <= 0 or len(xy) == 0:
        return []

    cells = np.floor(xy / cell).astype(np.int64)
    keys = [tuple(c) for c in cells]
    occupied = set(keys)

    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(c):
        root = c
        while parent[root] != root:
            parent[root] = parent[parent[root]]
            root = parent[root]
        return root

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for k in keys:
        if k not in parent:
            parent[k] = k
    for k in keys:
        cx0, cy0 = k
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nb = (cx0 + dx, cy0 + dy)
                if nb in occupied:
                    union(k, nb)

    groups: dict[tuple[int, int], list[int]] = {}
    for i, k in enumerate(keys):
        groups.setdefault(find(k), []).append(i)

    out: list[tuple[float, float, float, int]] = []
    for idxs in groups.values():
        if len(idxs) < min_pts:
            continue
        pts = xy[idxs]
        cx = float(pts[:, 0].mean())
        cy = float(pts[:, 1].mean())
        w = float(pts[:, 0].max() - pts[:, 0].min())
        h = float(pts[:, 1].max() - pts[:, 1].min())
        out.append((cx, cy, max(w, h), len(idxs)))
    return out


__all__ = ["Intrusion", "LidarIntrusionDetector"]

"""围栏几何与加载（vendored）。

几何函数从 `src/dogside/multimodal_auth/src/business/fence/geometry.py` 移植，
保证与主仓库围栏判定算法一致；此处不跨包 import multimodal_auth，避免
ros2_ws 包对其内部路径的脆弱依赖。

坐标系：多边形与世界点均为“机器狗世界坐标（米）”，与 go2_ros2_sdk 发布的
odom 帧 point_cloud2 一致，无需额外变换。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

# 告警级别（由宽到严），与 fence_config.LEVEL_* 一致
LEVEL_SAFE = "safe"
LEVEL_RESTRICTED = "restricted"
LEVEL_FORBIDDEN = "forbidden"

# 级别 → 是否构成入侵（safe 区不报警）
LEVEL_INTRUSIVE = {LEVEL_RESTRICTED, LEVEL_FORBIDDEN}


@dataclass
class Fence:
    """单条围栏。polygon 为 (N,2) 世界坐标米。"""

    name: str
    polygon: np.ndarray
    level: str = LEVEL_FORBIDDEN
    enabled: bool = True

    def __post_init__(self) -> None:
        self.polygon = np.asarray(self.polygon, dtype=np.float64)
        if self.polygon.ndim != 2 or self.polygon.shape[1] != 2 or self.polygon.shape[0] < 3:
            raise ValueError(f"polygon 需 (N,2) 且 N≥3，实际 {self.polygon.shape}")


@dataclass
class FenceSet:
    fences: list[Fence] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> "FenceSet":
        """从 GeoJSON 文件或目录加载。

        兼容 multimodal_auth 的 fence_config 格式：
          - 单条：顶层 dict 含 polygon
          - 多条：{"fences": [...]}
          - 顶层 list
        """
        p = Path(path)
        if p.is_dir():
            fences: list[Fence] = []
            for f in sorted(p.glob("*.json")) + sorted(p.glob("*.geojson")):
                fences.extend(cls._load_file(f))
            return cls(fences=fences)
        return cls(fences=cls._load_file(p))

    @staticmethod
    def _load_file(p: Path) -> list[Fence]:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return []
        items: list[dict] = []
        if isinstance(data, list):
            items = [d for d in data if isinstance(d, dict)]
        elif isinstance(data, dict):
            items = data.get("fences") or ([data] if "polygon" in data else [])
        out: list[Fence] = []
        for d in items:
            try:
                out.append(Fence(
                    name=str(d.get("name", "unnamed")),
                    polygon=np.asarray(d.get("polygon", []), dtype=np.float64),
                    level=str(d.get("level", LEVEL_FORBIDDEN)),
                    enabled=bool(d.get("enabled", True)),
                ))
            except (ValueError, TypeError):
                continue
        return out

    def intrudes(self, x: float, y: float) -> tuple[str, str] | None:
        """点是否落在任一入侵围栏内。返回 (name, level) 或 None。

        取最严级别（forbidden > restricted）。
        """
        best: tuple[str, str] | None = None
        for f in self.fences:
            if not f.enabled or f.level not in LEVEL_INTRUSIVE:
                continue
            if point_in_polygon((x, y), f.polygon):
                if best is None or f.level == LEVEL_FORBIDDEN:
                    best = (f.name, f.level)
                    if f.level == LEVEL_FORBIDDEN:
                        break
        return best


def point_in_polygon(
    point: tuple[float, float] | np.ndarray,
    polygon: np.ndarray,
    *,
    include_boundary: bool = True,
) -> bool:
    """射线法判定点是否在多边形内（含凹多边形）。

    边界点当 include_boundary=True 时视为在内（保守，告警敏感）。
    """
    if point is None:
        return False
    polygon = np.asarray(polygon, dtype=np.float64)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or polygon.shape[0] < 3:
        return False

    px, py = float(point[0]), float(point[1])
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        if include_boundary and _point_on_segment(px, py, xi, yi, xj, yj):
            return True

        if (yi > py) != (yj > py):
            x_intersect = (xj - xi) * (py - yi) / (yj - yi) + xi
            if px < x_intersect:
                inside = not inside
        j = i
    return inside


def _point_on_segment(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float, eps: float = 1e-9
) -> bool:
    cross = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)
    if abs(cross) > eps * max(1.0, abs(x2 - x1), abs(y2 - y1)):
        return False
    dot = (px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)
    sq_len = (x2 - x1) ** 2 + (y2 - y1) ** 2
    if sq_len < eps:
        return abs(px - x1) < eps and abs(py - y1) < eps
    return -eps <= dot <= sq_len + eps


def distance_to_polygon(point: tuple[float, float] | np.ndarray, polygon: np.ndarray) -> float:
    """点到多边形最近边的欧氏距离（始终为正）。"""
    if point is None:
        return float("inf")
    polygon = np.asarray(polygon, dtype=np.float64)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or polygon.shape[0] < 3:
        return float("inf")
    px, py = float(point[0]), float(point[1])
    min_d = float("inf")
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        d = _point_to_segment(px, py, x1, y1, x2, y2)
        if d < min_d:
            min_d = d
    return min_d


def _point_to_segment(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return float(np.hypot(px - x1, py - y1))
    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    return float(np.hypot(px - (x1 + t * dx), py - (y1 + t * dy)))


__all__ = [
    "Fence",
    "FenceSet",
    "point_in_polygon",
    "distance_to_polygon",
    "LEVEL_FORBIDDEN",
    "LEVEL_RESTRICTED",
    "LEVEL_SAFE",
]

"""围栏几何判定（任务 B3.2）。

实现：
- point_in_polygon：射线法判定点是否在多边形内（含凹多边形）
- bbox_center：从 bbox 提取中心点
- distance_to_polygon：点到多边形边界的最短距离
"""
from __future__ import annotations

from typing import Iterable

import numpy as np


def bbox_center(
    bbox: tuple[int, int, int, int] | list[int] | np.ndarray | object,
) -> tuple[float, float] | None:
    """从各种 bbox 表示中提取中心点。

    支持格式：
        - (x1, y1, x2, y2) tuple/list/ndarray
        - 有 x1/y1/x2/y2 属性的对象
        - 有 to_list() 方法的对象
    """
    if bbox is None:
        return None
    if hasattr(bbox, "to_list"):
        bl = bbox.to_list()
    elif hasattr(bbox, "x1"):
        bl = [bbox.x1, bbox.y1, bbox.x2, bbox.y2]
    elif isinstance(bbox, (tuple, list, np.ndarray)) and len(bbox) >= 4:
        bl = list(bbox[:4])
    else:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bl[:4])
    except (TypeError, ValueError):
        return None
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def point_in_polygon(
    point: tuple[float, float] | np.ndarray,
    polygon: np.ndarray,
    *,
    include_boundary: bool = True,
) -> bool:
    """射线法判定点是否在多边形内。

    Args:
        point: (x, y)。
        polygon: (N, 2) 顶点列表（首尾顶点可相同也可不同）。
        include_boundary: True 时边界点视为在内（保守策略，告警敏感）。

    Returns:
        True if 在内部（或边界，当 include_boundary=True）。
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

        # 边界检查：点在边 (i, j) 上 → include_boundary 决定
        if include_boundary and _point_on_segment(px, py, xi, yi, xj, yj):
            return True

        # 射线法核心：判断水平射线是否穿过边
        if ((yi > py) != (yj > py)):
            x_intersect = xi + (yj - yi) and (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi
            # 修正：标准公式
            x_intersect = (xj - xi) * (py - yi) / (yj - yi) + xi
            if px < x_intersect:
                inside = not inside
        j = i
    return inside


def _point_on_segment(
    px: float, py: float,
    x1: float, y1: float,
    x2: float, y2: float,
    eps: float = 1e-9,
) -> bool:
    """点是否在线段上（含端点）。"""
    # 叉积为 0（共线）+ 点积在端点之间
    cross = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)
    if abs(cross) > eps * max(1.0, abs(x2 - x1), abs(y2 - y1)):
        return False
    dot = (px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)
    squared_len = (x2 - x1) ** 2 + (y2 - y1) ** 2
    if squared_len < eps:
        return abs(px - x1) < eps and abs(py - y1) < eps
    return 0.0 - eps <= dot <= squared_len + eps


def distance_to_polygon(
    point: tuple[float, float] | np.ndarray,
    polygon: np.ndarray,
) -> float:
    """点到多边形边界的最短距离（点在内部时为正，外部为负的相反数？）。

    简化：始终返回正距离（点到最近边的欧氏距离）。
    内部点返回到最近边的距离（值 > 0），外部点同样。
    """
    if point is None:
        return float("inf")
    polygon = np.asarray(polygon, dtype=np.float64)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or polygon.shape[0] < 3:
        return float("inf")

    px, py = float(point[0]), float(point[1])
    min_dist = float("inf")
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        d = _point_to_segment_distance(px, py, x1, y1, x2, y2)
        if d < min_dist:
            min_dist = d
    return min_dist


def _point_to_segment_distance(
    px: float, py: float,
    x1: float, y1: float,
    x2: float, y2: float,
) -> float:
    """点到线段的最短距离。"""
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        # 线段退化成点
        return float(np.hypot(px - x1, py - y1))
    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return float(np.hypot(px - proj_x, py - proj_y))


__all__ = [
    "bbox_center",
    "point_in_polygon",
    "distance_to_polygon",
]

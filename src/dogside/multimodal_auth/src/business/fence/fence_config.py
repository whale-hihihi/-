"""电子围栏定义与持久化（任务 B3.1）。

GeoJSON 风格的简化格式：每条围栏记录是一个多边形 + 元数据。

存储格式：data/fences/<name>.geojson
    {
        "name": "禁止区-A",
        "level": "forbidden",        // forbidden | restricted | safe
        "color": "#FF0000",
        "polygon": [[x1,y1], [x2,y2], ..., [x1,y1]],   // 闭合多边形（机器狗世界坐标，米）
        "description": "机房入口禁区",
        "enabled": true,
        "min_distance_m": 0.0,        // 可选：仅当目标距离 ≥ 此值时启用
        "max_distance_m": 100.0
    }
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


# 告警级别（由宽到严）
LEVEL_SAFE = "safe"
LEVEL_RESTRICTED = "restricted"
LEVEL_FORBIDDEN = "forbidden"

VALID_LEVELS = (LEVEL_SAFE, LEVEL_RESTRICTED, LEVEL_FORBIDDEN)

# 级别 → 决策覆盖映射
LEVEL_TO_DECISION = {
    LEVEL_SAFE: None,             # safe 区不影响决策
    LEVEL_RESTRICTED: "YELLOW",   # 受限区强制 YELLOW
    LEVEL_FORBIDDEN: "RED",       # 禁区强制 RED
}


@dataclass
class FenceRegion:
    """单条围栏记录。

    polygon 是 Nx2 的世界坐标点列表（米）。
    """

    name: str
    polygon: np.ndarray  # shape (N, 2)
    level: str = LEVEL_FORBIDDEN
    color: str = "#FF0000"
    description: str = ""
    enabled: bool = True
    min_distance_m: float = 0.0
    max_distance_m: float = float("inf")

    def __post_init__(self) -> None:
        if self.level not in VALID_LEVELS:
            raise ValueError(f"无效 level: {self.level}，合法值: {VALID_LEVELS}")
        self.polygon = np.asarray(self.polygon, dtype=np.float64)
        if self.polygon.ndim != 2 or self.polygon.shape[1] != 2:
            raise ValueError(
                f"polygon 必须是 (N, 2) 形状，实际 {self.polygon.shape}"
            )
        if self.polygon.shape[0] < 3:
            raise ValueError(f"多边形至少 3 个顶点，实际 {self.polygon.shape[0]}")

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "level": self.level,
            "color": self.color,
            "polygon": self.polygon.tolist(),
            "description": self.description,
            "enabled": self.enabled,
            "min_distance_m": self.min_distance_m,
            "max_distance_m": self.max_distance_m if self.max_distance_m != float("inf") else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FenceRegion":
        return cls(
            name=str(d.get("name", "unnamed")),
            polygon=np.asarray(d.get("polygon", []), dtype=np.float64),
            level=str(d.get("level", LEVEL_FORBIDDEN)),
            color=str(d.get("color", "#FF0000")),
            description=str(d.get("description", "")),
            enabled=bool(d.get("enabled", True)),
            min_distance_m=float(d.get("min_distance_m", 0.0)),
            max_distance_m=float(d.get("max_distance_m", float("inf")) or float("inf")),
        )

    def applies_to_distance(self, distance: float | None) -> bool:
        """目标距离是否在此围栏的激活范围内。"""
        if distance is None:
            return True  # 距离未知时一律启用
        return self.min_distance_m <= distance <= self.max_distance_m


@dataclass
class FenceConfig:
    """围栏集合（一个区域可能有多个围栏）。"""

    regions: list[FenceRegion] = field(default_factory=list)
    source_path: str | None = None  # 加载来源（便于热加载比较 mtime）

    @classmethod
    def from_json(cls, path: str | Path) -> "FenceConfig":
        """从 JSON 文件加载。

        支持两种格式：
            1. 单条围栏：直接是 FenceRegion 的 dict
            2. 多条围栏：{"fences": [...]} 或顶层是 list
        """
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        regions: list[FenceRegion] = []
        if isinstance(data, list):
            for item in data:
                regions.append(FenceRegion.from_dict(item))
        elif isinstance(data, dict):
            if "fences" in data:
                for item in data["fences"]:
                    regions.append(FenceRegion.from_dict(item))
            elif "polygon" in data:
                regions.append(FenceRegion.from_dict(data))
            else:
                raise ValueError("JSON 必须含 'fences' 数组或顶层 polygon")
        else:
            raise ValueError(f"不支持的 JSON 类型: {type(data)}")

        return cls(regions=regions, source_path=str(path))

    @classmethod
    def load_dir(cls, dir_path: str | Path) -> "FenceConfig":
        """从目录加载所有 *.geojson / *.json。"""
        dir_path = Path(dir_path)
        if not dir_path.is_dir():
            return cls()
        all_regions: list[FenceRegion] = []
        for p in sorted(dir_path.glob("*.json")) + sorted(dir_path.glob("*.geojson")):
            try:
                cfg = cls.from_json(p)
                all_regions.extend(cfg.regions)
            except Exception:  # noqa: BLE001
                continue
        return cls(regions=all_regions, source_path=str(dir_path))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"fences": [r.to_dict() for r in self.regions]}, f,
                      indent=2, ensure_ascii=False)

    def add_region(self, region: FenceRegion) -> None:
        self.regions.append(region)

    def remove_region(self, name: str) -> bool:
        before = len(self.regions)
        self.regions = [r for r in self.regions if r.name != name]
        return len(self.regions) < before

    def list_names(self) -> list[str]:
        return [r.name for r in self.regions]


__all__ = [
    "LEVEL_SAFE",
    "LEVEL_RESTRICTED",
    "LEVEL_FORBIDDEN",
    "VALID_LEVELS",
    "LEVEL_TO_DECISION",
    "FenceRegion",
    "FenceConfig",
]

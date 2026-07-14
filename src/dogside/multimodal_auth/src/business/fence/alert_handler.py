"""围栏告警处理 + 热加载（任务 B3.3 + B3.4）。

FenceAlertHandler 提供：
- check_bbox(target, distance) → FenceViolation | None
- 多个围栏同时命中时取最严级别
- 文件 watcher：通过 mtime 轮询自动重载（无需 watchdog 依赖）

FrameOrchestrator 集成路径：
    handler = FenceAlertHandler(config_path="data/fences/")
    handler.start_watcher()  # 后台轮询

    if (violation := handler.check_bbox(target, distance)) is not None:
        # 立即覆盖决策：RED / YELLOW
        decision = violation.decision
        # 跳过融合链路（节省计算）
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.business.fence.fence_config import (
    LEVEL_FORBIDDEN,
    LEVEL_RESTRICTED,
    LEVEL_SAFE,
    LEVEL_TO_DECISION,
    FenceConfig,
    FenceRegion,
)
from src.business.fence.geometry import bbox_center, point_in_polygon
from src.core.logging.logging_config import get_safe_logger


@dataclass
class FenceViolation:
    """围栏违规事件。"""

    track_id: str | None
    region_name: str
    level: str
    decision: str | None  # "RED" / "YELLOW" / None（safe 区）
    bbox_center: tuple[float, float] | None = None
    distance_to_boundary: float = float("inf")
    matched_target_distance: float | None = None


class FenceAlertHandler:
    """围栏告警处理器。

    用法：
        handler = FenceAlertHandler()
        handler.load_dir("data/fences/")
        handler.start_watcher()

        violation = handler.check_bbox(target, distance=5.0)
        if violation and violation.decision == "RED":
            # 跳过融合，直接 RED
            blackboard.write_feature(track_id, ..., meta={"fence_violation": ...})

    线程安全：内部用 RLock 保护 regions 的读写。
    """

    def __init__(
        self,
        config: FenceConfig | None = None,
        poll_interval: float = 5.0,
    ):
        self._lock = threading.RLock()
        self._config: FenceConfig = config or FenceConfig()
        self._source_path: Path | None = None
        self._last_mtime: float = 0.0
        self.poll_interval = float(poll_interval)
        self.logger = get_safe_logger("FenceAlertHandler")

        # 文件 watcher 状态
        self._watcher_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        # 加载失败次数（用于抑制重复日志）
        self._reload_failures: int = 0

    # ───────── 加载 ─────────
    def load_dir(self, dir_path: str | Path) -> int:
        """从目录加载所有围栏 JSON。返回加载数量。"""
        with self._lock:
            self._config = FenceConfig.load_dir(dir_path)
            self._source_path = Path(dir_path)
            self._last_mtime = self._compute_dir_mtime(self._source_path)
            return len(self._config.regions)

    def load_file(self, path: str | Path) -> int:
        """从单个 JSON 文件加载（覆盖现有）。"""
        with self._lock:
            self._config = FenceConfig.from_json(path)
            self._source_path = Path(path)
            self._last_mtime = self._source_path.stat().st_mtime if self._source_path.exists() else 0.0
            return len(self._config.regions)

    def set_config(self, config: FenceConfig) -> None:
        """直接覆盖配置（测试用）。"""
        with self._lock:
            self._config = config

    @property
    def regions(self) -> list[FenceRegion]:
        with self._lock:
            return list(self._config.regions)

    def list_regions(self) -> list[str]:
        with self._lock:
            return self._config.list_names()

    # ───────── 检测 ─────────
    def check_bbox(
        self,
        target: Any,
        distance: float | None = None,
    ) -> FenceViolation | None:
        """检查 target 的 bbox 中心是否落入任何围栏。

        多个围栏同时命中时返回 level 最严的（forbidden > restricted > safe）。

        Args:
            target: VerifiedTarget（含 bbox 属性）。
            distance: 可选的目标距离（用于 min/max_distance_m 过滤）。

        Returns:
            FenceViolation 或 None。
        """
        bbox = getattr(target, "bbox", None)
        center = bbox_center(bbox)
        if center is None:
            return None

        track_id = getattr(target, "track_id", None)

        with self._lock:
            regions = list(self._config.regions)

        # 收集所有命中
        violations: list[FenceViolation] = []
        for region in regions:
            if not region.enabled:
                continue
            if not region.applies_to_distance(distance):
                continue
            if not point_in_polygon(center, region.polygon):
                continue
            violations.append(FenceViolation(
                track_id=track_id,
                region_name=region.name,
                level=region.level,
                decision=LEVEL_TO_DECISION.get(region.level),
                bbox_center=center,
                matched_target_distance=distance,
            ))

        if not violations:
            return None

        # 取最严级别
        return self._strictest(violations)

    @staticmethod
    def _strictest(violations: list[FenceViolation]) -> FenceViolation:
        """取最严级别（forbidden > restricted > safe）。"""
        severity = {LEVEL_FORBIDDEN: 3, LEVEL_RESTRICTED: 2, LEVEL_SAFE: 1}
        return max(violations, key=lambda v: severity.get(v.level, 0))

    # ───────── 文件 watcher ─────────
    def start_watcher(self) -> None:
        """启动后台 mtime 轮询线程。"""
        if self._watcher_thread is not None:
            return
        if self._source_path is None:
            raise RuntimeError("必须先 load_dir 或 load_file 才能启动 watcher")
        self._stop_event.clear()
        self._watcher_thread = threading.Thread(
            target=self._watch_loop, name="FenceWatcher", daemon=True,
        )
        self._watcher_thread.start()

    def stop_watcher(self, timeout: float = 1.0) -> None:
        if self._watcher_thread is None:
            return
        self._stop_event.set()
        self._watcher_thread.join(timeout=timeout)
        self._watcher_thread = None

    def _watch_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self._check_and_reload():
                    n = len(self._config.regions)
                    self.logger.info(f"围栏配置已热重载，共 {n} 条")
            except Exception:  # noqa: BLE001
                self._reload_failures += 1
            if self._stop_event.wait(self.poll_interval):
                break

    def _check_and_reload(self) -> bool:
        """检查 mtime 是否变化，变化则重载。"""
        if self._source_path is None:
            return False
        current = self._compute_mtime(self._source_path)
        if current <= self._last_mtime:
            return False
        try:
            if self._source_path.is_dir():
                new_config = FenceConfig.load_dir(self._source_path)
            else:
                new_config = FenceConfig.from_json(self._source_path)
        except Exception:  # noqa: BLE001
            return False
        with self._lock:
            self._config = new_config
            self._last_mtime = current
        return True

    @staticmethod
    def _compute_mtime(path: Path) -> float:
        if path.is_file():
            return path.stat().st_mtime
        if path.is_dir():
            return FenceAlertHandler._compute_dir_mtime(path)
        return 0.0

    @staticmethod
    def _compute_dir_mtime(dir_path: Path) -> float:
        """目录下所有 json 文件的最新 mtime。"""
        if not dir_path.is_dir():
            return 0.0
        try:
            files = list(dir_path.glob("*.json")) + list(dir_path.glob("*.geojson"))
            if not files:
                return 0.0
            return max(f.stat().st_mtime for f in files)
        except OSError:
            return 0.0


__all__ = ["FenceViolation", "FenceAlertHandler"]

"""系统生命周期管理器。

负责管理 FrameOrchestrator 及其依赖组件的启动、停止、健康检查、
状态查询。提供单例入口便于 relay/REST API 使用。

不直接实例化重模型（OpenGait/ArcFace）：构造时由调用方注入已实例化
的算法组件，避免在测试环境拉起完整模型。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from src.core.logging.logging_config import get_safe_logger
from src.data.interfaces.blackboard_interface import Blackboard, get_blackboard
from src.business.fusion_engine.fusion_scorer import FusionScorer
from src.business.alert_management.traffic_light import TrafficLightDecider


class SystemState(str, Enum):
    INIT = "init"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


@dataclass
class HealthReport:
    """健康检查快照。"""

    state: SystemState
    uptime_sec: float
    frame_count: int
    avg_latency_ms: float
    fps: float
    active_tracks: int
    decisions: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "state": self.state.value,
            "uptime_sec": round(self.uptime_sec, 2),
            "frame_count": self.frame_count,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "fps": round(self.fps, 2),
            "active_tracks": self.active_tracks,
            "decisions": dict(self.decisions),
            "errors": dict(self.errors),
        }


class SystemManager:
    """系统生命周期管理器，线程安全。

    使用方式（典型）：
        mgr = SystemManager()
        mgr.configure(rgb_pipeline=..., gait_processor=..., ...)
        mgr.start()
        while running:
            mgr.process_frame(frame)
        mgr.stop()
    """

    def __init__(self, blackboard: Blackboard | None = None):
        self.logger = get_safe_logger("SystemManager")
        self.blackboard = blackboard or get_blackboard()
        self._lock = threading.RLock()
        self._state: SystemState = SystemState.INIT

        # 注入的组件
        self._orchestrator: Any | None = None
        self._components: dict[str, Any] = {}

        # 运行时统计
        self._start_time: float = 0.0
        self._stop_time: float = 0.0
        self._frame_count: int = 0
        self._errors: dict[str, str] = {}

        # 帧处理锁（同一时刻只允许一个 process_frame 调用）
        self._frame_lock = threading.Lock()

    # ───────── 配置 ─────────
    def configure(self, orchestrator: Any, **components: Any) -> None:
        """注入 FrameOrchestrator 及其依赖。

        Args:
            orchestrator: FrameOrchestrator 实例（已注入全部依赖）。
            **components: 任意命名组件引用，仅用于审计和 reset 调用。
        """
        with self._lock:
            if self._state == SystemState.RUNNING:
                raise RuntimeError("运行中不能重新 configure")
            self._orchestrator = orchestrator
            self._components = dict(components)
            self._state = SystemState.INIT

    # ───────── 生命周期 ─────────
    def start(self) -> None:
        with self._lock:
            if self._state == SystemState.RUNNING:
                self.logger.warning("start() 在已运行时被调用，忽略")
                return
            if self._orchestrator is None:
                raise RuntimeError("configure() 必须先调用")
            self._state = SystemState.RUNNING
            self._start_time = time.time()
            self._frame_count = 0
            self._errors.clear()
            self.logger.info("SystemManager 启动")

    def stop(self) -> None:
        with self._lock:
            if self._state != SystemState.RUNNING:
                self.logger.warning(f"stop() 在 {self._state} 状态被调用")
                return
            self._state = SystemState.STOPPING
            self._stop_time = time.time()
        # 重置依赖（在锁外执行，避免重模型 reset 阻塞 manager 锁）
        try:
            if hasattr(self._orchestrator, "reset"):
                self._orchestrator.reset()
        except Exception as e:  # noqa: BLE001
            self._errors["stop_reset"] = str(e)
            if self.logger:
                self.logger.error(f"reset 失败: {e}")
        finally:
            with self._lock:
                self._state = SystemState.STOPPED
            if self.logger:
                self.logger.info(
                    f"SystemManager 已停止，运行时长 "
                    f"{self._stop_time - self._start_time:.1f}s，"
                    f"共处理 {self._frame_count} 帧"
                )

    # ───────── 帧处理 ─────────
    def process_frame(self, frame: Any) -> dict | None:
        """处理一帧，仅在 RUNNING 状态生效。"""
        if self._state != SystemState.RUNNING:
            return None
        if not self._frame_lock.acquire(blocking=False):
            # 帧处理慢于调用频率时跳过本帧，避免堆积
            if self.logger:
                self.logger.debug("frame processing busy, skip frame")
            return None
        try:
            result = self._orchestrator.process_frame(frame)
            with self._lock:
                self._frame_count += 1
            return result
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self._errors["last_frame"] = f"{type(e).__name__}: {e}"
            if self.logger:
                self.logger.error(f"process_frame 异常: {e}")
            return None
        finally:
            self._frame_lock.release()

    # ───────── 查询 ─────────
    @property
    def state(self) -> SystemState:
        with self._lock:
            return self._state

    @property
    def is_running(self) -> bool:
        return self.state == SystemState.RUNNING

    def health(self) -> HealthReport:
        """健康检查快照。"""
        with self._lock:
            uptime = (
                time.time() - self._start_time
                if self._state in (SystemState.RUNNING, SystemState.STOPPING)
                else 0.0
            )
            stats = {}
            decisions: dict[str, str] = {}
            if self._orchestrator is not None and hasattr(self._orchestrator, "get_stats"):
                stats = self._orchestrator.get_stats() or {}
            # 当前活跃 track 的判决
            tl = self._components.get("traffic_light")
            if tl is not None and hasattr(tl, "_confirmed"):
                with getattr(tl, "_lock", threading.RLock()):
                    decisions = dict(tl._confirmed)
            active_tracks = len(self.blackboard.read_all())
            return HealthReport(
                state=self._state,
                uptime_sec=uptime,
                frame_count=self._frame_count,
                avg_latency_ms=float(stats.get("avg_latency_ms", 0.0)),
                fps=float(stats.get("fps", 0.0)),
                active_tracks=active_tracks,
                decisions=decisions,
                errors=dict(self._errors),
            )

    # ───────── 控制 ─────────
    def force_reset_blackboard(self) -> int:
        """危险操作：清空黑板的所有 TrackSession。返回被清理的数量。

        仅在测试/演示时使用，正常流程不要调用。
        """
        with self._lock:
            bb = self.blackboard
            n = len(bb.read_all())
            bb._store.clear()  # noqa: SLF001
            tl = self._components.get("traffic_light")
            if tl is not None and hasattr(tl, "reset"):
                tl.reset()
            return n


# ───────── 模块级单例 ─────────
_default_manager: SystemManager | None = None


def get_system_manager() -> SystemManager:
    global _default_manager
    if _default_manager is None:
        _default_manager = SystemManager()
    return _default_manager


__all__ = [
    "SystemState",
    "HealthReport",
    "SystemManager",
    "get_system_manager",
]

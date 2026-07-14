"""三色灯判决引擎。

工作流：读黑板 session.s_total → 阈值判定（θ_pass / θ_alarm）→
连续 N 帧时序平滑 → GREEN/YELLOW/RED 状态机 → 回写黑板 + 触发告警回调。

阈值默认值见 src/data/interfaces/config.py：
    THETA_PASS  = 0.75   S_Total ≥ θ_pass       → GREEN
    θ_alarm < S_Total < θ_pass                  → YELLOW
    S_Total ≤ θ_alarm (0.35)                    → RED

连续帧平滑要求最近 DECISION_SMOOTH_FRAMES=30 帧原始决策全部一致才切换，
未达窗口或窗口内不一致时保留上一次确认的状态（防抖动）。
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from src.data.interfaces.blackboard_interface import Blackboard, get_blackboard
from src.data.interfaces.config import (
    DECISION_SMOOTH_FRAMES,
    THETA_ALARM,
    THETA_PASS,
)
from src.data.interfaces.types import TrackSession


GREEN: str = "GREEN"
YELLOW: str = "YELLOW"
RED: str = "RED"

VALID_DECISIONS: frozenset[str] = frozenset({GREEN, YELLOW, RED})


@dataclass
class DecisionEvent:
    """一次状态变化事件，作为 on_decision 回调的载荷。"""

    track_id: str
    decision: str                  # 新状态：GREEN / YELLOW / RED
    previous: str | None           # 上一个确认状态；首次出现为 None
    s_total: float | None          # 触发决策的融合分数
    raw_decision: str              # 本帧原始决策（未平滑）
    timestamp: float = field(default_factory=time.time)


DecisionCallback = Callable[[DecisionEvent], None]


class TrafficLightDecider:
    """三色灯判决引擎，线程安全。

    状态机：
        初始 → YELLOW
        YELLOW → GREEN   当连续 N 帧 S_Total ≥ θ_pass
        YELLOW → RED     当连续 N 帧 S_Total ≤ θ_alarm
        GREEN  → YELLOW  当连续 N 帧 θ_alarm < S_Total < θ_pass
        GREEN  → RED     当连续 N 帧 S_Total ≤ θ_alarm
        RED    → YELLOW  当连续 N 帧 θ_alarm < S_Total < θ_pass
        RED    → GREEN   当连续 N 帧 S_Total ≥ θ_pass
    """

    def __init__(
        self,
        blackboard: Blackboard | None = None,
        theta_pass: float = THETA_PASS,
        theta_alarm: float = THETA_ALARM,
        smooth_frames: int = DECISION_SMOOTH_FRAMES,
        on_decision: DecisionCallback | None = None,
    ):
        if theta_pass <= theta_alarm:
            raise ValueError(
                f"theta_pass ({theta_pass}) must be > theta_alarm ({theta_alarm})"
            )
        if smooth_frames < 1:
            raise ValueError("smooth_frames must be >= 1")

        self.blackboard = blackboard or get_blackboard()
        self.theta_pass = float(theta_pass)
        self.theta_alarm = float(theta_alarm)
        self.smooth_frames = int(smooth_frames)
        self.on_decision = on_decision

        self._lock = threading.RLock()
        # 每个 track_id 的最近 N 帧原始决策
        self._raw_history: dict[str, deque[str]] = {}
        # 每个 track_id 当前已确认的状态
        self._confirmed: dict[str, str] = {}

    # ───────── 纯函数：原始阈值判定 ─────────
    def raw_decision(self, s_total: float | None) -> str:
        """根据 S_Total 直接做阈值判定，不做时序平滑。"""
        if s_total is None:
            return YELLOW
        if s_total >= self.theta_pass:
            return GREEN
        if s_total <= self.theta_alarm:
            return RED
        return YELLOW

    # ───────── 主流程 ─────────
    def decide(self, track_id: str) -> str:
        """对单个 track 输出最终决策（带时序平滑），并回写黑板。"""
        session = self.blackboard.read(track_id)
        s_total = session.s_total if session else None
        raw = self.raw_decision(s_total)

        event = self._update_state(track_id, raw, s_total)

        # 回写黑板：当前决策 + 历史
        def _write(session: TrackSession) -> None:
            session.decision = event.decision
            session.decision_history.append(event.decision)

        self.blackboard.update_session(track_id, _write, create_if_missing=True)

        # 触发告警回调（仅在状态变化时）
        if event.previous != event.decision and self.on_decision is not None:
            self.on_decision(event)

        return event.decision

    def decide_all(self) -> dict[str, str]:
        """对所有活跃 track 做判决。返回 {track_id: decision}。"""
        track_ids = list(self.blackboard.read_all().keys())
        results: dict[str, str] = {}
        for tid in track_ids:
            results[tid] = self.decide(tid)
        return results

    # ───────── 内部：状态机更新 ─────────
    def _update_state(
        self,
        track_id: str,
        raw: str,
        s_total: float | None,
    ) -> DecisionEvent:
        with self._lock:
            history = self._raw_history.setdefault(
                track_id, deque(maxlen=self.smooth_frames)
            )
            history.append(raw)

            previous = self._confirmed.get(track_id)
            if previous is None:
                # 首次出现：默认 YELLOW
                previous = YELLOW
                self._confirmed[track_id] = YELLOW

            # 窗口未满：维持上次确认状态（等待证据足够）
            if len(history) < self.smooth_frames:
                final = previous
            # 窗口满且全一致：切换
            elif all(d == raw for d in history):
                final = raw
            # 窗口满但不一致：维持上次确认状态（抖动抑制）
            else:
                final = previous

            self._confirmed[track_id] = final

            return DecisionEvent(
                track_id=track_id,
                decision=final,
                previous=previous if previous != YELLOW or track_id in self._confirmed else None,
                s_total=s_total,
                raw_decision=raw,
            )

    # ───────── 查询 / 维护 ─────────
    def get_decision(self, track_id: str) -> str | None:
        """返回已确认的决策（不重新计算）。"""
        with self._lock:
            return self._confirmed.get(track_id)

    def reset(self, track_id: str | None = None) -> None:
        """清空指定 track 或全部 track 的历史与确认状态。"""
        with self._lock:
            if track_id is None:
                self._raw_history.clear()
                self._confirmed.clear()
            else:
                self._raw_history.pop(track_id, None)
                self._confirmed.pop(track_id, None)

    def prune(self, active_track_ids: set[str]) -> int:
        """清掉黑板中已不存在的 track 的本地缓存。

        Returns:
            被清理的 track 数。
        """
        with self._lock:
            stale = [
                tid for tid in list(self._raw_history.keys())
                if tid not in active_track_ids
            ]
            for tid in stale:
                self._raw_history.pop(tid, None)
                self._confirmed.pop(tid, None)
            return len(stale)


# ───────── 模块级单例与便捷函数 ─────────
_default_decider: TrafficLightDecider | None = None


def get_decider() -> TrafficLightDecider:
    global _default_decider
    if _default_decider is None:
        _default_decider = TrafficLightDecider()
    return _default_decider


def set_default_decider(decider: TrafficLightDecider) -> None:
    """替换模块级单例，便于测试和依赖注入。"""
    global _default_decider
    _default_decider = decider


def decide_track(track_id: str) -> str:
    return get_decider().decide(track_id)


def decide_all() -> dict[str, str]:
    return get_decider().decide_all()


__all__ = [
    "GREEN",
    "YELLOW",
    "RED",
    "VALID_DECISIONS",
    "DecisionEvent",
    "DecisionCallback",
    "TrafficLightDecider",
    "get_decider",
    "set_default_decider",
    "decide_track",
    "decide_all",
]

"""主动跟随有限状态机（纯逻辑，无 ROS 依赖，可单测）。

技术路线 §13：FSM 管理 PATROL → DETECT → VERIFY → APPROACH → FOLLOW → ALARM → RETURN，
确保各模式下模块加载/卸载安全。

设计参考了 YawController (`go2_target_tracker/yaw_controller.py`) 的纯逻辑 FSM 模式：
    - 每帧 `update()` → `FollowCommand` dataclass
    - 超时保护 + 冷却机制
    - 纯 Python + dataclasses，无 ROS 依赖

状态说明:
    PATROL   — 正常巡逻，不跟随。
    DETECT   — 侧后方入侵检出，触发 Yaw 自转对准。
    VERIFY   — 多模态身份核验进行中。
    APPROACH — Yaw 对齐后接近目标。
    FOLLOW   — MPC + ESKF 锁定跟随。
    ALARM    — 未授权确认 (RED decision)。
    RETURN   — 操作员指令 / 目标脱离后返回。
    HALT     — 紧急停止 / 安全刹车。
"""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field
from typing import Any


class FollowState(enum.Enum):
    """主动跟随 FSM 状态。"""
    PATROL   = "PATROL"
    DETECT   = "DETECT"
    VERIFY   = "VERIFY"
    APPROACH = "APPROACH"
    FOLLOW   = "FOLLOW"
    ALARM    = "ALARM"
    RETURN   = "RETURN"
    HALT     = "HALT"


# ── TrafficLightDecider 决策输出 ──
# 与 src.business.alert_management.traffic_light 对齐
DECISION_GREEN  = "GREEN"
DECISION_YELLOW = "YELLOW"
DECISION_RED    = "RED"


@dataclass
class FollowCommand:
    """FSM update() 输出的控制指令。

    类似于 YawCommand (yaw_controller.py)，由上层节点消费。

    Attributes:
        state: 当前 FSM 状态。
        mode: 当前执行模式 — "none" | "yaw" | "approach" | "follow" | "stop" | "alarm" | "return"。
        velocity_cmd: (v_forward, omega) — 来自 MPC 的速度指令。
        trigger_led: 是否触发补光灯。
        trigger_snapshot: 是否触发证据抓拍。
        send_stop: 是否发送 StopMove。
        target_position: 当前跟踪的目标 3D 位置（可选，用于日志）。
        track_id: 当前锁定的 track_id。
        message: 人类可读的状态消息（用于日志/前端）。
    """

    state: FollowState = FollowState.PATROL
    mode: str = "none"
    velocity_cmd: tuple[float, float] = (0.0, 0.0)
    trigger_led: bool = False
    trigger_snapshot: bool = False
    send_stop: bool = False
    target_position: tuple[float, float, float] | None = None
    track_id: str | None = None
    message: str = ""


@dataclass
class FollowStateMachine:
    """主动跟随 FSM 控制器（纯逻辑）。

    用法:
        fsm = FollowStateMachine()
        cmd = fsm.update(
            target_present=True,
            target_position=(2.0, 1.0, 0.0),
            target_distance=4.5,
            decision="YELLOW",
            yaw_aligned=True,
            robot_state={"px": 0.0, "py": 0.0, "theta": 0.0, "v": 0.0, "omega": 0.0},
            operator_command=None,
        )
        # cmd.mode → "approach" / "follow" / "alarm" ...
    """

    # ── 可调参数 ──
    fov_half_angle_deg: float = 60.0
    detect_timeout_s: float = 10.0
    verify_timeout_s: float = 30.0
    target_lost_timeout_s: float = 3.0
    alarm_duration_s: float = 15.0
    safe_distance_min: float = 2.0
    safe_distance_max: float = 5.0

    # ── 内部状态 ──
    _state: FollowState = FollowState.PATROL
    _state_enter_time: float = 0.0
    _last_target_seen_time: float = 0.0
    _alarm_start_time: float = 0.0
    _locked_track_id: str | None = None
    _decision_history: list[str] = field(default_factory=list)  # 最近 N 帧决策

    @property
    def state(self) -> FollowState:
        return self._state

    @property
    def locked_track_id(self) -> str | None:
        return self._locked_track_id

    def reset(self) -> None:
        """重置 FSM 到 PATROL。"""
        self._state = FollowState.PATROL
        self._state_enter_time = 0.0
        self._last_target_seen_time = 0.0
        self._alarm_start_time = 0.0
        self._locked_track_id = None
        self._decision_history.clear()

    # ─────────────────────────────
    # 主入口
    # ─────────────────────────────
    def update(
        self,
        target_present: bool = False,
        target_position: tuple[float, float, float] | None = None,
        target_distance: float | None = None,
        target_in_fov: bool = True,
        decision: str | None = None,
        yaw_aligned: bool = False,
        robot_state: dict[str, Any] | None = None,
        operator_command: str | None = None,
        emergency_stop: bool = False,
        now: float | None = None,
    ) -> FollowCommand:
        """每帧调用，返回当前应执行的控制指令。

        Args:
            target_present: 是否有目标被 LiDAR / ESKF 检测到。
            target_position: 目标 3D 位置 (x, y, z)，来自 ESKF。
            target_distance: 目标距离 (m)。
            target_in_fov: 目标是否在狗的前向 FOV 内。
            decision: TrafficLightDecider 的决策输出
                      (GREEN/YELLOW/RED/None)。
            yaw_aligned: YawController 是否已完成转身对准
                         (state == COOLDOWN)。
            robot_state: 机器人当前状态 {"px", "py", "theta", "v", "omega"}。
            operator_command: 操作员远程指令
                              ("return" / "halt" / "resume" / None)。
            emergency_stop: 是否触发紧急停止。
            now: 当前时间戳 (s)，默认 time.time()。

        Returns:
            FollowCommand: 要执行的指令。
        """
        if now is None:
            now = time.time()

        # ── 紧急停止覆盖（任意状态）──
        if emergency_stop:
            return self._enter_state(FollowState.HALT, now, "紧急停止")

        # ── 操作员指令覆盖（任意状态）──
        if operator_command == "halt":
            return self._enter_state(FollowState.HALT, now, "操作员请求停止")
        if operator_command == "return" and self._state not in (FollowState.PATROL, FollowState.RETURN):
            return self._enter_state(FollowState.RETURN, now, "操作员请求返回")
        if operator_command == "resume" and self._state == FollowState.HALT:
            return self._enter_state(FollowState.PATROL, now, "操作员恢复巡逻")

        # ── 目标可见性追踪 ──
        if target_present:
            self._last_target_seen_time = now

        # ── 按状态分发 ──
        if self._state == FollowState.PATROL:
            return self._handle_patrol(target_present, target_in_fov, yaw_aligned, now)
        elif self._state == FollowState.DETECT:
            return self._handle_detect(target_present, yaw_aligned, now)
        elif self._state == FollowState.VERIFY:
            return self._handle_verify(target_present, decision, now)
        elif self._state == FollowState.APPROACH:
            return self._handle_approach(target_present, target_position, target_distance, decision, robot_state, now)
        elif self._state == FollowState.FOLLOW:
            return self._handle_follow(target_present, target_position, target_distance, decision, robot_state, now)
        elif self._state == FollowState.ALARM:
            return self._handle_alarm(target_present, now)
        elif self._state == FollowState.RETURN:
            return self._handle_return(target_present, now)
        elif self._state == FollowState.HALT:
            return self._handle_halt(operator_command, now)
        else:
            return self._enter_state(FollowState.PATROL, now, "回退到 PATROL")

    # ─────────────────────────────
    # 状态处理器
    # ─────────────────────────────

    def _handle_patrol(
        self, target_present: bool, target_in_fov: bool, yaw_aligned: bool, now: float
    ) -> FollowCommand:
        """PATROL: 正常巡逻。检测到侧后方入侵 → DETECT。"""
        if target_present and not target_in_fov:
            return self._enter_state(FollowState.DETECT, now, "检测到侧后方目标")
        # 目标已在 FOV 内 → 直接进入 VERIFY
        if target_present and target_in_fov:
            return self._enter_state(FollowState.VERIFY, now, "目标在视野内，开始身份核验")
        return FollowCommand(state=FollowState.PATROL, mode="none", message="巡逻中")

    def _handle_detect(
        self, target_present: bool, yaw_aligned: bool, now: float
    ) -> FollowCommand:
        """DETECT: 触发 Yaw 自转，等待对准。"""
        # 超时保护
        elapsed = now - self._state_enter_time
        if elapsed > self.detect_timeout_s:
            return self._enter_state(FollowState.PATROL, now, f"DETECT 超时 ({elapsed:.1f}s)，回到巡逻")

        # Yaw 对齐完成 → 进入 VERIFY
        if yaw_aligned:
            return self._enter_state(FollowState.VERIFY, now, "Yaw 对齐完成，开始身份核验")

        # 目标丢失
        if not target_present:
            lost = now - self._last_target_seen_time
            if lost > self.target_lost_timeout_s:
                return self._enter_state(FollowState.PATROL, now, "目标丢失，回到巡逻")

        return FollowCommand(
            state=FollowState.DETECT,
            mode="yaw",
            message="转身对准目标中…",
        )

    def _handle_verify(
        self, target_present: bool, decision: str | None, now: float
    ) -> FollowCommand:
        """VERIFY: 多模态身份核验。"""
        # 超时
        elapsed = now - self._state_enter_time
        if elapsed > self.verify_timeout_s:
            return self._enter_state(FollowState.PATROL, now, f"VERIFY 超时 ({elapsed:.1f}s)，回到巡逻")

        # 目标丢失
        if not target_present:
            lost = now - self._last_target_seen_time
            if lost > self.target_lost_timeout_s:
                return self._enter_state(FollowState.PATROL, now, "目标丢失，回到巡逻")

        # 根据决策跳转
        if decision == DECISION_GREEN:
            return self._enter_state(FollowState.PATROL, now, "已授权人员，放行")
        elif decision == DECISION_RED:
            return self._enter_state(FollowState.ALARM, now, "未授权入侵者 — 触发告警！")
        elif decision == DECISION_YELLOW:
            # 持续观察 → 接近
            return self._enter_state(FollowState.APPROACH, now, "身份存疑，接近复核")

        # 尚无决策（初始帧），等待
        return FollowCommand(
            state=FollowState.VERIFY,
            mode="none",
            message="身份核验中…",
        )

    def _handle_approach(
        self,
        target_present: bool,
        target_position: tuple | None,
        target_distance: float | None,
        decision: str | None,
        robot_state: dict | None,
        now: float,
    ) -> FollowCommand:
        """APPROACH: Yaw 对齐后接近目标。"""
        if decision == DECISION_RED:
            return self._enter_state(FollowState.ALARM, now, "核验确认为未授权 — 告警！")
        if decision == DECISION_GREEN:
            return self._enter_state(FollowState.PATROL, now, "核验通过，放行")
        if not target_present:
            lost = now - self._last_target_seen_time
            if lost > self.target_lost_timeout_s:
                return self._enter_state(FollowState.PATROL, now, "目标丢失，回到巡逻")

        # 距离在跟随范围内 → 进入 FOLLOW
        if target_distance is not None and target_distance <= self.safe_distance_max:
            return self._enter_state(FollowState.FOLLOW, now, f"距离 {target_distance:.1f}m 在跟随范围，锁定跟随")

        # 否则继续接近
        return FollowCommand(
            state=FollowState.APPROACH,
            mode="approach",
            target_position=target_position,
            message=f"接近目标中 ({target_distance:.1f}m)…" if target_distance else "接近目标中…",
        )

    def _handle_follow(
        self,
        target_present: bool,
        target_position: tuple | None,
        target_distance: float | None,
        decision: str | None,
        robot_state: dict | None,
        now: float,
    ) -> FollowCommand:
        """FOLLOW: MPC + ESKF 锁定跟随。"""
        if decision == DECISION_RED:
            return self._enter_state(FollowState.ALARM, now, "跟随中发现未授权 — 告警！")
        if decision == DECISION_GREEN:
            return self._enter_state(FollowState.PATROL, now, "身份确认已授权，放行")

        # 目标丢失
        if not target_present:
            lost = now - self._last_target_seen_time
            if lost > self.target_lost_timeout_s:
                return self._enter_state(FollowState.RETURN, now, f"目标丢失 {lost:.1f}s，返回")

        # 太近
        if target_distance is not None and target_distance < self.safe_distance_min:
            return FollowCommand(
                state=FollowState.FOLLOW,
                mode="stop",
                target_position=target_position,
                message=f"距离过近 ({target_distance:.1f}m)，等待",
            )

        return FollowCommand(
            state=FollowState.FOLLOW,
            mode="follow",
            target_position=target_position,
            message=f"主动跟随中 ({target_distance:.1f}m)" if target_distance else "主动跟随中",
        )

    def _handle_alarm(
        self, target_present: bool, now: float
    ) -> FollowCommand:
        """ALARM: 未授权确认。触发 LED + 抓拍 + 上报。"""
        elapsed = now - self._alarm_start_time
        if elapsed > self.alarm_duration_s:
            # 告警超时
            if not target_present:
                return self._enter_state(FollowState.PATROL, now, "告警期结束，目标消失")
            # 目标仍在，保持告警
            pass

        return FollowCommand(
            state=FollowState.ALARM,
            mode="alarm",
            trigger_led=True,
            trigger_snapshot=True,
            send_stop=True,
            message=f"⚠ 告警中 ({elapsed:.0f}s) — 未授权入侵者！",
        )

    def _handle_return(
        self, target_present: bool, now: float
    ) -> FollowCommand:
        """RETURN: 返回巡逻路线或原点。"""
        # 如果在返回途中重新发现目标而且仍是 YELLOW → 回到 APPROACH
        if target_present:
            return self._enter_state(FollowState.APPROACH, now, "返回途中重新发现目标")
        return FollowCommand(
            state=FollowState.RETURN,
            mode="return",
            message="返回中…",
        )

    def _handle_halt(
        self, operator_command: str | None, now: float
    ) -> FollowCommand:
        """HALT: 紧急停止。等待操作员 resume。"""
        if operator_command == "resume":
            return self._enter_state(FollowState.PATROL, now, "操作员恢复")
        return FollowCommand(
            state=FollowState.HALT,
            mode="stop",
            send_stop=True,
            message="⏸ 紧急停止",
        )

    # ─────────────────────────────
    # 内部辅助
    # ─────────────────────────────

    def _enter_state(self, new_state: FollowState, now: float, message: str) -> FollowCommand:
        """进入新状态，记录进入时间。"""
        old_state = self._state
        self._state = new_state
        self._state_enter_time = now

        if new_state == FollowState.ALARM:
            self._alarm_start_time = now

        if new_state == FollowState.PATROL:
            self._locked_track_id = None

        is_alarm = (new_state == FollowState.ALARM)
        return FollowCommand(
            state=new_state,
            mode=self._default_mode_for(new_state),
            send_stop=(new_state in (FollowState.HALT, FollowState.ALARM)),
            trigger_led=is_alarm,
            trigger_snapshot=is_alarm,
            message=f"[{old_state.value} → {new_state.value}] {message}",
        )

    @staticmethod
    def _default_mode_for(state: FollowState) -> str:
        """每个状态的默认执行模式。"""
        mapping = {
            FollowState.PATROL:  "none",
            FollowState.DETECT:  "yaw",
            FollowState.VERIFY:  "none",
            FollowState.APPROACH: "approach",
            FollowState.FOLLOW:  "follow",
            FollowState.ALARM:   "alarm",
            FollowState.RETURN:  "return",
            FollowState.HALT:    "stop",
        }
        return mapping.get(state, "none")


__all__ = [
    "FollowState",
    "FollowCommand",
    "FollowStateMachine",
    "DECISION_GREEN",
    "DECISION_YELLOW",
    "DECISION_RED",
]

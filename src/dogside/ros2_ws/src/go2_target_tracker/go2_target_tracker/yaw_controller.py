"""Yaw 自转控制有限状态机（纯逻辑，无 ROS 依赖，便于单测）。

状态机管理 Go2 机器人对侧后方目标的自动转身对准行为：:

    IDLE ──► CHECK ──► ROTATING ──► ALIGNED ──► COOLDOWN ──► IDLE
      ▲                    │                         │
      └────────────────────┴─────────────────────────┘
             (任何状态下超时 → IDLE)

状态说明:
    IDLE       — 默认，等待目标出现。
    CHECK      — 瞬时态：判定是否需要转身（目标在 FOV 外 + 距离够近）。
    ROTATING   — 持续发送旋转指令，每帧检查方位。
    ALIGNED    — 目标进入对齐容差，停止旋转，发 STOPMOVE，进入冷却。
    COOLDOWN   — 对齐后冷却，避免目标在 FOV 边缘时频繁转身（抖动）。
"""

from __future__ import annotations

import enum
import math
import time
from dataclasses import dataclass
from typing import Any


class YawState(enum.Enum):
    """Yaw 控制状态。"""
    IDLE = "IDLE"
    CHECK = "CHECK"
    ROTATING = "ROTATING"
    ALIGNED = "ALIGNED"
    COOLDOWN = "COOLDOWN"


@dataclass
class YawCommand:
    """Yaw 控制指令（由 FSM update() 产出，由 ROS 节点消费）。

    Attributes:
        angular_z: 目标角速度 (rad/s)。正=逆时针/左转，负=顺时针/右转。
                   为 0.0 且 stop=False 时表示无需动作。
        stop: True 时发送 StopMove（对齐完成或超时）。
        state: 当前 FSM 状态。
    """

    angular_z: float = 0.0
    stop: bool = False
    state: YawState = YawState.IDLE


@dataclass
class YawController:
    """Yaw 自转 FSM 控制器（纯逻辑）。

    每帧调用 update()，传入当前目标列表和机器人朝向，返回 YawCommand。

    可配置参数:
        fov_half_angle_deg:   前向半 FOV（度），默认 60°（±60°=120°锥）。
        align_tolerance_deg:  对齐判定容差（度），默认 10°。
        rotate_angular_speed: 旋转角速度 (rad/s)，默认 0.5。
        max_rotate_duration_s:最大旋转时间（秒），超时保护，默认 5.0。
        cooldown_duration_s:  对齐后冷却时间（秒），默认 3.0。
        min_trigger_distance_m: 最小触发距离（米），过滤自身噪点，默认 0.5。
    """

    # ── 可调参数 ──
    fov_half_angle_deg: float = 60.0
    align_tolerance_deg: float = 10.0
    rotate_angular_speed: float = 0.5
    max_rotate_duration_s: float = 5.0
    cooldown_duration_s: float = 3.0
    min_trigger_distance_m: float = 0.5

    # ── 内部状态 ──
    _state: YawState = YawState.IDLE
    _rotate_start_time: float = 0.0
    _cooldown_start_time: float = 0.0
    _target_azimuth: float = 0.0  # 触发旋转时锁定的目标方位

    # ── 公开只读属性 ──
    @property
    def state(self) -> YawState:
        return self._state

    @property
    def target_azimuth(self) -> float:
        return self._target_azimuth

    def reset(self) -> None:
        """重置 FSM 到 IDLE。"""
        self._state = YawState.IDLE
        self._rotate_start_time = 0.0
        self._cooldown_start_time = 0.0
        self._target_azimuth = 0.0

    # ─────────────────────────────
    # 主入口
    # ─────────────────────────────
    def update(
        self,
        targets: list[dict[str, Any]],
        robot_yaw: float,
        now: float | None = None,
    ) -> YawCommand:
        """每帧调用，返回当前应执行的 Yaw 指令。

        Args:
            targets: 当前帧目标列表，每项为 dict，至少含:
                     - "x", "y" (float): 目标在 odom 帧的位置
                     - "distance" (float): 到机器人距离
                     - "azimuth" (float): 相对方位角
                     - "in_forward_fov" (bool): 是否在 FOV 内
            robot_yaw: 机器人当前朝向（弧度）。
            now: 当前时间戳（秒），用于超时和冷却计时。默认 time.time()。

        Returns:
            YawCommand: 要执行的指令。
        """
        if now is None:
            now = time.time()

        # ── 状态机 ──
        if self._state == YawState.IDLE:
            return self._handle_idle(targets, robot_yaw, now)
        elif self._state == YawState.CHECK:
            return self._handle_check(targets, robot_yaw, now)
        elif self._state == YawState.ROTATING:
            return self._handle_rotating(targets, robot_yaw, now)
        elif self._state == YawState.ALIGNED:
            return self._handle_aligned(now)
        elif self._state == YawState.COOLDOWN:
            return self._handle_cooldown(targets, now)
        else:
            self._state = YawState.IDLE
            return YawCommand(state=self._state)

    # ─────────────────────────────
    # 状态处理
    # ─────────────────────────────
    def _handle_idle(
        self, targets: list[dict], robot_yaw: float, now: float
    ) -> YawCommand:
        """IDLE: 等待需要转身的目标出现。"""
        trigger = self._pick_trigger_target(targets)
        if trigger is None:
            return YawCommand(state=self._state)

        self._target_azimuth = trigger["azimuth"]
        self._state = YawState.CHECK
        return self._handle_check(targets, robot_yaw, now)

    def _handle_check(
        self, targets: list[dict], robot_yaw: float, now: float
    ) -> YawCommand:
        """CHECK: 瞬时判定，立即转入 ROTATING。"""
        # 再次确认目标是否仍需转身（可能在 CHECK 帧已被其他传感器覆盖）
        trigger = self._pick_trigger_target(targets)
        if trigger is None:
            # 目标消失或已进入 FOV，无需转身
            self._state = YawState.IDLE
            return YawCommand(state=self._state)

        self._target_azimuth = trigger["azimuth"]
        self._rotate_start_time = now
        self._state = YawState.ROTATING
        return self._handle_rotating(targets, robot_yaw, now)

    def _handle_rotating(
        self, targets: list[dict], robot_yaw: float, now: float
    ) -> YawCommand:
        """ROTATING: 持续旋转直到目标对齐或超时。"""
        # 1) 检查是否已对齐
        current = self._find_best_target(targets)
        if current is not None and abs(current["azimuth"]) <= math.radians(
            self.align_tolerance_deg
        ):
            self._state = YawState.ALIGNED
            return self._handle_aligned(now)

        # 2) 超时保护
        if now - self._rotate_start_time > self.max_rotate_duration_s:
            self._state = YawState.IDLE
            return YawCommand(angular_z=0.0, stop=True, state=self._state)

        # 3) 继续旋转：方向由锁定的 azimuth 决定
        #    正 azimuth = 目标在右侧 → 应向右转（angular_z 为负）
        #    负 azimuth = 目标在左侧 → 应向左转（angular_z 为正）
        direction = -1.0 if self._target_azimuth > 0 else 1.0
        # 如果目标已更新，微调方向
        if current is not None and abs(current["azimuth"]) > math.radians(
            self.align_tolerance_deg
        ):
            direction = -1.0 if current["azimuth"] > 0 else 1.0

        return YawCommand(
            angular_z=direction * self.rotate_angular_speed,
            state=self._state,
        )

    def _handle_aligned(self, now: float) -> YawCommand:
        """ALIGNED: 停止旋转，进入冷却。"""
        self._cooldown_start_time = now
        self._state = YawState.COOLDOWN
        return YawCommand(angular_z=0.0, stop=True, state=YawState.ALIGNED)

    def _handle_cooldown(
        self, targets: list[dict], now: float
    ) -> YawCommand:
        """COOLDOWN: 冷却期，不触发新的转身。"""
        if now - self._cooldown_start_time >= self.cooldown_duration_s:
            self._state = YawState.IDLE
            # 冷却结束，重新评估是否需要转身
            return self._handle_idle(targets, 0.0, now)
        return YawCommand(state=self._state)

    # ─────────────────────────────
    # 目标选择
    # ─────────────────────────────
    def _pick_trigger_target(
        self, targets: list[dict]
    ) -> dict | None:
        """选出需要触发转身的目标（FOV 外 + 距离足够近）。

        优先选择距离最近的非 FOV 目标。

        Returns:
            选中的目标 dict 或 None。
        """
        candidates = [
            t
            for t in targets
            if not t.get("in_forward_fov", True)
            and t.get("distance", 0.0) >= self.min_trigger_distance_m
        ]
        if not candidates:
            return None
        # 选最近的
        return min(candidates, key=lambda t: t.get("distance", float("inf")))

    def _find_best_target(
        self, targets: list[dict]
    ) -> dict | None:
        """在所有目标中找最相关的一个（优先距离最近的）。"""
        if not targets:
            return None
        return min(targets, key=lambda t: t.get("distance", float("inf")))


__all__ = [
    "YawState",
    "YawCommand",
    "YawController",
]

"""FollowFSM 单元测试 — 纯逻辑，无 ROS 依赖。

测试内容:
    - 所有状态转移
    - 超时保护
    - 决策驱动转移 (GREEN/YELLOW/RED)
    - 操作员指令覆盖
    - 紧急停止
    - 目标丢失处理

参考: go2_target_tracker/tests/test_yaw_controller.py 的测试风格。
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "ros2_ws", "src", "go2_follow"))

from go2_follow.follow_state_machine import (
    FollowState,
    FollowStateMachine,
    FollowCommand,
    DECISION_GREEN,
    DECISION_YELLOW,
    DECISION_RED,
)


class TestInitialState:
    """初始状态测试。"""

    def test_starts_in_patrol(self):
        fsm = FollowStateMachine()
        assert fsm.state == FollowState.PATROL

    def test_reset_returns_to_patrol(self):
        fsm = FollowStateMachine()
        # 手动推进状态
        cmd = fsm.update(target_present=True, target_in_fov=False)
        assert cmd.state == FollowState.DETECT
        fsm.reset()
        assert fsm.state == FollowState.PATROL


class TestPatrolTransitions:
    """PATROL 状态转移测试。"""

    def test_patrol_no_target(self):
        fsm = FollowStateMachine()
        cmd = fsm.update(target_present=False)
        assert cmd.state == FollowState.PATROL
        assert cmd.mode == "none"

    def test_patrol_detect_side_target(self):
        """侧后方目标 → DETECT + yaw 模式。"""
        fsm = FollowStateMachine()
        cmd = fsm.update(target_present=True, target_in_fov=False)
        assert cmd.state == FollowState.DETECT
        assert cmd.mode == "yaw"

    def test_patrol_target_in_fov(self):
        """目标已在 FOV 内 → 直接 VERIFY。"""
        fsm = FollowStateMachine()
        cmd = fsm.update(target_present=True, target_in_fov=True)
        assert cmd.state == FollowState.VERIFY

    def test_patrol_no_target_in_fov_with_target_present(self):
        """target_in_fov=True 时与 target_present=True 一起 → VERIFY."""
        fsm = FollowStateMachine()
        cmd = fsm.update(target_present=True, target_in_fov=True)
        assert cmd.state == FollowState.VERIFY


class TestDetectTransitions:
    """DETECT 状态转移测试。"""

    def test_detect_yaw_aligned_to_verify(self):
        fsm = FollowStateMachine()
        # 进入 DETECT
        fsm.update(target_present=True, target_in_fov=False)
        assert fsm.state == FollowState.DETECT
        # Yaw 对齐 → VERIFY
        cmd = fsm.update(target_present=True, target_in_fov=False, yaw_aligned=True)
        assert cmd.state == FollowState.VERIFY

    def test_detect_timeout_to_patrol(self):
        fsm = FollowStateMachine(detect_timeout_s=0.01)
        cmd = fsm.update(target_present=True, target_in_fov=False, now=0.0)
        assert cmd.state == FollowState.DETECT
        # 超时
        cmd = fsm.update(target_present=True, target_in_fov=False, now=100.0)
        assert cmd.state == FollowState.PATROL

    def test_detect_target_lost(self):
        fsm = FollowStateMachine(target_lost_timeout_s=0.01)
        cmd = fsm.update(target_present=True, target_in_fov=False, now=0.0)
        assert cmd.state == FollowState.DETECT
        # 目标消失
        cmd = fsm.update(target_present=False, now=100.0)
        assert cmd.state == FollowState.PATROL


class TestVerifyTransitions:
    """VERIFY 状态转移测试。"""

    def _enter_verify(self) -> FollowStateMachine:
        fsm = FollowStateMachine()
        fsm.update(target_present=True, target_in_fov=True)
        assert fsm.state == FollowState.VERIFY
        return fsm

    def test_verify_green_to_patrol(self):
        fsm = self._enter_verify()
        cmd = fsm.update(target_present=True, decision=DECISION_GREEN)
        assert cmd.state == FollowState.PATROL

    def test_verify_red_to_alarm(self):
        fsm = self._enter_verify()
        cmd = fsm.update(target_present=True, decision=DECISION_RED)
        assert cmd.state == FollowState.ALARM
        assert cmd.mode == "alarm"
        assert cmd.trigger_led
        assert cmd.trigger_snapshot

    def test_verify_yellow_to_approach(self):
        fsm = self._enter_verify()
        cmd = fsm.update(target_present=True, decision=DECISION_YELLOW)
        assert cmd.state == FollowState.APPROACH
        assert cmd.mode == "approach"

    def test_verify_timeout_to_patrol(self):
        fsm = FollowStateMachine(verify_timeout_s=0.01)
        fsm.update(target_present=True, target_in_fov=True, now=0.0)
        cmd = fsm.update(target_present=True, now=100.0)
        assert cmd.state == FollowState.PATROL

    def test_verify_no_decision_yet(self):
        fsm = self._enter_verify()
        cmd = fsm.update(target_present=True, decision=None)
        # 无决策时保持 VERIFY
        assert cmd.state == FollowState.VERIFY
        assert cmd.mode == "none"


class TestApproachTransitions:
    """APPROACH 状态转移测试。"""

    def _enter_approach(self) -> FollowStateMachine:
        fsm = FollowStateMachine()
        fsm.update(target_present=True, target_in_fov=True)
        fsm.update(target_present=True, decision=DECISION_YELLOW)
        assert fsm.state == FollowState.APPROACH
        return fsm

    def test_approach_close_enough_to_follow(self):
        fsm = self._enter_approach()
        cmd = fsm.update(
            target_present=True,
            target_distance=4.5,  # in [2, 5]
            decision=DECISION_YELLOW,
        )
        assert cmd.state == FollowState.FOLLOW
        assert cmd.mode == "follow"

    def test_approach_too_far_stays_approach(self):
        fsm = self._enter_approach()
        cmd = fsm.update(
            target_present=True,
            target_distance=8.0,  # > safe_distance_max=5
            decision=DECISION_YELLOW,
        )
        assert cmd.state == FollowState.APPROACH
        assert cmd.mode == "approach"

    def test_approach_red_to_alarm(self):
        fsm = self._enter_approach()
        cmd = fsm.update(target_present=True, decision=DECISION_RED)
        assert cmd.state == FollowState.ALARM

    def test_approach_green_to_patrol(self):
        fsm = self._enter_approach()
        cmd = fsm.update(target_present=True, decision=DECISION_GREEN)
        assert cmd.state == FollowState.PATROL


class TestFollowTransitions:
    """FOLLOW 状态转移测试。"""

    def _enter_follow(self) -> FollowStateMachine:
        fsm = FollowStateMachine()
        fsm.update(target_present=True, target_in_fov=True)
        fsm.update(target_present=True, decision=DECISION_YELLOW)
        fsm.update(
            target_present=True,
            target_distance=4.5,
            decision=DECISION_YELLOW,
        )
        assert fsm.state == FollowState.FOLLOW
        return fsm

    def test_follow_too_close_stops(self):
        fsm = self._enter_follow()
        cmd = fsm.update(
            target_present=True,
            target_distance=1.0,  # < safe_distance_min=2
            decision=DECISION_YELLOW,
        )
        assert cmd.state == FollowState.FOLLOW  # 仍在 FOLLOW 但停止
        assert cmd.mode == "stop"

    def test_follow_red_to_alarm(self):
        fsm = self._enter_follow()
        cmd = fsm.update(target_present=True, decision=DECISION_RED)
        assert cmd.state == FollowState.ALARM

    def test_follow_target_lost_to_return(self):
        fsm = FollowStateMachine(target_lost_timeout_s=0.01)
        fsm.update(target_present=True, target_in_fov=True, now=0.0)
        fsm.update(target_present=True, decision=DECISION_YELLOW, now=0.1)
        fsm.update(target_present=True, target_distance=4.5, decision=DECISION_YELLOW, now=0.2)
        assert fsm.state == FollowState.FOLLOW

        cmd = fsm.update(target_present=False, now=100.0)
        assert cmd.state == FollowState.RETURN

    def test_follow_green_to_patrol(self):
        fsm = self._enter_follow()
        cmd = fsm.update(target_present=True, decision=DECISION_GREEN)
        assert cmd.state == FollowState.PATROL

    def test_follow_normal_output(self):
        fsm = self._enter_follow()
        cmd = fsm.update(
            target_present=True,
            target_position=(2.0, 1.0, 0.0),
            target_distance=3.5,
            decision=DECISION_YELLOW,
            robot_state={"px": 0.0, "py": 0.0, "theta": 0.0, "v": 0.3, "omega": 0.0},
        )
        assert cmd.mode == "follow"
        assert cmd.target_position == (2.0, 1.0, 0.0)


class TestOperatorOverride:
    """操作员指令覆盖测试。"""

    def test_halt_from_any_state(self):
        """任意状态下 halt 指令 → HALT。"""
        for state_cls in [FollowState.PATROL, FollowState.FOLLOW, FollowState.VERIFY]:
            fsm = FollowStateMachine()
            # 强制进入某状态
            if state_cls == FollowState.FOLLOW:
                fsm.update(target_present=True, target_in_fov=True)
                fsm.update(target_present=True, decision=DECISION_YELLOW)
                fsm.update(target_present=True, target_distance=4.5, decision=DECISION_YELLOW)
            elif state_cls == FollowState.VERIFY:
                fsm.update(target_present=True, target_in_fov=True)

            cmd = fsm.update(operator_command="halt")
            assert cmd.state == FollowState.HALT, f"halt 应从 {state_cls} → HALT"

    def test_resume_from_halt(self):
        fsm = FollowStateMachine()
        fsm.update(operator_command="halt")
        assert fsm.state == FollowState.HALT
        cmd = fsm.update(operator_command="resume")
        assert cmd.state == FollowState.PATROL

    def test_return_from_follow(self):
        fsm = FollowStateMachine()
        fsm.update(target_present=True, target_in_fov=True)
        fsm.update(target_present=True, decision=DECISION_YELLOW)
        fsm.update(target_present=True, target_distance=4.5, decision=DECISION_YELLOW)
        assert fsm.state == FollowState.FOLLOW

        cmd = fsm.update(operator_command="return")
        assert cmd.state == FollowState.RETURN


class TestEmergencyStop:
    """紧急停止测试。"""

    def test_emergency_stop_from_any_state(self):
        fsm = FollowStateMachine()
        fsm.update(target_present=True, target_in_fov=True, decision=DECISION_YELLOW)
        cmd = fsm.update(emergency_stop=True)
        assert cmd.state == FollowState.HALT
        assert cmd.send_stop


class TestEdgeCases:
    """边界情况测试。"""

    def test_none_decision(self):
        """decision=None 不应崩溃。"""
        fsm = FollowStateMachine()
        fsm.update(target_present=True, target_in_fov=True)
        cmd = fsm.update(target_present=True, decision=None)
        assert cmd.state == FollowState.VERIFY

    def test_none_target_position(self):
        """target_position=None 不影响模式判断。"""
        fsm = FollowStateMachine()
        fsm.update(target_present=True, target_in_fov=True)
        fsm.update(target_present=True, decision=DECISION_YELLOW)
        fsm.update(target_present=True, target_distance=4.5, decision=DECISION_YELLOW)
        assert fsm.state == FollowState.FOLLOW
        cmd = fsm.update(
            target_present=True,
            target_position=None,
            target_distance=3.5,
            decision=DECISION_YELLOW,
        )
        assert cmd.mode == "follow"

    def test_rapid_state_changes(self):
        """快速连续帧不应崩溃。"""
        fsm = FollowStateMachine()
        states_seen = set()
        for i in range(100):
            cmd = fsm.update(
                target_present=(i % 10 != 0),
                target_in_fov=(i % 5 != 0),
                target_distance=3.0 + (i % 3),
                decision=[DECISION_GREEN, DECISION_YELLOW, DECISION_RED, None][i % 4],
                now=float(i) * 0.05,
            )
            states_seen.add(cmd.state)
            assert isinstance(cmd, FollowCommand)
        # 应经历多个状态
        assert len(states_seen) >= 2

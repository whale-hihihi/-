"""YawController FSM 单元测试。

覆盖状态转换、超时保护、冷却机制、多目标选择等核心路径。
"""

import math
import time

import pytest

from go2_target_tracker.yaw_controller import YawCommand, YawController, YawState


# ── 夹具：标准控制器 ──

@pytest.fixture
def ctrl():
    """带有快速参数的控制器（加速测试）。"""
    return YawController(
        fov_half_angle_deg=60.0,
        align_tolerance_deg=10.0,
        rotate_angular_speed=0.5,
        max_rotate_duration_s=2.0,   # 加速超时测试
        cooldown_duration_s=0.5,      # 加速冷却测试
        min_trigger_distance_m=0.5,
    )


def _target(x=2.0, y=0.0, distance=2.0, azimuth=1.2, in_fov=False):
    """快捷构造目标 dict。"""
    return {"x": x, "y": y, "distance": distance, "azimuth": azimuth, "in_forward_fov": in_fov}


# ── 初始状态 ──

class TestInitialState:
    def test_starts_idle(self, ctrl):
        assert ctrl.state == YawState.IDLE

    def test_no_targets_returns_idle(self, ctrl):
        cmd = ctrl.update([], 0.0)
        assert cmd.state == YawState.IDLE
        assert cmd.angular_z == 0.0
        assert cmd.stop is False


# ── IDLE → ROTATING 触发 ──

class TestTrigger:
    def test_target_outside_fov_triggers_rotation(self, ctrl):
        """目标在右后方 (azimuth=1.5 rad ≈ 86°) → 触发转身。"""
        t = _target(azimuth=1.5, in_fov=False)
        # 第一帧：IDLE → CHECK → ROTATING
        cmd = ctrl.update([t], 0.0)
        assert cmd.state == YawState.ROTATING
        # 应有旋转指令
        assert cmd.angular_z != 0.0
        assert cmd.stop is False

    def test_target_in_fov_does_not_trigger(self, ctrl):
        """目标在正前方 FOV 内 → 不触发。"""
        t = _target(azimuth=0.3, in_fov=True)
        cmd = ctrl.update([t], 0.0)
        assert cmd.state == YawState.IDLE
        assert cmd.angular_z == 0.0

    def test_target_too_close_does_not_trigger(self, ctrl):
        """距离 < min_trigger_distance → 不触发（过滤自身噪点）。"""
        t = _target(distance=0.2, azimuth=1.5, in_fov=False)
        cmd = ctrl.update([t], 0.0)
        assert cmd.state == YawState.IDLE

    def test_rotation_direction_correct(self, ctrl):
        """右侧目标 → 右转（angular_z < 0）；左侧目标 → 左转（angular_z > 0）。"""
        # 右侧
        t_right = _target(azimuth=1.5, in_fov=False)
        cmd = ctrl.update([t_right], 0.0)
        assert cmd.angular_z < 0, f"右侧目标应右转 (angular_z<0), 实际={cmd.angular_z}"

        ctrl.reset()
        # 左侧
        t_left = _target(azimuth=-1.5, in_fov=False)
        cmd = ctrl.update([t_left], 0.0)
        assert cmd.angular_z > 0, f"左侧目标应左转 (angular_z>0), 实际={cmd.angular_z}"


# ── ROTATING → ALIGNED ──

class TestAlignment:
    def test_aligned_stops_rotation(self, ctrl):
        """旋转中目标进入对齐容差 → 停止 + 冷却。"""
        # 触发旋转
        t_far = _target(azimuth=1.5, in_fov=False)
        ctrl.update([t_far], 0.0)
        assert ctrl.state == YawState.ROTATING

        # 目标进入对齐容差（|azimuth| < 10°）
        t_aligned = _target(azimuth=math.radians(5), in_fov=True)
        cmd = ctrl.update([t_aligned], 0.0)
        assert cmd.stop is True, "对齐应发 StopMove"
        assert cmd.angular_z == 0.0


class TestMultiTarget:
    def test_picks_closest_outside_fov(self, ctrl):
        """多个非 FOV 目标 → 选最近的。"""
        targets = [
            _target(x=10, y=0, distance=10.0, azimuth=1.5, in_fov=False),
            _target(x=2, y=0, distance=2.0, azimuth=1.2, in_fov=False),   # 最近
            _target(x=5, y=0, distance=5.0, azimuth=-1.5, in_fov=False),
        ]
        cmd = ctrl.update(targets, 0.0)
        assert cmd.state == YawState.ROTATING
        # 应锁定最近目标（azimuth=1.2）：目标在右侧 → 右转
        assert cmd.angular_z < 0

    def test_ignores_in_fov_targets(self, ctrl):
        """所有目标都在 FOV 内 → 不触发。"""
        targets = [
            _target(azimuth=0.1, in_fov=True),
            _target(azimuth=-0.2, in_fov=True),
        ]
        cmd = ctrl.update(targets, 0.0)
        assert cmd.state == YawState.IDLE


# ── 超时保护 ──

class TestTimeout:
    def test_timeout_returns_to_idle(self, ctrl):
        """旋转超过 max_rotate_duration → 回到 IDLE + stop。"""
        t = _target(azimuth=math.pi, in_fov=False)  # 正后方，永远对不齐
        ctrl.update([t], 0.0)  # 触发 ROTATING at t=0
        assert ctrl.state == YawState.ROTATING

        # 快进到超时后
        cmd = ctrl.update([t], 0.0, now=ctrl._rotate_start_time + 3.0)  # > 2.0s max
        assert cmd.stop is True
        assert cmd.state == YawState.IDLE


# ── 冷却机制 ──

class TestCooldown:
    def test_cooldown_prevents_immediate_retrigger(self, ctrl):
        """对齐后进入 COOLDOWN，期间不重新触发。"""
        # 1) 触发 → 对齐
        t = _target(azimuth=1.5, in_fov=False)
        ctrl.update([t], 0.0, now=0.0)
        t_aligned = _target(azimuth=math.radians(5), in_fov=True)
        aligned_cmd = ctrl.update([t_aligned], 0.0, now=0.1)
        assert aligned_cmd.stop is True

        # 2) 立即出现新目标 → COOLDOWN 状态，不触发
        new_t = _target(azimuth=1.5, in_fov=False)
        cmd = ctrl.update([new_t], 0.0, now=0.2)
        assert cmd.state == YawState.COOLDOWN
        assert cmd.angular_z == 0.0

    def test_cooldown_expires_allows_retrigger(self, ctrl):
        """冷却结束后允许重新触发。"""
        # 对齐
        t = _target(azimuth=1.5, in_fov=False)
        ctrl.update([t], 0.0, now=0.0)
        t_ok = _target(azimuth=math.radians(5), in_fov=True)
        ctrl.update([t_ok], 0.0, now=0.1)

        # 冷却结束
        new_t = _target(azimuth=1.5, in_fov=False)
        cmd = ctrl.update([new_t], 0.0, now=0.1 + 0.6)  # > 0.5s cooldown
        assert cmd.state == YawState.ROTATING


# ── 重置 ──

class TestReset:
    def test_reset_returns_to_idle(self, ctrl):
        """reset() 在任何状态下回到 IDLE。"""
        t = _target(azimuth=1.5, in_fov=False)
        ctrl.update([t], 0.0)
        assert ctrl.state != YawState.IDLE
        ctrl.reset()
        assert ctrl.state == YawState.IDLE
        assert ctrl.target_azimuth == 0.0


# ── 边界条件 ──

class TestEdgeCases:
    def test_single_target_at_boundary(self, ctrl):
        """目标恰好在 FOV 边界上（azimuth = ±60°）→ 不应触发。"""
        t = _target(azimuth=math.radians(60), in_fov=True)
        cmd = ctrl.update([t], 0.0)
        assert cmd.state == YawState.IDLE

    def test_target_just_outside_boundary(self, ctrl):
        """目标刚好超出 FOV（61°）→ 触发。"""
        t = _target(azimuth=math.radians(61), in_fov=False)
        cmd = ctrl.update([t], 0.0)
        assert cmd.state == YawState.ROTATING

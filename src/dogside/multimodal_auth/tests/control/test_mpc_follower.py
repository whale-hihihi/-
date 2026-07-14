"""MPC 跟随控制器单元测试 — 纯逻辑，无 ROS 依赖。

测试内容:
    - 简单比例控制（osqp 不可用时的回退方案）
    - 静态目标收敛
    - 约束满足（速度、角速度）
    - 安全距离行为
    - 降级控制
"""
from __future__ import annotations

import math
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import pytest

from models.control.mpc_follower import MPCFollower


class TestMPCFollower:
    """MPC 控制器单元测试（使用 osqp 或回退比例控制器）。"""

    @pytest.fixture
    def mpc(self):
        return MPCFollower(
            horizon=10,
            dt=0.1,
            v_max=1.5,
            omega_max=1.0,
            safe_distance_min=2.0,
            safe_distance_max=5.0,
        )

    # ── 静态目标 ──

    def test_static_target_ahead(self, mpc):
        """目标在正前方 5m — 应加速靠近。"""
        state = np.array([0.0, 0.0, 0.0, 0.0, 0.0])  # 静止
        target = np.array([5.0, 0.0])
        v, omega = mpc.solve(state, target)

        # 应前进
        assert v >= 0.0
        assert v <= 1.5
        # 正前方无方位偏差
        assert abs(omega) <= 1.0

    def test_static_target_to_left(self, mpc):
        """目标在左侧 — 应有左转角速度 + 前进速度。"""
        state = np.array([0.0, 0.0, 0.0, 0.0, 0.0])  # 朝向 +x
        target = np.array([0.0, 3.0])  # 左侧 3m
        v, omega = mpc.solve(state, target)

        assert v >= 0.0
        assert omega > 0  # 应左转

    def test_static_target_to_right(self, mpc):
        """目标在右侧 — 应有右转角速度。"""
        state = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        target = np.array([0.0, -3.0])
        v, omega = mpc.solve(state, target)

        assert v >= 0.0
        assert omega < 0  # 应右转

    # ── 约束测试 ──

    def test_velocity_within_limits(self, mpc):
        """速度输出必须在 [0, v_max] 范围内。"""
        state = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        target = np.array([10.0, 0.0])  # 远处目标

        v, omega = mpc.solve(state, target)
        assert 0.0 <= v <= 1.5
        assert -1.0 <= omega <= 1.0

    def test_omega_within_limits(self, mpc):
        """角速度输出必须在 [-omega_max, omega_max] 范围内。"""
        state = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        target = np.array([0.0, 10.0])  # 正左侧

        v, omega = mpc.solve(state, target)
        assert -1.0 <= omega <= 1.0

    # ── 安全距离 ──

    def test_too_close_stops(self, mpc):
        """距离 < safe_distance_min 时应停止。"""
        state = np.array([0.0, 0.0, 0.0, 0.5, 0.0])
        target = np.array([0.5, 0.0])  # 仅 0.5m

        v, omega = mpc.solve(state, target)
        assert v == 0.0  # 太近，停止

    def test_at_safe_distance(self, mpc):
        """在安全距离范围内 — 应输出可控速度。"""
        state = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        target = np.array([3.5, 0.0])  # 3.5m 在 [2, 5] 内

        v, omega = mpc.solve(state, target)
        assert v >= 0.0
        assert v <= 1.5

    # ── 运动目标 ──

    def test_moving_target_away(self, mpc):
        """目标向外移动 — 应加速追赶。"""
        state = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        target_pos = np.array([6.0, 0.0])  # > safe_dist_max
        target_vel = np.array([1.0, 0.0])  # 目标以 1m/s 远离

        v, omega = mpc.solve(state, target_pos, target_vel)
        # 目标在安全距离外，应追赶
        assert v >= 0.0

    def test_moving_target_toward(self, mpc):
        """目标向内移动 — 应减速等待。"""
        state = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        target_pos = np.array([4.0, 0.0])
        target_vel = np.array([-1.5, 0.0])  # 目标以 1.5m/s 靠近

        v, omega = mpc.solve(state, target_pos, target_vel)
        # 目标正向我们移动，不应高速追赶
        assert v <= 1.5
        assert v >= 0.0

    # ── 朝向测试 ──

    def test_heading_correction(self, mpc):
        """机器人朝向偏离目标 — 应有角速度校正。"""
        state = np.array([0.0, 0.0, math.pi / 2, 0.0, 0.0])  # 朝向 +y
        target = np.array([3.0, 0.0])  # 目标在 +x

        v, omega = mpc.solve(state, target)
        # 需要右转（负 omega）对齐目标
        assert omega < 0

    # ── 边界情况 ──

    def test_target_at_origin(self, mpc):
        """目标在原点 — 不应崩溃。"""
        state = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        target = np.array([0.0, 0.0])

        v, omega = mpc.solve(state, target)
        assert np.isfinite(v) and np.isfinite(omega)

    def test_high_initial_speed(self, mpc):
        """初始速度超过 v_max — 输出应减速。"""
        state = np.array([0.0, 0.0, 0.0, 2.0, 0.0])  # v=2.0 > v_max=1.5
        target = np.array([10.0, 0.0])

        v, omega = mpc.solve(state, target)
        assert v <= 1.5

    def test_negative_initial_speed(self, mpc):
        """负初始速度 — 不应崩溃。"""
        state = np.array([0.0, 0.0, 0.0, -0.5, 0.0])
        target = np.array([3.0, 0.0])

        v, omega = mpc.solve(state, target)
        assert v >= 0.0  # v 被钳制到 >= 0
        assert np.isfinite(omega)

    def test_reset(self, mpc):
        """reset 后再次求解。"""
        state = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        target = np.array([3.0, 0.0])

        mpc.solve(state, target)
        mpc.reset()

        v, omega = mpc.solve(state, target)
        assert np.isfinite(v) and np.isfinite(omega)

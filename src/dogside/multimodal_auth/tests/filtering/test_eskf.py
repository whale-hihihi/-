"""ESKF 单元测试 — 纯逻辑，无 ROS 依赖。

测试内容:
    - 状态预测（恒定速度模型）
    - LiDAR 3D 位置观测更新
    - 视觉 2D bbox 重投影观测更新
    - 单目深度观测更新
    - 协方差交叉
    - 时间戳对齐缓冲
    - is_tracking 判定
    - 重置 / 边界情况
"""
from __future__ import annotations

import math

import numpy as np
import pytest

# 把 src 加入 path
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from models.filtering.eskf import (
    ErrorStateKalmanFilter,
    MeasurementBuffer,
    ESKFState,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
)


# ─────────────────────────────
# 纯函数测试
# ─────────────────────────────

class TestQuaternionUtils:
    """四元数工具函数测试。"""

    def test_identity_quaternion_to_rotation(self):
        R = quaternion_to_rotation_matrix(np.array([1.0, 0.0, 0.0, 0.0]))
        assert np.allclose(R, np.eye(3), atol=1e-6)

    def test_rotation_to_quaternion_roundtrip(self):
        # 90° 绕 Z 轴旋转
        theta = math.pi / 2
        R = np.array([
            [math.cos(theta), -math.sin(theta), 0],
            [math.sin(theta),  math.cos(theta), 0],
            [0, 0, 1],
        ])
        q = rotation_matrix_to_quaternion(R)
        R2 = quaternion_to_rotation_matrix(q)
        assert np.allclose(R, R2, atol=1e-6)

    def test_quaternion_norm(self):
        q = np.array([0.7071, 0.7071, 0.0, 0.0])  # 180° 绕 X
        assert abs(np.linalg.norm(q) - 1.0) < 1e-3


# ─────────────────────────────
# MeasurementBuffer 测试
# ─────────────────────────────

class TestMeasurementBuffer:
    """多传感器时间戳对齐缓冲测试。"""

    def test_empty(self):
        buf = MeasurementBuffer(max_size=10)
        result = buf.drain(0.0, 1.0)
        assert len(result) == 0

    def test_add_and_drain(self):
        buf = MeasurementBuffer(max_size=10)
        buf.add("lidar", {"position": np.array([1.0, 0.0, 0.0])}, timestamp=0.5)
        buf.add("vision", {"bbox_center": (320, 240)}, timestamp=0.3)
        buf.add("lidar", {"position": np.array([1.1, 0.0, 0.0])}, timestamp=0.7)

        result = buf.drain(0.0, 1.0)
        assert len(result) == 3
        # 按时间排序
        assert result[0].timestamp == 0.3
        assert result[0].sensor_type == "vision"
        assert result[1].timestamp == 0.5
        assert result[1].sensor_type == "lidar"
        assert result[2].timestamp == 0.7

    def test_drain_excludes_out_of_range(self):
        buf = MeasurementBuffer(max_size=10)
        buf.add("lidar", {"position": np.array([1.0, 0.0, 0.0])}, timestamp=0.1)
        buf.add("lidar", {"position": np.array([1.1, 0.0, 0.0])}, timestamp=0.5)
        buf.add("lidar", {"position": np.array([1.2, 0.0, 0.0])}, timestamp=1.5)

        result = buf.drain(0.3, 0.8)
        assert len(result) == 1
        assert result[0].timestamp == 0.5

    def test_max_size(self):
        buf = MeasurementBuffer(max_size=3)
        for i in range(5):
            buf.add("lidar", {"position": np.array([float(i), 0.0, 0.0])}, timestamp=float(i))
        assert len(buf) == 3


# ─────────────────────────────
# ESKF 核心测试
# ─────────────────────────────

class TestESKFInitialization:
    """ESKF 初始化和重置测试。"""

    def test_default_init(self):
        eskf = ErrorStateKalmanFilter()
        p = eskf.get_position()
        assert np.allclose(p, [0.0, 0.0, 0.0])
        v = eskf.get_velocity()
        assert np.allclose(v, [0.0, 0.0, 0.0])
        assert not eskf.is_tracking

    def test_init_with_position(self):
        eskf = ErrorStateKalmanFilter(
            init_position=np.array([5.0, 3.0, 0.5]),
            init_velocity=np.array([1.0, 0.0, 0.0]),
        )
        assert np.allclose(eskf.get_position(), [5.0, 3.0, 0.5])
        assert np.allclose(eskf.get_velocity(), [1.0, 0.0, 0.0])

    def test_reset(self):
        eskf = ErrorStateKalmanFilter(init_position=np.array([5.0, 3.0, 0.5]))
        # 先做几次更新
        eskf.update_lidar(np.array([5.1, 3.0, 0.5]), timestamp=1.0)
        eskf.update_lidar(np.array([5.2, 3.0, 0.5]), timestamp=2.0)
        assert eskf._n_updates > 0

        eskf.reset(position=np.array([0.0, 0.0, 0.0]))
        assert np.allclose(eskf.get_position(), [0.0, 0.0, 0.0])
        assert eskf._n_updates == 0
        assert not eskf.is_tracking


class TestESKFPredict:
    """ESKF 预测步骤测试。"""

    def test_predict_moves_position(self):
        eskf = ErrorStateKalmanFilter(
            init_position=np.array([0.0, 0.0, 0.0]),
            init_velocity=np.array([1.0, 0.0, 0.0]),
        )
        eskf.predict(dt=1.0)
        p = eskf.get_position()
        assert np.allclose(p, [1.0, 0.0, 0.0])

    def test_predict_noop_zero_dt(self):
        eskf = ErrorStateKalmanFilter(init_position=np.array([2.0, 3.0, 0.0]))
        p_before = eskf.get_position().copy()
        eskf.predict(dt=0.0)
        assert np.allclose(eskf.get_position(), p_before)

    def test_predict_increases_covariance(self):
        eskf = ErrorStateKalmanFilter()
        trace_before = float(np.trace(eskf.P))
        eskf.predict(dt=1.0)
        trace_after = float(np.trace(eskf.P))
        # 预测增加不确定性
        assert trace_after >= trace_before


class TestESKFLidarUpdate:
    """LiDAR 3D 观测更新测试。"""

    def test_single_lidar_update(self):
        eskf = ErrorStateKalmanFilter(init_position=np.array([2.0, 0.0, 0.0]))
        eskf.update_lidar(np.array([3.0, 0.5, 0.0]), timestamp=1.0)
        p = eskf.get_position()
        # 位置应被观测拉向 LiDAR 测量值
        assert 2.0 < p[0] <= 3.0
        assert abs(p[1]) > 0.0

    def test_multiple_lidar_updates_reduce_covariance(self):
        eskf = ErrorStateKalmanFilter()
        trace_init = float(np.trace(eskf.P[0:3, 0:3]))
        for i in range(10):
            eskf.update_lidar(np.array([float(i) * 0.1, 0.0, 0.0]), timestamp=float(i) * 0.1)
        trace_final = float(np.trace(eskf.P[0:3, 0:3]))
        # 多次测量应降低位置不确定性
        assert trace_final < trace_init

    def test_lidar_update_triggers_tracking(self):
        eskf = ErrorStateKalmanFilter()
        for i in range(5):
            eskf.update_lidar(np.array([float(i) * 0.1, 0.0, 0.0]), timestamp=float(i) * 0.1)
        assert eskf.is_tracking


class TestESKFVisionUpdate:
    """视觉观测更新测试。"""

    def test_vision_update_with_intrinsics(self):
        K = np.array([
            [700.0, 0.0, 320.0],
            [0.0, 700.0, 240.0],
            [0.0, 0.0, 1.0],
        ])
        # 目标在相机前方 3m
        eskf = ErrorStateKalmanFilter(
            init_position=np.array([0.0, 0.0, 3.0]),
            camera_intrinsics=K,
        )
        # 预期投影: u = 700*0/3 + 320 = 320, v = 700*0/3 + 240 = 240
        p_before = eskf.get_position().copy()
        eskf.update_vision((320.0, 240.0), timestamp=1.0)
        # 观测与预测一致，位置不应大幅变化
        assert np.allclose(eskf.get_position(), p_before, atol=0.1)

    def test_vision_update_skips_without_intrinsics(self):
        eskf = ErrorStateKalmanFilter(init_position=np.array([0.0, 0.0, 3.0]))
        p_before = eskf.get_position().copy()
        eskf.update_vision((320.0, 240.0), timestamp=1.0)
        # 无内参，应跳过
        assert np.allclose(eskf.get_position(), p_before)


class TestESKFDepthUpdate:
    """深度观测更新测试。"""

    def test_depth_update(self):
        eskf = ErrorStateKalmanFilter(init_position=np.array([2.0, 0.0, 0.0]))
        p_before = eskf.get_position().copy()
        # 观测深度 = 2.5 (略大于当前估计)
        eskf.update_depth(2.5, timestamp=1.0)
        p = eskf.get_position()
        # 位置应向 2.5m 方向调整
        assert np.linalg.norm(p) > np.linalg.norm(p_before) * 0.95


class TestESKFState:
    """ESKFState 输出测试。"""

    def test_get_state_fields(self):
        eskf = ErrorStateKalmanFilter(
            init_position=np.array([2.0, 1.0, 0.0]),
            init_velocity=np.array([0.5, 0.0, 0.0]),
        )
        # 至少一次观测才能 is_tracking
        eskf.update_lidar(np.array([2.0, 1.0, 0.0]), timestamp=1.0)
        eskf.update_lidar(np.array([2.0, 1.0, 0.0]), timestamp=2.0)
        eskf.update_lidar(np.array([2.0, 1.0, 0.0]), timestamp=3.0)

        state = eskf.get_state()
        assert isinstance(state, ESKFState)
        assert state.is_tracking
        assert state.position.shape == (3,)
        assert state.velocity.shape == (3,)
        assert state.distance >= 0.0
        assert -math.pi <= state.azimuth <= math.pi

    def test_mark_miss_breaks_tracking(self):
        eskf = ErrorStateKalmanFilter()
        for i in range(5):
            eskf.update_lidar(np.array([float(i) * 0.1, 0.0, 0.0]), timestamp=float(i) * 0.1)
        assert eskf.is_tracking

        # 连续丢失
        for _ in range(10):
            eskf.mark_miss()
        assert not eskf.is_tracking


class TestESKFEdgeCases:
    """边界情况测试。"""

    def test_zero_position(self):
        eskf = ErrorStateKalmanFilter(init_position=np.array([0.0, 0.0, 0.0]))
        # 在原点应有有效协方差
        assert float(np.trace(eskf.P)) > 0

    def test_negative_depth(self):
        eskf = ErrorStateKalmanFilter(init_position=np.array([1.0, 0.0, -1.0]))
        p_before = eskf.get_position().copy()
        # 负深度不应导致崩溃
        eskf.update_depth(-0.5, timestamp=1.0)
        assert np.all(np.isfinite(eskf.get_position()))

    def test_large_dt_prediction(self):
        eskf = ErrorStateKalmanFilter(
            init_position=np.array([0.0, 0.0, 0.0]),
            init_velocity=np.array([1.0, 0.0, 0.0]),
        )
        eskf.predict(dt=10.0)
        p = eskf.get_position()
        assert abs(p[0] - 10.0) < 1e-6
        assert np.all(np.isfinite(eskf.P))

    def test_covariance_symmetric(self):
        eskf = ErrorStateKalmanFilter()
        for i in range(20):
            t = float(i) * 0.05
            eskf.update_lidar(
                np.array([float(i) * 0.05, math.sin(t) * 0.1, 0.0]),
                timestamp=t,
            )
        # 协方差应保持对称
        assert np.allclose(eskf.P, eskf.P.T, atol=1e-10)


# ─────────────────────────────
# 协方差交叉测试
# ─────────────────────────────

class TestCovarianceIntersection:
    """协方差交叉融合测试。"""

    def test_ci_enabled(self):
        """启用 CI 时多次 LiDAR + vision 更新不导致协方差爆炸。"""
        K = np.array([
            [700.0, 0.0, 320.0],
            [0.0, 700.0, 240.0],
            [0.0, 0.0, 1.0],
        ])
        eskf = ErrorStateKalmanFilter(
            init_position=np.array([1.0, 0.0, 3.0]),
            camera_intrinsics=K,
            use_covariance_intersection=True,
        )
        traces = []
        for i in range(10):
            t = float(i) * 0.1
            eskf.update_lidar(
                np.array([1.0 + i * 0.05, 0.0, 3.0]),
                timestamp=t,
            )
            eskf.update_vision((320.0, 240.0), timestamp=t + 0.001)
            traces.append(float(np.trace(eskf.P)))

        # 协方差 trace 应收敛（不会爆炸）
        assert traces[-1] < traces[0]
        assert all(np.isfinite(t) for t in traces)

    def test_ci_disabled(self):
        """关闭 CI 时使用标准 Joseph 更新。"""
        eskf = ErrorStateKalmanFilter(
            init_position=np.array([1.0, 0.0, 3.0]),
            use_covariance_intersection=False,
        )
        for i in range(10):
            eskf.update_lidar(
                np.array([1.0, float(i) * 0.01, 3.0]),
                timestamp=float(i) * 0.1,
            )
        # 协方差应保持对称正定
        assert np.allclose(eskf.P, eskf.P.T)
        eigenvalues = np.linalg.eigvalsh(eskf.P)
        assert np.all(eigenvalues > 0)

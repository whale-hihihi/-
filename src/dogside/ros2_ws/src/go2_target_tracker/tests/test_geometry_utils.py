"""geometry_utils 纯函数单元测试。"""
import math

import pytest

from go2_target_tracker.geometry_utils import (
    compute_azimuth,
    compute_distance,
    is_in_forward_fov,
    normalize_angle,
)


# ── compute_azimuth ──

class TestComputeAzimuth:
    def test_directly_ahead(self):
        """目标在正前方 3m。"""
        az = compute_azimuth(0, 0, 0, 3, 0)
        assert abs(az) < 0.01, f"正前方 azimuth 应 ≈ 0, 实际={az}"

    def test_directly_right(self):
        """目标在正右侧 3m（狗朝 X+，目标在 Y+）。"""
        az = compute_azimuth(0, 0, 0, 0, 3)
        assert abs(az - math.pi / 2) < 0.01, f"正右 azimuth 应 ≈ π/2, 实际={az}"

    def test_directly_left(self):
        """目标在正左侧 3m。"""
        az = compute_azimuth(0, 0, 0, 0, -3)
        assert abs(az + math.pi / 2) < 0.01, f"正左 azimuth 应 ≈ -π/2, 实际={az}"

    def test_directly_behind(self):
        """目标在正后方 3m。"""
        az = compute_azimuth(0, 0, 0, -3, 0)
        assert abs(abs(az) - math.pi) < 0.01, f"正后方 |azimuth| 应 ≈ π, 实际={az}"

    def test_dog_facing_east(self):
        """狗朝东（yaw=π/2），目标在狗的"正前方"（即全局正北）。"""
        az = compute_azimuth(0, 0, math.pi / 2, 0, 3)
        assert abs(az) < 0.01, f"相对方位应 ≈ 0, 实际={az}"

    def test_dog_facing_west(self):
        """狗朝西（yaw=π），目标在狗正前方（即全局西侧）。"""
        az = compute_azimuth(0, 0, math.pi, -3, 0)
        assert abs(az) < 0.01, f"相对方位应 ≈ 0, 实际={az}"

    def test_dog_not_at_origin(self):
        """狗不在原点 (2, 2)，yaw=π/4，目标在 (5, 5)。"""
        az = compute_azimuth(2, 2, math.pi / 4, 5, 5)
        # bearing = atan2(3, 3) = π/4; azimuth = π/4 - π/4 = 0
        assert abs(az) < 0.01

    def test_normalized_range(self):
        """所有方位角应在 [-π, π] 范围内。"""
        for yaw in [0, math.pi / 4, math.pi, -math.pi / 2]:
            for tx, ty in [(5, 0), (0, 5), (-5, 0), (0, -5), (3, 4)]:
                az = compute_azimuth(0, 0, yaw, tx, ty)
                assert -math.pi <= az <= math.pi, f"azimuth={az} 超出 [-π,π]"


# ── is_in_forward_fov ──

class TestIsInForwardFov:
    def test_center_is_in_fov(self):
        assert is_in_forward_fov(0.0) is True

    def test_within_fov(self):
        assert is_in_forward_fov(math.radians(45)) is True
        assert is_in_forward_fov(math.radians(-45)) is True

    def test_at_boundary(self):
        """边界值：59° 在内，61° 在外（默认 60°）。"""
        assert is_in_forward_fov(math.radians(59)) is True
        assert is_in_forward_fov(math.radians(61)) is False

    def test_outside_fov(self):
        assert is_in_forward_fov(math.radians(90)) is False
        assert is_in_forward_fov(math.radians(-120)) is False
        assert is_in_forward_fov(math.pi) is False  # 正后方

    def test_custom_fov(self):
        """自定义 FOV 角度。"""
        assert is_in_forward_fov(math.radians(40), fov_half_angle_deg=30) is False
        assert is_in_forward_fov(math.radians(20), fov_half_angle_deg=30) is True


# ── compute_distance ──

class TestComputeDistance:
    def test_origin(self):
        assert compute_distance(0, 0, 3, 4) == 5.0

    def test_same_point(self):
        assert compute_distance(1, 1, 1, 1) == 0.0

    def test_offset_robot(self):
        """狗不在原点。"""
        d = compute_distance(2, 3, 5, 7)  # dx=3, dy=4 → 5
        assert d == 5.0

    def test_negative_coords(self):
        d = compute_distance(-1, -1, -4, -5)  # dx=-3, dy=-4 → 5
        assert d == 5.0

    def test_non_negative(self):
        """距离应始终非负。"""
        for rx, ry, tx, ty in [(0, 0, 1, 0), (1, 1, 0, 0), (-5, 3, 2, -1)]:
            assert compute_distance(rx, ry, tx, ty) >= 0


# ── normalize_angle ──

class TestNormalizeAngle:
    def test_within_range(self):
        assert abs(normalize_angle(1.5) - 1.5) < 1e-9

    def test_above_pi(self):
        assert abs(normalize_angle(2 * math.pi) - 0.0) < 1e-9
        assert abs(normalize_angle(3 * math.pi) - math.pi) < 1e-9

    def test_below_neg_pi(self):
        """-3π 应归一化到 ±π。"""
        result = normalize_angle(-3 * math.pi)
        # atan2(sin(x), cos(x)) 对 ±π 返回 -π（浮点 sin 为微小负值），abs(result) ≈ π 即合格
        assert abs(abs(result) - math.pi) < 1e-9, f"|result| 应 ≈ π, 实际 result={result}"

    def test_exactly_pi(self):
        """±π 归一化后 |result| ≈ π。"""
        r1 = normalize_angle(math.pi)
        r2 = normalize_angle(-math.pi)
        assert abs(abs(r1) - math.pi) < 1e-9
        assert abs(abs(r2) - math.pi) < 1e-9

"""坐标/方位计算纯函数（无 ROS 依赖，便于单测和复用）。

提供目标相对机器人的距离、方位角、前向 FOV 判定等空间计算。
参考 dds_web_bridge.py 的 yaw_from_quaternion() 工具函数模式。

所有函数均为纯函数：输入 → 输出，无副作用。
"""

from __future__ import annotations

import math


def compute_azimuth(
    robot_x: float,
    robot_y: float,
    robot_yaw: float,
    target_x: float,
    target_y: float,
) -> float:
    """计算目标相对机器人朝向的方位角（弧度）。

    算法：
        1. bearing = atan2(target_y - robot_y, target_x - robot_x)  # 全局方位
        2. azimuth = bearing - robot_yaw                              # 相对方位
        3. 归一化到 [-π, π]

    Args:
        robot_x, robot_y: 机器人在 odom 帧的位置（米）。
        robot_yaw: 机器人朝向（弧度，0=正 X 轴，逆时针为正）。
        target_x, target_y: 目标在 odom 帧的位置（米）。

    Returns:
        方位角（弧度）：0=正前方，正=右侧，负=左侧，±π=正后方。

    Examples:
        >>> import math
        >>> # 目标在正前方 3m，狗朝向 X+
        >>> compute_azimuth(0, 0, 0, 3, 0)
        0.0
        >>> # 目标在正右侧 3m
        >>> round(compute_azimuth(0, 0, 0, 0, 3), 2)
        1.57
        >>> # 目标在正后方
        >>> round(abs(compute_azimuth(0, 0, 0, -3, 0)), 2)
        3.14
    """
    bearing = math.atan2(target_y - robot_y, target_x - robot_x)
    azimuth = bearing - robot_yaw
    # 归一化到 [-π, π]
    return math.atan2(math.sin(azimuth), math.cos(azimuth))


def is_in_forward_fov(
    azimuth: float,
    fov_half_angle_deg: float = 60.0,
) -> bool:
    """判断方位角是否在机器人前向视野内。

    Args:
        azimuth: 相对方位角（弧度），来自 compute_azimuth()。
        fov_half_angle_deg: 半 FOV 角度（度），默认 60° 即 ±60°（120° 前向锥）。

    Returns:
        True 如果 |azimuth| ≤ fov_half_angle。

    Examples:
        >>> is_in_forward_fov(0.0)
        True
        >>> is_in_forward_fov(math.radians(45))
        True
        >>> is_in_forward_fov(math.radians(61))
        False
        >>> is_in_forward_fov(math.radians(-59))
        True
    """
    threshold = math.radians(fov_half_angle_deg)
    return abs(azimuth) <= threshold


def compute_distance(
    robot_x: float,
    robot_y: float,
    target_x: float,
    target_y: float,
) -> float:
    """计算目标到机器人的水平距离（米）。

    使用欧几里得距离：sqrt((target_x - robot_x)² + (target_y - robot_y)²)

    Args:
        robot_x, robot_y: 机器人在 odom 帧的位置（米）。
        target_x, target_y: 目标在 odom 帧的位置（米）。

    Returns:
        水平距离（米），非负数。

    Examples:
        >>> compute_distance(0, 0, 3, 4)
        5.0
        >>> compute_distance(1, 1, 1, 1)
        0.0
    """
    return math.hypot(target_x - robot_x, target_y - robot_y)


def normalize_angle(angle: float) -> float:
    """将任意角度归一化到 [-π, π]。

    Args:
        angle: 任意弧度值。

    Returns:
        归一化后的角度 ∈ [-π, π]。
    """
    return math.atan2(math.sin(angle), math.cos(angle))


__all__ = [
    "compute_azimuth",
    "is_in_forward_fov",
    "compute_distance",
    "normalize_angle",
]

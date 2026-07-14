# SPDX-License-Identifier: MIT
"""target_tracker_node 独立启动文件（调试用）。

完整流水线请用 go2_lidar_intrusion/launch/intrusion_pipeline.launch.py。
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share_dir = get_package_share_directory("go2_target_tracker")
    params_file = os.path.join(share_dir, "config", "target_tracker_params.yaml")

    return LaunchDescription([
        DeclareLaunchArgument(
            "fov_half_angle_deg",
            default_value="60.0",
            description="前向半 FOV（度），±60° = 120°前向锥",
        ),
        Node(
            package="go2_target_tracker",
            executable="target_tracker_node",
            name="target_tracker_node",
            parameters=[params_file],
            output="screen",
        ),
    ])

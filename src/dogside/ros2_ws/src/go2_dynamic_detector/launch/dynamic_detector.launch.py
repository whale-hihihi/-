# Copyright (c) 2024, RoboVerse community
# SPDX-License-Identifier: BSD-3-Clause

"""Launch the dynamic detector node and (optionally) RViz2.

Expects the Go2 driver to already be publishing ``/point_cloud2`` in the
``odom`` frame (e.g. from ``go2_robot_sdk``).
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_share = get_package_share_directory('go2_dynamic_detector')
    params_file = os.path.join(pkg_share, 'config', 'detector_params.yaml')
    rviz_file = os.path.join(pkg_share, 'config', 'dynamic.rviz')

    use_rviz_arg = DeclareLaunchArgument(
        'use_rviz',
        default_value='true',
        description='Launch RViz2 alongside the detector node.',
    )

    detector_node = Node(
        package='go2_dynamic_detector',
        executable='dynamic_detector_node',
        name='dynamic_detector_node',
        parameters=[params_file],
        output='screen',
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_file],
        output='screen',
        condition=IfCondition(LaunchConfiguration('use_rviz')),
    )

    return LaunchDescription([
        use_rviz_arg,
        detector_node,
        rviz_node,
    ])

"""ESKF node launch file (Phase 3)."""
import os
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_dir = get_package_share_directory("go2_eskf")

    return LaunchDescription([
        DeclareLaunchArgument("update_rate_hz", default_value="30"),
        DeclareLaunchArgument("camera_topic", default_value="/camera/image_raw"),
        DeclareLaunchArgument("depth_topic", default_value="/depth/image_raw"),
        DeclareLaunchArgument("target_3d_topic", default_value="/target_3d"),

        Node(
            package="go2_eskf",
            executable="eskf_node",
            name="go2_eskf",
            output="screen",
            parameters=[os.path.join(pkg_dir, "config", "eskf_params.yaml")],
        ),
    ])

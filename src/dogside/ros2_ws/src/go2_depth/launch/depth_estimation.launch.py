"""Depth estimation node launch file (Phase 3)."""
import os
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_dir = get_package_share_directory("go2_depth")

    return LaunchDescription([
        DeclareLaunchArgument("model_path", default_value="models/depth_anything_v2_vits.onnx"),
        DeclareLaunchArgument("backend", default_value="onnx"),

        Node(
            package="go2_depth",
            executable="depth_node",
            name="go2_depth",
            output="screen",
            parameters=[os.path.join(pkg_dir, "config", "depth_params.yaml")],
        ),
    ])

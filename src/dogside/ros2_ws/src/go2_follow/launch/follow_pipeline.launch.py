"""Follow pipeline launch file (Phase 3).

Composes: go2_depth + go2_eskf + go2_follow (+ go2_target_tracker).
All nodes conditional via launch arguments for flexible deployment.
"""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # Launch arguments
    enable_depth = LaunchConfiguration("enable_depth", default="true")
    enable_eskf = LaunchConfiguration("enable_eskf", default="true")
    enable_follow = LaunchConfiguration("enable_follow", default="true")
    use_rviz = LaunchConfiguration("use_rviz", default="false")

    # Package directories
    try:
        depth_pkg = get_package_share_directory("go2_depth")
    except Exception:
        depth_pkg = ""
    try:
        eskf_pkg = get_package_share_directory("go2_eskf")
    except Exception:
        eskf_pkg = ""
    try:
        follow_pkg = get_package_share_directory("go2_follow")
    except Exception:
        follow_pkg = ""

    return LaunchDescription([
        DeclareLaunchArgument("enable_depth", default_value="true",
                              description="Enable Depth Anything V2 node"),
        DeclareLaunchArgument("enable_eskf", default_value="true",
                              description="Enable ESKF fusion node"),
        DeclareLaunchArgument("enable_follow", default_value="true",
                              description="Enable Follow FSM + MPC node"),
        DeclareLaunchArgument("use_rviz", default_value="false"),

        # Depth Estimation node
        Node(
            package="go2_depth",
            executable="depth_node",
            name="go2_depth",
            output="screen",
            parameters=[os.path.join(depth_pkg, "config", "depth_params.yaml")] if depth_pkg else [],
            condition=IfCondition(enable_depth),
        ),

        # ESKF fusion node
        Node(
            package="go2_eskf",
            executable="eskf_node",
            name="go2_eskf",
            output="screen",
            parameters=[os.path.join(eskf_pkg, "config", "eskf_params.yaml")] if eskf_pkg else [],
            condition=IfCondition(enable_eskf),
        ),

        # Follow orchestration node
        Node(
            package="go2_follow",
            executable="follow_node",
            name="go2_follow",
            output="screen",
            parameters=[os.path.join(follow_pkg, "config", "follow_params.yaml")] if follow_pkg else [],
            condition=IfCondition(enable_follow),
        ),

        # Optional RViz for visualization
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            condition=IfCondition(use_rviz),
        ),
    ])

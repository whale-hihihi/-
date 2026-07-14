"""
SLAM mapping launch: pointcloud_to_laserscan + slam_toolbox
Usage: ros2 launch go2_nav_bringup mapping.launch.py
"""
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration
from launch.actions import DeclareLaunchArgument
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg_dir = get_package_share_directory('go2_nav_bringup')

    return LaunchDescription([
        # Static TF: utlidar_lidar -> base_link (LiDAR mounted on Go2 head)
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='lidar_to_base_link',
            arguments=['0.28', '0', '0.08', '0', '0', '0', 'base_link', 'utlidar_lidar'],
        ),

        # Odometry to TF bridge (odom -> base_link)
        Node(
            package='go2_nav_bringup',
            executable='odom_to_tf.py',
            name='odom_tf_bridge',
            output='screen',
        ),

        # Point cloud to laser scan conversion
        Node(
            package='pointcloud_to_laserscan',
            executable='pointcloud_to_laserscan_node',
            name='pointcloud_to_laserscan',
            parameters=[os.path.join(pkg_dir, 'config', 'pointcloud_to_laserscan.yaml')],
            remappings=[
                ('cloud_in', '/utlidar/cloud'),
            ],
            output='screen',
        ),

        # SLAM Toolbox async mapping
        Node(
            package='slam_toolbox',
            executable='async_slam_toolbox_node',
            name='slam_toolbox',
            parameters=[
                os.path.join(pkg_dir, 'config', 'slam_toolbox_params.yaml'),
                {'use_sim_time': False},
            ],
            output='screen',
        ),

        # RViz
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', os.path.join(pkg_dir, 'config', 'mapping.rviz')],
            output='screen',
        ),
    ])

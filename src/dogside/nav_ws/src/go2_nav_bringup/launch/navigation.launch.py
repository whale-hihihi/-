"""
Nav2 navigation launch: uses saved map + Nav2 stack
Usage: ros2 launch go2_nav_bringup navigation.launch.py map:=$HOME/map.yaml
"""
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.conditions import IfCondition
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg_dir = get_package_share_directory('go2_nav_bringup')
    nav2_bringup_dir = get_package_share_directory('nav2_bringup')

    map_file = LaunchConfiguration('map')
    use_rviz = LaunchConfiguration('use_rviz')

    return LaunchDescription([
        DeclareLaunchArgument('map', default_value=os.path.join(pkg_dir, 'maps', 'map.yaml'),
                              description='Full path to map yaml file'),
        DeclareLaunchArgument('use_rviz', default_value='true'),

        # Static TF: utlidar_lidar -> base_link (LiDAR mounted on Go2 head)
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='lidar_to_base_link',
            arguments=['0.28', '0', '0.08', '0', '0', '0', 'base_link', 'utlidar_lidar'],
        ),

        # Point cloud to laser scan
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

        # Nav2 bringup
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(nav2_bringup_dir, 'launch', 'navigation_launch.py')
            ),
            launch_arguments={
                'use_sim_time': 'false',
                'params_file': os.path.join(pkg_dir, 'config', 'nav2_params.yaml'),
            }.items(),
        ),

        # Map server
        Node(
            package='nav2_map_server',
            executable='map_server',
            name='map_server',
            parameters=[
                {'yaml_filename': map_file, 'use_sim_time': False},
            ],
            output='screen',
        ),

        # Lifecycle manager for map server
        Node(
            package='nav2_lifecycle_manager',
            executable='lifecycle_manager',
            name='lifecycle_manager_map',
            parameters=[
                {'use_sim_time': False},
                {'autostart': True},
                {'node_names': ['map_server']},
            ],
            output='screen',
        ),

        # AMCL localization
        Node(
            package='nav2_amcl',
            executable='amcl',
            name='amcl',
            parameters=[
                os.path.join(pkg_dir, 'config', 'nav2_params.yaml'),
                {'use_sim_time': False},
            ],
            output='screen',
        ),

        # RViz
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', os.path.join(pkg_dir, 'config', 'navigation.rviz')],
            condition=IfCondition(use_rviz),
            output='screen',
        ),
    ])

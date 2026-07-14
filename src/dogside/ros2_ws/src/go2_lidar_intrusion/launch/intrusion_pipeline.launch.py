# SPDX-License-Identifier: MIT
"""LiDAR 入侵检测端到端流水线。

串联前端动态点检测器与后端入侵判定 + 目标追踪 + Yaw 自转：

    go2_ros2_sdk /point_cloud2
        │ (odom 帧原始点云)
        ▼
    go2_dynamic_detector  ── 背景差分 + DBSCAN
        │ /dynamic_points (已相减的稀疏动点，仍为 odom 帧 PointCloud2)
        │ /dynamic_clusters (MarkerArray，聚类 centroid + 包围盒)
        ├──────────────────────────────────────┐
        ▼                                      ▼
    go2_lidar_intrusion              go2_target_tracker ★新增★
        │ 跟踪 + 围栏判定 + 告警            │ 3D 方位 + Yaw FSM
        │ ws: detection                    │ /target_3d → multimodal_fusion_node
        ▼                                      │ /api/sport/request → Go2
    comm_server → ai_server → 前端         ▼
                                   multimodal_fusion_node
                                       (距离驱动门控权重)
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    detector_share = get_package_share_directory('go2_dynamic_detector')
    params_file = os.path.join(detector_share, 'config', 'detector_params.yaml')

    # target_tracker 参数文件
    try:
        tracker_share = get_package_share_directory('go2_target_tracker')
        tracker_params_file = os.path.join(tracker_share, 'config', 'target_tracker_params.yaml')
    except Exception:
        # go2_target_tracker 未安装时可仍启动流水线（缺少 Yaw 自转 + /target_3d）
        tracker_params_file = ''

    # ── 顶层 launch args ──
    use_rviz_arg = DeclareLaunchArgument(
        'use_rviz',
        default_value='false',
        description='true 时额外起 rviz2 并加载前端 dynamic.rviz 预设；默认 false。',
    )
    dog_id_arg = DeclareLaunchArgument(
        'dog_id',
        default_value='go2-001',
        description='机器狗 ID；后端注册为 <dog_id>-lidar 上报 comm_server。',
    )
    comm_url_arg = DeclareLaunchArgument(
        'comm_url',
        default_value='ws://127.0.0.1:8001',
        description='comm_server WebSocket URL。',
    )
    fence_path_arg = DeclareLaunchArgument(
        'fence_path',
        # 默认指向仓库内 multimodal_auth 的围栏目录（相对运行目录）。
        default_value='src/dogside/multimodal_auth/data/fences',
        description='围栏 GeoJSON 文件或目录；省略则无围栏（不告警，仅调试）。',
    )
    enable_yaw_arg = DeclareLaunchArgument(
        'enable_yaw_control',
        default_value='true' if tracker_params_file else 'false',
        description='启用 go2_target_tracker（Yaw 自转 + /target_3d 发布）。',
    )

    # ── 前端：背景差分 + DBSCAN → /dynamic_points ──
    # 走 ROS 参数（detector_params.yaml 里 input_topic=point_cloud2，不要改）。
    detector_node = Node(
        package='go2_dynamic_detector',
        executable='dynamic_detector_node',
        name='dynamic_detector_node',
        parameters=[params_file],
        output='screen',
    )

    # ── 后端：跟踪 + 围栏判定 + 告警 ──
    # 节点用 argparse 接参，故用 arguments=[...] 传命令行（非 parameters）。
    # 显式 --topic dynamic_points 与默认一致，流水线里写清更直观。
    intrusion_node = Node(
        package='go2_lidar_intrusion',
        executable='intrusion_detector',
        name='go2_lidar_intrusion',
        output='screen',
        arguments=[
            '--comm-url', LaunchConfiguration('comm_url'),
            '--dog-id', LaunchConfiguration('dog_id'),
            '--fence-path', LaunchConfiguration('fence_path'),
            '--topic', 'dynamic_points',
        ],
    )

    # ── ★新增★ 目标追踪 + Yaw 自转控制 ──
    # 从 /dynamic_clusters 提取 3D 坐标 + 方位 → 发布 /target_3d → 驱动 Yaw FSM
    # 若 go2_target_tracker 未安装，enable_yaw_control:=false 可跳过
    target_tracker_node = Node(
        package='go2_target_tracker',
        executable='target_tracker_node',
        name='target_tracker_node',
        parameters=[tracker_params_file] if tracker_params_file else [],
        output='screen',
        condition=IfCondition(LaunchConfiguration('enable_yaw_control')),
    )

    # ── 可选 rviz2（use_rviz:=true），复用前端 dynamic.rviz 预设 ──
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', os.path.join(detector_share, 'config', 'dynamic.rviz')],
        condition=IfCondition(LaunchConfiguration('use_rviz')),
        output='screen',
    )

    return LaunchDescription([
        use_rviz_arg,
        dog_id_arg,
        comm_url_arg,
        fence_path_arg,
        enable_yaw_arg,
        detector_node,
        intrusion_node,
        target_tracker_node,
        rviz_node,
    ])

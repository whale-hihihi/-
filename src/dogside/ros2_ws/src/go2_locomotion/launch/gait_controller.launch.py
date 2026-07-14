from launch import LaunchDescription
from launch_ros.actions import LifecycleNode

def generate_launch_description():
    return LaunchDescription([
        LifecycleNode(
            package="go2_locomotion",
            executable="gait_controller",
            name="gait_controller",
            output="screen",
            parameters=[{
                "dog_ip": "192.168.123.161",
                "publish_rate_hz": 1.0,
                "default_speed_level": 3,
                "default_gait": "TrotRun",
                "obstacle_avoidance": True,
            }],
        ),
    ])

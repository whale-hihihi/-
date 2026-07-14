#!/usr/bin/env python3
"""
Bridge Nav2 /cmd_vel to Unitree Go2 SportClient.Move()

Subscribes to /cmd_vel (Twist) and sends velocity commands to Go2.
Also publishes /odom from /sportmodestate for Nav2 odometry.
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Vector3
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Header
import math

try:
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    HAS_SDK = True
except ImportError:
    HAS_SDK = False
    print("[WARN] unitree_sdk2py not available, running in simulation mode")


class CmdVelBridge(Node):
    def __init__(self):
        super().__init__('cmd_vel_bridge')

        self.declare_parameter('dog_ip', '192.168.123.161')
        self.declare_parameter('publish_rate', 20.0)
        self.declare_parameter('max_linear_x', 0.3)
        self.declare_parameter('max_linear_y', 0.0)
        self.declare_parameter('max_angular_z', 1.0)

        self.sport_client = None
        if HAS_SDK:
            self.sport_client = SportClient()
            self.sport_client.SetTimeout(10.0)
            self.sport_client.Init()
            self.get_logger().info('SportClient initialized')

        self.cmd_vel_sub = self.create_subscription(
            Twist, '/cmd_vel', self.cmd_vel_callback, 10)

        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)

        # Subscribe to Go2 sport mode state for odometry
        self.sport_state_sub = self.create_subscription(
            JointState, '/sportmodestate', self.sport_state_callback, 10)

        self.latest_twist = Twist()
        self.cmd_timeout = 0.5  # seconds
        self.last_cmd_time = self.get_clock().now()

        # Odometry state
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.prev_time = self.get_clock().now()

        # Watchdog timer
        self.timer = self.create_timer(1.0 / self.get_parameter('publish_rate').value, self.timer_callback)

        self.get_logger().info('cmd_vel_bridge started')

    def cmd_vel_callback(self, msg: Twist):
        self.latest_twist = msg
        self.last_cmd_time = self.get_clock().now()

        if self.sport_client:
            vx = max(-self.get_parameter('max_linear_x').value,
                     min(self.get_parameter('max_linear_x').value, msg.linear.x))
            vy = max(-self.get_parameter('max_linear_y').value,
                     min(self.get_parameter('max_linear_y').value, msg.linear.y))
            vyaw = max(-self.get_parameter('max_angular_z').value,
                       min(self.get_parameter('max_angular_z').value, msg.angular.z))
            try:
                self.sport_client.Move(vx, vy, vyaw)
            except Exception as e:
                self.get_logger().error(f'Move failed: {e}')

    def sport_state_callback(self, msg: JointState):
        """Convert sportmodestate to odometry.

        sportmodestate contains [vx, vy, vyaw, roll, pitch, yaw, body_height, ...]
        in the velocity fields.
        """
        # Build a simple odometry message
        now = self.get_clock().now()
        dt = (now - self.prev_time).nanoseconds / 1e9
        self.prev_time = now

        # sportmodestate position data is in joint positions
        # The exact mapping depends on Unitree's convention
        # For now, integrate velocity for dead-reckoning
        if len(msg.velocity) >= 3:
            vx = msg.velocity[0]
            vy = msg.velocity[1]
            vyaw = msg.velocity[2]

            self.theta += vyaw * dt
            self.x += (vx * math.cos(self.theta) - vy * math.sin(self.theta)) * dt
            self.y += (vx * math.sin(self.theta) + vy * math.cos(self.theta)) * dt

        odom = Odometry()
        odom.header = Header()
        odom.header.stamp = now.to_msg()
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'body'
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation.z = math.sin(self.theta / 2)
        odom.pose.pose.orientation.w = math.cos(self.theta / 2)
        if len(msg.velocity) >= 3:
            odom.twist.twist.linear.x = msg.velocity[0]
            odom.twist.twist.linear.y = msg.velocity[1]
            odom.twist.twist.angular.z = msg.velocity[2]

        self.odom_pub.publish(odom)

    def timer_callback(self):
        # Stop if no cmd_vel received for a while
        elapsed = (self.get_clock().now() - self.last_cmd_time).nanoseconds / 1e9
        if elapsed > self.cmd_timeout and self.sport_client:
            try:
                self.sport_client.Move(0.0, 0.0, 0.0)
            except Exception:
                pass


def main(args=None):
    rclpy.init(args=args)
    node = CmdVelBridge()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

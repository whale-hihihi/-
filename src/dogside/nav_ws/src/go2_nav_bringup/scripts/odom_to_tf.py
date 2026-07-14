#!/usr/bin/env python3
"""
Subscribe to /utlidar/robot_odom and broadcast odom → base_link TF.
Also republishes as /odom for Nav2 compatibility.
"""
import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from tf2_ros import TransformBroadcaster


class OdomTFBridge(Node):
    def __init__(self):
        super().__init__('odom_tf_bridge')
        self.tf_broadcaster = TransformBroadcaster(self)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)

        self.sub = self.create_subscription(
            Odometry, '/utlidar/robot_odom', self.odom_callback, 10)
        self.get_logger().info('odom_tf_bridge started (odom -> base_link)')

    def odom_callback(self, msg: Odometry):
        t = TransformStamped()
        t.header = msg.header
        t.child_frame_id = msg.child_frame_id
        t.transform.translation.x = msg.pose.pose.position.x
        t.transform.translation.y = msg.pose.pose.position.y
        t.transform.translation.z = msg.pose.pose.position.z
        t.transform.rotation = msg.pose.pose.orientation
        self.tf_broadcaster.sendTransform(t)

        odom = Odometry()
        odom.header = msg.header
        odom.child_frame_id = msg.child_frame_id
        odom.pose = msg.pose
        odom.twist = msg.twist
        self.odom_pub.publish(odom)


def main(args=None):
    rclpy.init(args=args)
    node = OdomTFBridge()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

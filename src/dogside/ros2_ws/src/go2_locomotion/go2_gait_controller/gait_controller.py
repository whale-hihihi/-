"""
GO2 Gait Controller - ROS 2 Lifecycle Node

Bridges /go2/cmd_vel (Twist) to Unitree SportClient.Move(vx, vy, vyaw).
Publishes /go2/robot_state (DogHealth) at 1Hz.
"""

import rclpy
from rclpy.lifecycle import LifecycleNode, TransitionCallbackReturn
from geometry_msgs.msg import Twist
from std_msgs.msg import Header

from go2_patrol_msgs.msg import DogHealth, GaitCommand

# Unitree SDK2 Python imports — available after installing unitree_sdk2py
try:
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    from unitree_sdk2py.go2.sport.sport_client import ObstaclesAvoidClient
    HAS_SDK = True
except ImportError:
    HAS_SDK = False


class GaitController(LifecycleNode):
    def __init__(self):
        super().__init__("gait_controller")

        self.declare_parameter("dog_ip", "192.168.123.161")
        self.declare_parameter("publish_rate_hz", 1.0)
        self.declare_parameter("default_speed_level", 3)
        self.declare_parameter("default_gait", "TrotRun")
        self.declare_parameter("obstacle_avoidance", True)

        self._sport_client = None
        self._avoid_client = None
        self._cmd_vel_sub = None
        self._gait_cmd_sub = None
        self._health_pub = None
        self._health_timer = None
        self._speed_level = self.get_parameter("default_speed_level").value
        self._gait_mode = self.get_parameter("default_gait").value
        self._obstacle_avoidance = self.get_parameter("obstacle_avoidance").value

    def on_configure(self, state):
        self.get_logger().info("Configuring gait controller...")

        if HAS_SDK:
            dog_ip = self.get_parameter("dog_ip").value
            self._sport_client = SportClient()
            self._sport_client.SetTimeout(10.0)
            self._sport_client.Init()
            self.get_logger().info(f"SportClient initialized (target: {dog_ip})")

            self._avoid_client = ObstaclesAvoidClient()
            self._avoid_client.SetTimeout(10.0)
            self._avoid_client.Init()
        else:
            self.get_logger().warn("unitree_sdk2py not available — running in simulation mode")

        self._health_pub = self.create_lifecycle_publisher(DogHealth, "/go2/robot_state", 10)
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state):
        self.get_logger().info("Activating gait controller...")

        # Stand up the dog
        if self._sport_client:
            self._sport_client.StandUp()

        # Enable obstacle avoidance
        if self._avoid_client and self._obstacle_avoidance:
            self._avoid_client.Switch(True)

        # Subscribe to velocity commands
        self._cmd_vel_sub = self.create_subscription(
            Twist, "/go2/cmd_vel", self._cmd_vel_callback, 10
        )

        # Subscribe to gait commands
        self._gait_cmd_sub = self.create_subscription(
            GaitCommand, "/go2/gait_command", self._gait_command_callback, 10
        )

        # Health status publisher at 1Hz
        rate = self.get_parameter("publish_rate_hz").value
        self._health_timer = self.create_timer(1.0 / rate, self._publish_health)

        return super().on_activate(state)

    def on_deactivate(self, state):
        self.get_logger().info("Deactivating gait controller...")

        if self._cmd_vel_sub:
            self.destroy_subscription(self._cmd_vel_sub)
        if self._gait_cmd_sub:
            self.destroy_subscription(self._gait_cmd_sub)
        if self._health_timer:
            self.destroy_timer(self._health_timer)

        # Damp (sit down)
        if self._sport_client:
            self._sport_client.Damp()

        return super().on_deactivate(state)

    def on_cleanup(self, state):
        self._sport_client = None
        self._avoid_client = None
        self._health_pub = None
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state):
        self.get_logger().info("Shutting down gait controller...")
        if self._sport_client:
            self._sport_client.Damp()
        return TransitionCallbackReturn.SUCCESS

    def _cmd_vel_callback(self, msg: Twist):
        if not self._sport_client:
            return

        vx = msg.linear.x
        vy = msg.linear.y
        vyaw = msg.angular.z

        try:
            self._sport_client.Move(vx, vy, vyaw)
        except Exception as e:
            self.get_logger().error(f"Move command failed: {e}")

    def _gait_command_callback(self, msg: GaitCommand):
        if not self._sport_client:
            return

        try:
            if msg.gait_mode:
                self._gait_mode = msg.gait_mode
                gait_map = {
                    "StaticWalk": self._sport_client.StaticWalk,
                    "TrotRun": self._sport_client.TrotRun,
                    "EconomicGait": self._sport_client.EconomicGait,
                }
                gait_fn = gait_map.get(msg.gait_mode)
                if gait_fn:
                    gait_fn()
                    self.get_logger().info(f"Switched gait to {msg.gait_mode}")

            if msg.speed_level > 0:
                self._speed_level = msg.speed_level
                self._sport_client.SpeedLevel(msg.speed_level)
                self.get_logger().info(f"Set speed level to {msg.speed_level}")

            if self._avoid_client:
                self._obstacle_avoidance = msg.obstacle_avoidance
                self._avoid_client.Switch(msg.obstacle_avoidance)

        except Exception as e:
            self.get_logger().error(f"Gait command failed: {e}")

    def _publish_health(self):
        if not self._health_pub or not self._health_pub.is_activated:
            return

        msg = DogHealth()
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.dog_id = "dog-00000000-0000-0000-0000-000000000001"  # TODO: from config
        msg.gait_mode = self._gait_mode
        msg.speed_level = self._speed_level
        msg.obstacle_avoidance_enabled = self._obstacle_avoidance
        msg.emergency_stop = False

        # TODO: read actual battery/IMU from /lowstate topic
        msg.battery_percent = 100.0
        msg.battery_voltage = 28.5
        msg.cpu_temp_c = 45.0
        msg.gpu_temp_c = 42.0

        self._health_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = GaitController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

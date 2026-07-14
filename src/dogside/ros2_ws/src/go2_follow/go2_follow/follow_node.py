#!/usr/bin/env python3
"""Follow node — 主动跟随编排节点 (Phase 3)。

订阅:
    /target_tracked_3d (TrackingCommand) — ESKF 输出的目标 3D 位姿
    /sportmodestate (SportModeState) — 机器人状态

发布:
    /go2/cmd_vel_follow (Twist) — 跟随速度指令，由 dds_web_bridge 消费
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from go2_patrol_msgs.msg import TrackingCommand
from unitree_go.msg import SportModeState

import numpy as np
import sys, os, math

from .follow_state_machine import (
    FollowStateMachine,
    FollowCommand,
    DECISION_GREEN,
    DECISION_YELLOW,
    DECISION_RED,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_MULTIMODAL = os.path.join(_HERE, "..", "..", "..", "..", "multimodal_auth")
if os.path.isdir(_MULTIMODAL) and _MULTIMODAL not in sys.path:
    sys.path.insert(0, _MULTIMODAL)


class FollowNode(Node):
    """主动跟随编排 ROS2 节点。

    桥接 ESKF (目标状态) → FollowStateMachine (FSM) → MPCFollower (速度指令) → /go2/cmd_vel_follow。
    """

    def __init__(self):
        super().__init__("go2_follow")

        # ── FSM ──
        self._fsm = FollowStateMachine()

        # ── MPC (惰性初始化，osqp 可能不可用) ──
        self._mpc = None

        # ── 最新数据 ──
        self._tracking_cmd: TrackingCommand | None = None
        self._robot_state: dict = {}
        self._latest_decision: str | None = None

        # ── 订阅 ──
        self._sub_tracked = self.create_subscription(
            TrackingCommand, "/target_tracked_3d", self._on_tracked, 10,
        )
        self._sub_sport = self.create_subscription(
            SportModeState, "/sportmodestate", self._on_sport, 10,
        )

        # ── 发布 ──
        self._pub_cmd_vel = self.create_publisher(Twist, "/go2/cmd_vel_follow", 10)

        # ── 定时器 (50Hz) ──
        self._timer = self.create_timer(0.02, self._control_loop)

        self.get_logger().info("Follow node started (Phase 3)")

    def _on_tracked(self, msg: TrackingCommand):
        self._tracking_cmd = msg

    def _on_sport(self, msg: SportModeState):
        try:
            yaw = float(math.atan2(
                2 * (msg.imu_state.quaternion[0] * msg.imu_state.quaternion[3] +
                     msg.imu_state.quaternion[1] * msg.imu_state.quaternion[2]),
                1 - 2 * (msg.imu_state.quaternion[2]**2 + msg.imu_state.quaternion[3]**2),
            ))
            self._robot_state = {
                "px": float(msg.position[0]),
                "py": float(msg.position[1]),
                "theta": yaw,
                "v": float(math.hypot(msg.velocity[0], msg.velocity[1])),
                "omega": float(msg.velocity[2]),
            }
        except Exception:
            pass

    def _control_loop(self):
        # ── 从 ESKF 提取目标数据 ──
        tc = self._tracking_cmd
        target_present = tc is not None and tc.is_tracking
        target_pos = None
        target_dist = None
        target_in_fov = True  # 假设 ESKF 已在跟踪

        if target_present and tc is not None:
            target_pos = (float(tc.position[0]), float(tc.position[1]), float(tc.position[2]))
            target_dist = float(tc.distance)
            target_in_fov = abs(float(tc.azimuth)) <= math.radians(self._fsm.fov_half_angle_deg)

        # ── FSM 更新 ──
        cmd: FollowCommand = self._fsm.update(
            target_present=target_present,
            target_position=target_pos,
            target_distance=target_dist,
            target_in_fov=target_in_fov,
            decision=self._latest_decision,
            robot_state=self._robot_state,
        )

        # ── 根据 FSM 模式生成速度 ──
        v_cmd, omega_cmd = 0.0, 0.0
        match cmd.mode:
            case "follow":
                if self._mpc is None:
                    self._init_mpc()
                if self._mpc is not None and target_pos is not None:
                    state = np.array([
                        self._robot_state.get("px", 0.0),
                        self._robot_state.get("py", 0.0),
                        self._robot_state.get("theta", 0.0),
                        self._robot_state.get("v", 0.0),
                        self._robot_state.get("omega", 0.0),
                    ])
                    target_p = np.array([target_pos[0], target_pos[1]])
                    v_cmd, omega_cmd = self._mpc.solve(state, target_p)
            case "approach":
                v_cmd, omega_cmd = 0.3, 0.0  # 简单前进接近
            case "stop" | "alarm" | "halt":
                v_cmd, omega_cmd = 0.0, 0.0
            case _:
                pass  # none / yaw / return — 不产生速度

        # ── 发布 ──
        twist = Twist()
        twist.linear.x = float(v_cmd)
        twist.angular.z = float(omega_cmd)
        self._pub_cmd_vel.publish(twist)

    def _init_mpc(self):
        try:
            from models.control.mpc_follower import MPCFollower
            self._mpc = MPCFollower()
            self.get_logger().info("MPC solver initialized")
        except Exception as e:
            self.get_logger().warn(f"MPC not available: {e}")

    def set_decision(self, decision: str) -> None:
        """外部设置 TrafficLightDecider 决策。"""
        self._latest_decision = decision


def main(args=None):
    rclpy.init(args=args)
    node = FollowNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

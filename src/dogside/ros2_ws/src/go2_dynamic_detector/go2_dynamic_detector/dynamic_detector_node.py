# Copyright (c) 2024, RoboVerse community
# SPDX-License-Identifier: BSD-3-Clause

"""Dynamic-detector ROS2 node.

Data flow
---------
1. Subscribe to the Go2 LiDAR point cloud (``/point_cloud2``, frame
   ``odom``, QoS BEST_EFFORT/KEEP_LAST depth 1). The cloud is already in
   the world (odom) frame, so no TF compensation is needed.
2. Feed every processed frame into the voxel-occupancy background model.
3. Differencing the current cloud against the background yields a set of
   dynamic points (transient returns).
4. DBSCAN clusters those points into object candidates; geometric filters
   drop implausible clusters.
5. Publish:
   * a coloured ``PointCloud2`` of the dynamic points (red), and
   * a ``MarkerArray`` of bounding-box cubes + text labels per cluster.

All output is in the ``odom`` frame to match the input.
"""

import struct

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    HistoryPolicy,
    DurabilityPolicy,
)
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker, MarkerArray
from builtin_interfaces.msg import Duration

from go2_dynamic_detector.occupancy_background import OccupancyBackground
from go2_dynamic_detector.clustering import cluster_dynamic_points

# Fixed frame for every published message (matches the Go2 cloud).
FRAME_ID = 'odom'


def _pack_rgb(r: int, g: int, b: int) -> float:
    """Pack an RGB triple into the float32 slot used by rviz's RGB8 colour
    transformer (little-endian: R in low byte)."""
    rgb_int = (r & 0xFF) << 16 | (g & 0xFF) << 8 | (b & 0xFF)
    return struct.unpack('f', struct.pack('I', rgb_int))[0]


class DynamicDetectorNode(Node):
    """ROS2 node that detects and publishes moving objects in the scene."""

    def __init__(self) -> None:
        super().__init__('dynamic_detector_node')

        # --- Declare all tunable parameters with defaults. --------------
        self.declare_parameter('voxel_size', 0.05)
        self.declare_parameter('warmup_frames', 30)
        self.declare_parameter('static_threshold', 15)
        self.declare_parameter('cluster_eps', 0.15)
        self.declare_parameter('cluster_min_points', 8)
        self.declare_parameter('min_cluster_points', 8)
        self.declare_parameter('min_height', 0.10)
        self.declare_parameter('max_height', 2.00)
        self.declare_parameter('min_size', 0.10)
        self.declare_parameter('max_size', 2.00)
        self.declare_parameter('process_every', 1)
        self.declare_parameter('input_topic', 'point_cloud2')
        self.declare_parameter('dynamic_points_topic', 'dynamic_points')
        self.declare_parameter('dynamic_clusters_topic', 'dynamic_clusters')

        p = lambda name: self.get_parameter(name).value
        self.voxel_size = float(p('voxel_size'))
        self.warmup_frames = int(p('warmup_frames'))
        self.static_threshold = int(p('static_threshold'))
        self.cluster_eps = float(p('cluster_eps'))
        self.cluster_min_points = int(p('cluster_min_points'))
        self.min_cluster_points = int(p('min_cluster_points'))
        self.min_height = float(p('min_height'))
        self.max_height = float(p('max_height'))
        self.min_size = float(p('min_size'))
        self.max_size = float(p('max_size'))
        self.process_every = int(p('process_every'))
        input_topic = str(p('input_topic'))
        dynamic_points_topic = str(p('dynamic_points_topic'))
        dynamic_clusters_topic = str(p('dynamic_clusters_topic'))

        # --- Background model. -----------------------------------------
        self.bg = OccupancyBackground(
            voxel_size=self.voxel_size,
            static_threshold=self.static_threshold,
            warmup_frames=self.warmup_frames,
        )

        # --- Frame throttle counter. -----------------------------------
        self._counter = 0

        # --- Subscriber with BEST_EFFORT QoS to match the publisher. ---
        best_effort_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._sub = self.create_subscription(
            PointCloud2, input_topic, self._on_cloud, best_effort_qos
        )

        # --- Publishers. -----------------------------------------------
        # Dynamic points: lossy is fine, mirror the input policy.
        self._pub_dyn = self.create_publisher(
            PointCloud2, dynamic_points_topic, best_effort_qos
        )
        # Markers: must be reliable so RViz doesn't drop delete-all /
        # update packets.
        self._pub_markers = self.create_publisher(
            MarkerArray, dynamic_clusters_topic,
            QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                durability=DurabilityPolicy.VOLATILE,
            ),
        )

        self.get_logger().info(
            f'Subscribing to "{input_topic}" (BEST_EFFORT), '
            f'publishing "{dynamic_points_topic}" + "{dynamic_clusters_topic}".'
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _empty_markers(self, stamp) -> MarkerArray:
        """MarkerArray that wipes any previously drawn markers."""
        m = Marker()
        m.header.stamp = stamp
        m.header.frame_id = FRAME_ID
        m.action = Marker.DELETEALL
        return MarkerArray(markers=[m])

    def _make_cloud_header(self, stamp) -> Header:
        header = Header()
        header.stamp = stamp
        header.frame_id = FRAME_ID
        return header

    # ------------------------------------------------------------------
    # Cloud callback
    # ------------------------------------------------------------------
    def _on_cloud(self, msg: PointCloud2) -> None:
        # Throttle: only process every Nth frame.
        self._counter += 1
        if (self._counter % self.process_every) != 0:
            return

        # Extract XYZ as a contiguous (N, 3) float32 array.
        raw = np.asarray(
            list(point_cloud2.read_points(
                msg, field_names=('x', 'y', 'z'), skip_nans=True
            )),
            dtype=np.float32,
        )
        if raw.shape[0] == 0:
            self._pub_markers.publish(self._empty_markers(msg.header.stamp))
            empty_header = self._make_cloud_header(msg.header.stamp)
            self._pub_dyn.publish(
                point_cloud2.create_cloud(empty_header, _XYZRGB_FIELDS, [])
            )
            return
        xyz = raw.reshape(-1, 3)

        # Update the background model, then query which points are dynamic.
        self.bg.update(xyz)
        mask = self.bg.dynamic_point_mask(xyz)
        dyn = xyz[mask]

        if dyn.shape[0] < self.cluster_min_points:
            self._pub_markers.publish(self._empty_markers(msg.header.stamp))
            self._pub_dyn.publish(self._make_colored_cloud(msg.header.stamp, dyn))
            return

        clusters = cluster_dynamic_points(
            dyn,
            eps=self.cluster_eps,
            min_points=self.cluster_min_points,
            min_cluster_points=self.min_cluster_points,
            min_height=self.min_height,
            max_height=self.max_height,
            min_size=self.min_size,
            max_size=self.max_size,
        )

        markers = self._build_markers(clusters, msg.header.stamp)
        self._pub_markers.publish(markers)
        self._pub_dyn.publish(self._make_colored_cloud(msg.header.stamp, dyn))

        self.get_logger().debug(
            f'frame={self.bg.frame_count} pts={xyz.shape[0]} '
            f'dyn={dyn.shape[0]} clusters={len(clusters)}'
        )

    # ------------------------------------------------------------------
    # Output builders
    # ------------------------------------------------------------------
    def _make_colored_cloud(self, stamp, xyz: np.ndarray) -> PointCloud2:
        """Build a red PointCloud2 with an rgb float32 field."""
        header = self._make_cloud_header(stamp)
        red = _pack_rgb(255, 0, 0)
        if xyz.shape[0] == 0:
            return point_cloud2.create_cloud(header, _XYZRGB_FIELDS, [])
        rgb_col = np.full((xyz.shape[0], 1), red, dtype=np.float32)
        points = np.hstack([xyz.astype(np.float32), rgb_col]).tolist()
        return point_cloud2.create_cloud(header, _XYZRGB_FIELDS, points)

    def _build_markers(self, clusters, stamp) -> MarkerArray:
        """One CUBE + one TEXT label per cluster, plus a leading DELETEALL."""
        markers: list = [Marker(
            header=Header(stamp=stamp, frame_id=FRAME_ID),
            action=Marker.DELETEALL,
        )]

        lifetime = Duration(sec=0, nanosec=int(0.3 * 1e9))

        for i, c in enumerate(clusters):
            cube = Marker()
            cube.header.stamp = stamp
            cube.header.frame_id = FRAME_ID
            cube.ns = 'dynamic_clusters'
            cube.id = i * 2
            cube.type = Marker.CUBE
            cube.action = Marker.ADD
            cube.pose.position.x = float(c['centroid'][0])
            cube.pose.position.y = float(c['centroid'][1])
            cube.pose.position.z = float(c['centroid'][2])
            cube.pose.orientation.w = 1.0
            cube.scale.x = float(c['size'][0])
            cube.scale.y = float(c['size'][1])
            cube.scale.z = float(c['size'][2])
            cube.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=0.3)
            cube.lifetime = lifetime
            markers.append(cube)

            text = Marker()
            text.header.stamp = stamp
            text.header.frame_id = FRAME_ID
            text.ns = 'dynamic_clusters'
            text.id = i * 2 + 1
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD
            text.pose.position.x = float(c['centroid'][0])
            text.pose.position.y = float(c['centroid'][1])
            text.pose.position.z = float(c['centroid'][2] + 0.3)
            text.pose.orientation.w = 1.0
            text.scale.z = 0.15
            text.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0)
            text.text = f'moving #{i} ({c["n_points"]}pts)'
            text.lifetime = lifetime
            markers.append(text)

        return MarkerArray(markers=markers)


# PointCloud2 fields for x/y/z + rgb, 16 bytes per point (matches the Go2
# cloud layout except colour replaces intensity).
_XYZRGB_FIELDS = [
    PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
]


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DynamicDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

"""ROS 2 node: semantic point clouds (camera frame) -> TF2 -> semantic elevation grid in `map`.

Publishes
  ~/semantic_labels   nav_msgs/OccupancyGrid  (cell value = class id, -1 unknown; for RViz2 inspection)
  ~/elevation         nav_msgs/OccupancyGrid  (elevation scaled to 0..100 over [z_min, z_max])
  ~/class_probs       std_msgs/Float32MultiArray  (H x W x K, consumed by traversability_mapping)
"""
from __future__ import annotations

import os
import sys

import numpy as np

import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32MultiArray, MultiArrayDimension
from tf2_ros import Buffer, TransformListener

sys.path.insert(0, os.environ.get("OVP_ROOT", os.path.expanduser("~/open-vocabulary-3d-robot-perception")))

from geometry.coordinate_transform import apply, transform_from_tf  # noqa: E402
from mapping.semantic_mapping import GridSpec, SemanticGridMap  # noqa: E402


def parse_cloud(msg: PointCloud2, k: int):
    n_f = 4 + k
    raw = np.frombuffer(msg.data, np.uint8).reshape(msg.width * msg.height, msg.point_step)
    f = raw[:, : 4 * n_f].copy().view(np.float32)
    return f[:, :3], f[:, 3], f[:, 4:4 + k]


def grid_msg(spec: GridSpec, data: np.ndarray, frame: str, stamp) -> OccupancyGrid:
    m = OccupancyGrid()
    m.header.frame_id, m.header.stamp = frame, stamp
    m.info.resolution = spec.resolution
    m.info.height, m.info.width = spec.shape
    m.info.origin.position.x, m.info.origin.position.y = spec.x_min, spec.y_min
    m.info.origin.orientation.w = 1.0
    m.data = data.astype(np.int8).ravel().tolist()
    return m


class SemanticMappingNode(Node):
    def __init__(self):
        super().__init__("semantic_mapping")
        p = self.declare_parameter
        p("map_frame", "map"); p("num_classes", 9); p("resolution", 0.10)
        p("size_x", 40.0); p("size_y", 40.0); p("origin_x", -20.0); p("origin_y", -20.0)
        p("fusion_rule", "bayesian"); p("publish_period", 0.5)
        g = lambda n: self.get_parameter(n).value
        self.k = g("num_classes")
        self.spec = GridSpec(g("origin_x"), g("origin_y"), g("size_x"), g("size_y"), g("resolution"))
        self.map = SemanticGridMap(self.spec, self.k, fusion=g("fusion_rule"))
        self.tf = Buffer(); self.tfl = TransformListener(self.tf, self)
        self.create_subscription(PointCloud2, "semantic_cloud", self.on_cloud, 5)
        self.pub_lab = self.create_publisher(OccupancyGrid, "~/semantic_labels", 1)
        self.pub_elev = self.create_publisher(OccupancyGrid, "~/elevation", 1)
        self.pub_probs = self.create_publisher(Float32MultiArray, "~/class_probs", 1)
        self.create_timer(g("publish_period"), self.publish)

    def on_cloud(self, msg: PointCloud2):
        try:
            tf = self.tf.lookup_transform(self.get_parameter("map_frame").value, msg.header.frame_id,
                                          Time.from_msg(msg.header.stamp))
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"TF unavailable: {e}", throttle_duration_sec=2.0)
            return
        xyz, conf, probs = parse_cloud(msg, self.k)
        self.map.integrate(apply(transform_from_tf(tf), xyz.astype(np.float64)), probs=probs, confidence=conf)

    def publish(self):
        stamp = self.get_clock().now().to_msg()
        frame = self.get_parameter("map_frame").value
        self.pub_lab.publish(grid_msg(self.spec, self.map.labels(), frame, stamp))
        e = self.map.elevation
        if np.isfinite(e).any():
            lo, hi = np.nanmin(e), np.nanmax(e)
            ev = np.where(np.isfinite(e), (e - lo) / max(hi - lo, 1e-6) * 100, -1)
            self.pub_elev.publish(grid_msg(self.spec, ev, frame, stamp))
        # elevation stats + class probs for the traversability node: [elev, zmin, zmax, frames_seen, p_0..p_K-1]
        h, w = self.spec.shape
        stack = np.dstack([e, np.where(np.isfinite(self.map.z_min), self.map.z_min, np.nan),
                           np.where(np.isfinite(self.map.z_max), self.map.z_max, np.nan),
                           self.map.frames_seen, self.map.class_probs()]).astype(np.float32)
        arr = Float32MultiArray()
        arr.layout.dim = [MultiArrayDimension(label=l, size=s, stride=0) for l, s in
                          (("rows", h), ("cols", w), ("channels", stack.shape[-1]))]
        arr.data = stack.ravel().tolist()
        self.pub_probs.publish(arr)


def main():
    rclpy.init()
    rclpy.spin(SemanticMappingNode())
    rclpy.shutdown()


if __name__ == "__main__":
    main()

"""ROS 2 node: semantic elevation grid -> traversability OccupancyGrid for Nav2.

Subscribes to semantic_mapping/class_probs and publishes ``~/costmap``
(nav_msgs/OccupancyGrid: -1 unknown, 0..99 cost, 100 lethal) which can be fed
to a Nav2 costmap through a StaticLayer subscribed to this topic
(``map_topic: /traversability_mapping/costmap``, ``subscribe_to_updates: true``).
"""
from __future__ import annotations

import os
import sys

import numpy as np

import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Float32MultiArray

sys.path.insert(0, os.environ.get("OVP_ROOT", os.path.expanduser("~/open-vocabulary-3d-robot-perception")))

from mapping.traversability import (TraversabilityConfig, combine_costs, geometric_cost,  # noqa: E402
                                    geometric_features, semantic_cost, to_nav2_occupancy)
from perception.open_vocabulary import TerrainVocabulary  # noqa: E402


class TraversabilityNode(Node):
    def __init__(self):
        super().__init__("traversability_mapping")
        p = self.declare_parameter
        p("vocabulary", "configs/terrain_vocabulary.yaml"); p("map_frame", "map")
        p("resolution", 0.10); p("origin_x", -20.0); p("origin_y", -20.0)
        p("max_slope_deg", 25.0); p("max_step", 0.15); p("max_roughness", 0.06); p("max_depression", 0.12)
        g = lambda n: self.get_parameter(n).value
        root = os.environ.get("OVP_ROOT", ".")
        vocab = TerrainVocabulary.from_yaml(os.path.join(root, g("vocabulary")))
        self.costs, self.compliance = vocab.costs, vocab.compliance
        self.cfg = TraversabilityConfig(max_slope_deg=g("max_slope_deg"), max_step=g("max_step"),
                                        max_roughness=g("max_roughness"), max_depression=g("max_depression"))
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(OccupancyGrid, "~/costmap", qos)
        self.create_subscription(Float32MultiArray, "semantic_mapping/class_probs", self.on_map, 1)

    def on_map(self, msg: Float32MultiArray):
        h, w, c = (d.size for d in msg.layout.dim)
        a = np.asarray(msg.data, np.float32).reshape(h, w, c)
        elev, zmin, zmax, seen, probs = a[..., 0], a[..., 1], a[..., 2], a[..., 3], a[..., 4:]
        feat = geometric_features(elev.astype(float), zmin.astype(float), zmax.astype(float),
                                  self.get_parameter("resolution").value, self.cfg)
        sem = np.where(seen > 0, semantic_cost(probs, self.costs), 0.0)
        comp = np.where(seen > 0, probs @ self.compliance, 0.0)  # semantic-aware: discount compliant vegetation
        cost = combine_costs(geometric_cost(feat, self.cfg) * (1 - np.clip(comp, 0, 1)), sem, self.cfg.combine)
        cost = np.where(feat["known"], cost, np.nan)
        out = OccupancyGrid()
        out.header.frame_id = self.get_parameter("map_frame").value
        out.header.stamp = self.get_clock().now().to_msg()
        out.info.resolution = self.get_parameter("resolution").value
        out.info.height, out.info.width = h, w
        out.info.origin.position.x = self.get_parameter("origin_x").value
        out.info.origin.position.y = self.get_parameter("origin_y").value
        out.info.origin.orientation.w = 1.0
        out.data = to_nav2_occupancy(cost, self.cfg.lethal_threshold).ravel().tolist()
        self.pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(TraversabilityNode())
    rclpy.shutdown()


if __name__ == "__main__":
    main()

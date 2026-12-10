"""ROS 2 node: synchronised RGB + depth + CameraInfo -> dense open-vocabulary semantics.

Publishes
  ~/semantic_image   sensor_msgs/Image (rgb8 colour-coded labels)
  ~/semantic_cloud   sensor_msgs/PointCloud2 in the camera optical frame with fields
                     x, y, z (float32), label (uint8), confidence (float32), p_0..p_{K-1} (float32)

The framework repository root must be on PYTHONPATH (``export OVP_ROOT=...``).
Backend 'foundation' uses DINOv2 + dense CLIP + a trained fusion checkpoint.
"""
from __future__ import annotations

import os
import sys

import numpy as np

import rclpy
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField

sys.path.insert(0, os.environ.get("OVP_ROOT", os.path.expanduser("~/open-vocabulary-3d-robot-perception")))

import torch  # noqa: E402

from geometry.camera_model import PinholeCamera  # noqa: E402
from geometry.depth_projection import backproject_depth  # noqa: E402
from models.fusion import CrossAttentionFusion  # noqa: E402
from perception.image_pipeline import PerceptionPipeline, build_foundation_backends  # noqa: E402
from perception.open_vocabulary import TerrainVocabulary  # noqa: E402


def make_cloud(header, xyz, label, conf, probs) -> PointCloud2:
    k = probs.shape[1]
    names = ["x", "y", "z", "confidence"] + [f"p_{i}" for i in range(k)]
    fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate(names)]
    fields.append(PointField(name="label", offset=4 * len(names), datatype=PointField.UINT8, count=1))
    step = 4 * len(names) + 4
    buf = np.zeros((len(xyz), step), np.uint8)
    f32 = np.hstack([xyz, conf[:, None], probs]).astype(np.float32)
    buf[:, : 4 * len(names)] = f32.view(np.uint8).reshape(len(xyz), -1)
    buf[:, 4 * len(names)] = label.astype(np.uint8)
    msg = PointCloud2(header=header, height=1, width=len(xyz), fields=fields, is_bigendian=False,
                      point_step=step, row_step=step * len(xyz), is_dense=True)
    msg.data = buf.tobytes()
    return msg


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("foundation_model_perception")
        p = self.declare_parameter
        p("vocabulary", "configs/terrain_vocabulary.yaml")
        p("fusion_checkpoint", "data/checkpoints/fusion_cross_attention_real.pt")
        p("device", "cuda")
        p("dino_variant", "vits14")
        p("clip_model", "ViT-B/16")
        p("depth_scale", 0.001)  # uint16 mm -> m
        p("cloud_stride", 4)
        p("max_depth", 12.0)
        g = lambda n: self.get_parameter(n).value
        root = os.environ.get("OVP_ROOT", ".")
        self.vocab = TerrainVocabulary.from_yaml(os.path.join(root, g("vocabulary")))
        dino_fn, clip_fn, text_fn = build_foundation_backends(g("device"), g("dino_variant"), g("clip_model"))
        text = text_fn(self.vocab.prompts).float().cpu()
        fusion = CrossAttentionFusion(384, 512, text.shape[1], d_model=128, n_heads=4, n_layers=1)
        ck = os.path.join(root, g("fusion_checkpoint"))
        if os.path.exists(ck):
            fusion.load_state_dict(torch.load(ck, map_location="cpu"))
        else:
            self.get_logger().warn(f"fusion checkpoint {ck} not found - using untrained fusion head")
        self.pipe = PerceptionPipeline(lambda im: tuple(x.cpu() if hasattr(x, "cpu") else x for x in dino_fn(im)),
                                       lambda im: tuple(x.cpu() if hasattr(x, "cpu") else x for x in clip_fn(im)),
                                       fusion, text)
        self.bridge = CvBridge()
        self.pub_img = self.create_publisher(Image, "~/semantic_image", 2)
        self.pub_cloud = self.create_publisher(PointCloud2, "~/semantic_cloud", 2)
        subs = [Subscriber(self, Image, "rgb/image"), Subscriber(self, Image, "depth/image"),
                Subscriber(self, CameraInfo, "rgb/camera_info")]
        self.sync = ApproximateTimeSynchronizer(subs, queue_size=5, slop=0.05)
        self.sync.registerCallback(self.callback)

    def callback(self, rgb_msg: Image, depth_msg: Image, info: CameraInfo):
        rgb = self.bridge.imgmsg_to_cv2(rgb_msg, "rgb8")
        depth = self.bridge.imgmsg_to_cv2(depth_msg)
        depth = depth.astype(np.float32) * (self.get_parameter("depth_scale").value if depth.dtype == np.uint16 else 1.0)
        res = self.pipe.segment(rgb)
        self.pub_img.publish(self.bridge.cv2_to_imgmsg(self.vocab.palette[res.labels], "rgb8", header=rgb_msg.header))
        cam = PinholeCamera.from_camera_info(info)
        if depth.shape != rgb.shape[:2]:
            import cv2
            depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        pts = backproject_depth(depth, cam, None, stride=self.get_parameter("cloud_stride").value,
                                max_depth=self.get_parameter("max_depth").value, probs=res.probs,
                                labels=res.labels, confidence=res.confidence)
        self.pub_cloud.publish(make_cloud(rgb_msg.header, pts.xyz, pts.labels, pts.confidence, pts.probs))
        self.get_logger().debug(str({k: round(v * 1e3, 1) for k, v in res.timings.items()}))


def main():
    rclpy.init()
    rclpy.spin(PerceptionNode())
    rclpy.shutdown()


if __name__ == "__main__":
    main()

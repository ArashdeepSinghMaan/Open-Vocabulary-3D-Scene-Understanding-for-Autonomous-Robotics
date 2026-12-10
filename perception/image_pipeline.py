"""End-to-end per-frame perception pipeline.

    RGB-D -> {DINOv2, dense CLIP} -> fusion -> dense class probabilities
          -> (optional) Grounding DINO -> SAM 2 -> mask refinement
          -> back-projection -> map integration -> traversability

Backends are injected so the same pipeline runs with the real foundation
models (``build_foundation_backends``) or with any feature provider that
returns the same tensors (used for the CPU experiments in this repository).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np
import torch

from geometry.camera_model import PinholeCamera
from geometry.depth_projection import backproject_depth
from mapping.semantic_mapping import SemanticGridMap
from mapping.traversability import TraversabilityEstimator
from .confidence_estimation import entropy_confidence
from .semantic_segmentation import dense_probs, patch_logits_to_pixels, refine_with_masks


class FeatureBackend(Protocol):
    def __call__(self, rgb: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]: ...


@dataclass
class FrameResult:
    probs: np.ndarray
    labels: np.ndarray
    confidence: np.ndarray
    timings: dict = field(default_factory=dict)


class PerceptionPipeline:
    def __init__(self, dino: FeatureBackend, clip: FeatureBackend, fusion: torch.nn.Module,
                 text_embeddings: torch.Tensor, detector=None, segmenter=None, detection_prompts=None,
                 grid_map: SemanticGridMap | None = None, traversability: TraversabilityEstimator | None = None,
                 depth_stride: int = 2):
        self.dino, self.clip, self.fusion = dino, clip, fusion.eval()
        self.text = text_embeddings
        self.detector, self.segmenter = detector, segmenter
        self.detection_prompts = detection_prompts or []
        self.map, self.trav = grid_map, traversability
        self.depth_stride = depth_stride

    @torch.inference_mode()
    def segment(self, rgb: np.ndarray) -> FrameResult:
        t = {}
        t0 = time.perf_counter(); f_d, hw_d = self.dino(rgb); t["dinov2"] = time.perf_counter() - t0
        t0 = time.perf_counter(); f_c, hw_c = self.clip(rgb); t["clip"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        logits = self.fusion(f_d, f_c, hw_d, hw_c, self.text)
        probs = dense_probs(patch_logits_to_pixels(logits, hw_d, rgb.shape[:2]))
        t["fusion"] = time.perf_counter() - t0
        if self.detector is not None and self.segmenter is not None and self.detection_prompts:
            t0 = time.perf_counter()
            ids, prompts = zip(*self.detection_prompts)
            det = self.detector.detect(rgb, list(prompts))
            masks, mscore = self.segmenter.segment_boxes(rgb, det.boxes_xyxy)
            cls = np.array([ids[j] if j >= 0 else -1 for j in det.prompt_ids], int)
            probs = refine_with_masks(probs, masks, cls, det.scores * mscore)
            t["gdino+sam2"] = time.perf_counter() - t0
        return FrameResult(probs, probs.argmax(-1), entropy_confidence(probs), t)

    def process(self, rgb: np.ndarray, depth: np.ndarray, cam: PinholeCamera, T_map_cam: np.ndarray) -> FrameResult:
        res = self.segment(rgb)
        if self.map is not None:
            t0 = time.perf_counter()
            pts = backproject_depth(depth, cam, T_map_cam, stride=self.depth_stride, probs=res.probs,
                                    confidence=res.confidence)
            self.map.integrate(pts.xyz, probs=pts.probs, confidence=pts.confidence)
            res.timings["mapping"] = time.perf_counter() - t0
        return res

    def traversability(self):
        return None if (self.map is None or self.trav is None) else self.trav(self.map)


def build_foundation_backends(device: str = "cuda", dino_variant: str = "vits14", clip_name: str = "ViT-B/16",
                              short_side: int = 448) -> tuple[Callable, Callable, Callable]:
    """Real DINOv2 / dense-CLIP backends + CLIP text encoder (requires downloadable weights)."""
    from models.clip.image_encoder import CLIPImageEncoder
    from models.clip.text_encoder import CLIPTextEncoder
    from models.dinov2.feature_extractor import DINOv2FeatureExtractor
    dino = DINOv2FeatureExtractor(dino_variant, device)
    clip_img = CLIPImageEncoder.from_pretrained(clip_name, device)
    clip_txt = CLIPTextEncoder(clip_img.model, __import__("clip").tokenize, device)

    def dino_fn(rgb):
        f = dino.extract(rgb, short_side=short_side).patch_tokens
        return f.reshape(1, -1, f.shape[-1]), tuple(f.shape[1:3])

    def clip_fn(rgb):
        f = clip_img.encode_dense(rgb)
        return f.reshape(1, -1, f.shape[-1]), tuple(f.shape[:2])

    return dino_fn, clip_fn, clip_txt.encode

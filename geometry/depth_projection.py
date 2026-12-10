"""Back-project depth (+ per-pixel semantics) into 3-D points in any target frame."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera_model import PinholeCamera
from .coordinate_transform import apply


@dataclass
class SemanticPoints:
    xyz: np.ndarray  # (N,3)
    labels: np.ndarray | None = None  # (N,) int
    probs: np.ndarray | None = None  # (N,K) float
    confidence: np.ndarray | None = None  # (N,)
    pixels: np.ndarray | None = None  # (N,2) (u,v)


def backproject_depth(depth: np.ndarray, cam: PinholeCamera, T_target_cam: np.ndarray | None = None,
                      stride: int = 1, min_depth: float = 0.1, max_depth: float = 20.0,
                      labels: np.ndarray | None = None, probs: np.ndarray | None = None,
                      confidence: np.ndarray | None = None) -> SemanticPoints:
    """Vectorised back-projection of an (H,W) metric depth image.

    ``labels``/``confidence`` are (H,W); ``probs`` is (H,W,K). All are sampled
    with the same stride and validity mask so attributes stay aligned with points.
    """
    h, w = depth.shape
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[vs, us]
    valid = np.isfinite(z) & (z > min_depth) & (z < max_depth)
    u, v, z = us[valid].astype(np.float64), vs[valid].astype(np.float64), z[valid].astype(np.float64)
    xyz = np.stack([(u - cam.cx) * z / cam.fx, (v - cam.cy) * z / cam.fy, z], 1)
    if T_target_cam is not None:
        xyz = apply(T_target_cam, xyz)
    sel = (vs[valid], us[valid])
    return SemanticPoints(
        xyz=xyz,
        labels=None if labels is None else labels[sel],
        probs=None if probs is None else probs[sel],
        confidence=None if confidence is None else confidence[sel],
        pixels=np.stack([u, v], 1),
    )


def mask_centroid_3d(mask: np.ndarray, depth: np.ndarray, cam: PinholeCamera,
                     T_target_cam: np.ndarray | None = None, robust: bool = True) -> np.ndarray | None:
    """3-D position of a segmentation mask (median of back-projected pixels)."""
    pts = backproject_depth(np.where(mask, depth, np.nan), cam, T_target_cam).xyz
    if len(pts) == 0:
        return None
    return np.median(pts, 0) if robust else pts.mean(0)

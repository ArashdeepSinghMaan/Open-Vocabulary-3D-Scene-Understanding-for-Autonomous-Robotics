"""Visualisation helpers for dense patch features (DINOv2 or any (h,w,C) grid)."""
from __future__ import annotations

import numpy as np
import cv2


def pca_rgb(features: np.ndarray, n_components: int = 3, fg_mask: np.ndarray | None = None) -> np.ndarray:
    """Project (h,w,C) features onto the first 3 principal components -> uint8 (h,w,3)."""
    h, w, c = features.shape
    x = features.reshape(-1, c).astype(np.float64)
    fit = x if fg_mask is None else x[fg_mask.reshape(-1)]
    mu = fit.mean(0)
    _, _, vt = np.linalg.svd(fit - mu, full_matrices=False)
    p = (x - mu) @ vt[:n_components].T
    lo, hi = np.percentile(p, 1, axis=0), np.percentile(p, 99, axis=0)
    p = np.clip((p - lo) / (hi - lo + 1e-9), 0, 1)
    return (p.reshape(h, w, n_components) * 255).astype(np.uint8)


def similarity_map(features: np.ndarray, query_rc: tuple[int, int]) -> np.ndarray:
    """Cosine similarity of every patch to the patch at (row, col). Returns (h,w) in [-1,1]."""
    f = features / (np.linalg.norm(features, axis=-1, keepdims=True) + 1e-9)
    q = f[query_rc]
    return f @ q


def overlay(image: np.ndarray, heat: np.ndarray, alpha: float = 0.5, cmap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """Overlay a (h,w) heat map (any range) on an RGB uint8 image."""
    hm = cv2.resize(heat.astype(np.float32), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    hm = cv2.normalize(hm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    col = cv2.cvtColor(cv2.applyColorMap(hm, cmap), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(image, 1 - alpha, col, alpha, 0)

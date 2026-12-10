"""Render grid maps to RGB images for reports / RViz-free inspection."""
from __future__ import annotations

import numpy as np
import cv2


def colorize_labels(labels: np.ndarray, palette: np.ndarray, unknown=(40, 40, 40)) -> np.ndarray:
    out = np.empty((*labels.shape, 3), np.uint8)
    out[:] = unknown
    m = labels >= 0
    out[m] = palette[labels[m]]
    return out


def colorize_scalar(x: np.ndarray, vmin=None, vmax=None, cmap=cv2.COLORMAP_VIRIDIS, unknown=(40, 40, 40)) -> np.ndarray:
    m = np.isfinite(x)
    vmin = np.nanmin(x) if vmin is None else vmin
    vmax = np.nanmax(x) if vmax is None else vmax
    n = np.zeros(x.shape, np.uint8)
    n[m] = np.clip((x[m] - vmin) / (vmax - vmin + 1e-9) * 255, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(cv2.applyColorMap(n, cmap), cv2.COLOR_BGR2RGB)
    out[~m] = unknown
    return out


def upscale(img: np.ndarray, scale: int) -> np.ndarray:
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

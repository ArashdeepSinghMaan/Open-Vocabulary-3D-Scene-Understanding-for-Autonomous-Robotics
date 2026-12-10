"""DINOv2 dense patch-feature extraction.

Wraps the official ``facebookresearch/dinov2`` torch.hub models and exposes
patch-level features (optionally from several intermediate transformer layers)
as a spatial grid ``(B, H/14, W/14, C)``.

Weights are fetched by torch.hub from dl.fbaipublicfiles.com on first use.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_VARIANTS = {
    "vits14": ("dinov2_vits14", 384),
    "vitb14": ("dinov2_vitb14", 768),
    "vitl14": ("dinov2_vitl14", 1024),
    "vitg14": ("dinov2_vitg14", 1536),
    "vits14_reg": ("dinov2_vits14_reg", 384),
    "vitb14_reg": ("dinov2_vitb14_reg", 768),
}


@dataclass
class DinoFeatures:
    patch_tokens: torch.Tensor  # (B, h, w, C)
    cls_token: torch.Tensor  # (B, C)
    layers: dict[int, torch.Tensor]  # layer index -> (B, h, w, C)
    patch_size: int = 14


class DINOv2FeatureExtractor:
    def __init__(self, variant: str = "vits14", device: str | None = None,
                 dtype: torch.dtype = torch.float32, model: torch.nn.Module | None = None):
        if variant not in _VARIANTS:
            raise ValueError(f"unknown DINOv2 variant {variant}; choose from {list(_VARIANTS)}")
        self.variant = variant
        self.embed_dim = _VARIANTS[variant][1]
        self.patch_size = 14
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.model = model if model is not None else torch.hub.load(
            "facebookresearch/dinov2", _VARIANTS[variant][0])
        self.model.eval().to(self.device, dtype)

    # ------------------------------------------------------------------ utils
    def preprocess(self, image: np.ndarray, short_side: int | None = 448) -> torch.Tensor:
        """uint8 HxWx3 RGB -> normalised (1,3,H',W') with H',W' multiples of 14."""
        t = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255.0
        h, w = t.shape[1:]
        if short_side is not None:
            s = short_side / min(h, w)
            h, w = int(round(h * s)), int(round(w * s))
        h, w = max(14, h // 14 * 14), max(14, w // 14 * 14)
        t = F.interpolate(t[None], size=(h, w), mode="bilinear", align_corners=False)
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        return ((t - mean) / std).to(self.device, self.dtype)

    @torch.inference_mode()
    def extract(self, image: np.ndarray | torch.Tensor, layers: Sequence[int] = (),
                short_side: int | None = 448) -> DinoFeatures:
        x = self.preprocess(image, short_side) if isinstance(image, np.ndarray) else image
        b, _, h, w = x.shape
        gh, gw = h // self.patch_size, w // self.patch_size
        out = self.model.forward_features(x)
        patch = out["x_norm_patchtokens"].reshape(b, gh, gw, -1)
        cls = out["x_norm_clstoken"]
        inter = {}
        if layers:
            feats = self.model.get_intermediate_layers(x, n=list(layers), reshape=False, norm=True)
            inter = {l: f.reshape(b, gh, gw, -1) for l, f in zip(layers, feats)}
        return DinoFeatures(patch.float(), cls.float(), {k: v.float() for k, v in inter.items()})

    @staticmethod
    def l2_normalize(f: torch.Tensor) -> torch.Tensor:
        return F.normalize(f, dim=-1)

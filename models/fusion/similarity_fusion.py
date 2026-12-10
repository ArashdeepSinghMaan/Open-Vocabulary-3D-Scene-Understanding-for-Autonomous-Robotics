"""Similarity-guided fusion: DINOv2 affinities propagate CLIP semantics.

DINOv2 patch similarities are spatially sharp and follow object/terrain
boundaries; dense CLIP features are language-aligned but blurry. We build a
(locally restricted) affinity matrix from projected DINO features and use it to
re-aggregate the upsampled CLIP features:

    A_ij = softmax_j( cos(Z_D,i , Z_D,j) / tau )      (j within radius r of i)
    Z_F  = A @ up(F_C) W_C + beta * F_D W_R

With ``learnable=False`` and beta=0 the module is training-free.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .projection import FusionBase, resample_tokens


def local_mask(h: int, w: int, radius: float, device=None) -> torch.Tensor:
    """Boolean (h*w, h*w) mask that is True where tokens are within ``radius`` grid cells."""
    ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    p = torch.stack([ys.flatten(), xs.flatten()], 1).float()
    return torch.cdist(p, p) <= radius


class SimilarityFusion(FusionBase):
    name = "similarity_fusion"

    def __init__(self, d_dino, d_clip, d_text, d_model=128, tau: float = 0.1, radius: float = 6.0,
                 learnable: bool = True, residual: bool = True, iterations: int = 1):
        super().__init__(d_dino, d_clip, d_text, d_model)
        self.radius, self.iterations = radius, iterations
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau)), requires_grad=learnable)
        self.key = nn.Sequential(nn.LayerNorm(d_dino), nn.Linear(d_dino, d_model)) if learnable else nn.LayerNorm(d_dino, elementwise_affine=False)
        self.w_c = nn.Linear(d_clip, d_text)
        if d_clip == d_text:
            nn.init.eye_(self.w_c.weight); nn.init.zeros_(self.w_c.bias)
        self.w_c.requires_grad_(learnable)
        self.residual = nn.Sequential(nn.LayerNorm(d_dino), nn.Linear(d_dino, d_text)) if (residual and learnable) else None
        if self.residual is not None:
            nn.init.zeros_(self.residual[1].weight); nn.init.zeros_(self.residual[1].bias)
        self._mask_cache: dict = {}

    def affinity(self, f_d: torch.Tensor, hw_d) -> torch.Tensor:
        k = F.normalize(self.key(f_d), dim=-1)
        s = k @ k.transpose(1, 2) / self.log_tau.exp()
        key = (tuple(hw_d), f_d.device)
        if key not in self._mask_cache:
            self._mask_cache[key] = local_mask(*hw_d, self.radius, f_d.device)
        s = s.masked_fill(~self._mask_cache[key], float("-inf"))
        return s.softmax(-1)

    def embed(self, f_d, f_c, hw_d, hw_c):
        a = self.affinity(f_d, hw_d)
        z = self.w_c(resample_tokens(f_c, hw_c, hw_d))
        for _ in range(self.iterations):
            z = a @ z
        if self.residual is not None:
            z = F.normalize(z, dim=-1) + self.residual(f_d)
        return z

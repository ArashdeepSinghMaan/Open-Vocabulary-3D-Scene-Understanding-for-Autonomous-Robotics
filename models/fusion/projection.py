"""Feature-fusion building blocks: shared projections, baselines and linear fusion.

Conventions used by every fusion module
---------------------------------------
f_d : (B, Nd, Dd)  dense visual tokens (DINOv2) on a grid (hd, wd)
f_c : (B, Nc, Dc)  language-aligned tokens (dense CLIP) on a coarser grid (hc, wc)
returns (B, Nd, Dt) embeddings in the *text-embedding space*, so open-vocabulary
classification is a cosine similarity against prompt embeddings.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def resample_tokens(f: torch.Tensor, src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> torch.Tensor:
    """Bilinearly resample a token grid (B, h*w, D) -> (B, H*W, D)."""
    if tuple(src_hw) == tuple(dst_hw):
        return f
    b, _, d = f.shape
    g = f.transpose(1, 2).reshape(b, d, *src_hw)
    g = F.interpolate(g, size=dst_hw, mode="bilinear", align_corners=False)
    return g.flatten(2).transpose(1, 2)


def sincos_pos_embed_2d(h: int, w: int, dim: int, device=None) -> torch.Tensor:
    """Fixed 2-D sin-cos positional embedding in normalised [0,1] coords -> (h*w, dim).

    Normalised coordinates let grids of different resolution (DINO vs CLIP)
    share one coordinate frame, which is what cross-attention needs for locality.
    """
    assert dim % 4 == 0
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    q = dim // 4
    freq = 2.0 ** torch.arange(q, device=device, dtype=torch.float32) * math.pi
    def enc(c):
        a = c.reshape(-1, 1) * freq
        return torch.cat([a.sin(), a.cos()], 1)
    return torch.cat([enc(yy), enc(xx)], 1)


class TextSpaceHead(nn.Module):
    """Cosine-similarity classifier against (frozen) prompt embeddings with learnable temperature."""

    def __init__(self, init_temperature: float = 0.07):
        super().__init__()
        self.log_inv_t = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature)))

    def forward(self, z: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        return (F.normalize(z, dim=-1) @ F.normalize(text_emb, dim=-1).T) * self.log_inv_t.exp().clamp(max=100)


class FusionBase(nn.Module):
    name = "base"

    def __init__(self, d_dino: int, d_clip: int, d_text: int, d_model: int = 128):
        super().__init__()
        self.d_dino, self.d_clip, self.d_text, self.d_model = d_dino, d_clip, d_text, d_model
        self.head = TextSpaceHead()

    def embed(self, f_d, f_c, hw_d, hw_c):  # pragma: no cover - abstract
        raise NotImplementedError

    def forward(self, f_d, f_c, hw_d, hw_c, text_emb):
        return self.head(self.embed(f_d, f_c, hw_d, hw_c), text_emb)


class DinoOnly(FusionBase):
    """Linear probe from DINOv2 tokens into text space (needs labels, no language prior)."""
    name = "dinov2_only"

    def __init__(self, d_dino, d_clip, d_text, d_model=128):
        super().__init__(d_dino, d_clip, d_text, d_model)
        self.proj = nn.Sequential(nn.LayerNorm(d_dino), nn.Linear(d_dino, d_text))

    def embed(self, f_d, f_c, hw_d, hw_c):
        return self.proj(f_d)


class ClipOnly(FusionBase):
    """Dense CLIP tokens upsampled to the DINO grid. ``learn_proj=False`` is pure zero-shot."""
    name = "clip_only"

    def __init__(self, d_dino, d_clip, d_text, d_model=128, learn_proj: bool = False):
        super().__init__(d_dino, d_clip, d_text, d_model)
        assert learn_proj or d_clip == d_text
        self.proj = nn.Linear(d_clip, d_text) if learn_proj else nn.Identity()

    def embed(self, f_d, f_c, hw_d, hw_c):
        return self.proj(resample_tokens(f_c, hw_c, hw_d))


class LinearFusion(FusionBase):
    """Z_F = alpha * F_D W_D + (1 - alpha) * up(F_C) W_C, alpha = sigmoid(learnable)."""
    name = "linear_fusion"

    def __init__(self, d_dino, d_clip, d_text, d_model=128, alpha_init: float = 0.5, learn_alpha: bool = True):
        super().__init__(d_dino, d_clip, d_text, d_model)
        self.w_d = nn.Sequential(nn.LayerNorm(d_dino), nn.Linear(d_dino, d_text))
        self.w_c = nn.Linear(d_clip, d_text)
        if d_clip == d_text:  # start from the identity so the language prior is preserved
            nn.init.eye_(self.w_c.weight); nn.init.zeros_(self.w_c.bias)
        logit = math.log(alpha_init / (1 - alpha_init))
        self.alpha_logit = nn.Parameter(torch.tensor(logit), requires_grad=learn_alpha)

    @property
    def alpha(self) -> float:
        return torch.sigmoid(self.alpha_logit).item()

    def embed(self, f_d, f_c, hw_d, hw_c):
        a = torch.sigmoid(self.alpha_logit)
        z_d = self.w_d(f_d)
        z_c = self.w_c(resample_tokens(f_c, hw_c, hw_d))
        return a * F.normalize(z_d, dim=-1) + (1 - a) * F.normalize(z_c, dim=-1)

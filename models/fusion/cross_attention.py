"""Cross-attention fusion: DINOv2 tokens query language-aligned CLIP tokens.

    Q = Z_D W_Q,  K = Z_C W_K,  V = Z_C W_V,  Attn = softmax(Q K^T / sqrt(d_k)) V

Both token sets receive 2-D sin-cos positional embeddings in a shared normalised
coordinate frame so queries can attend to the CLIP tokens at the same location.
``n_self_layers > 0`` appends a lightweight transformer encoder over the fused
tokens (the "lightweight transformer encoder" variant).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .projection import FusionBase, sincos_pos_embed_2d


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        self.norm_q, self.norm_kv = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, int(d_model * mlp_ratio)), nn.GELU(),
                                nn.Linear(int(d_model * mlp_ratio), d_model))
        self.last_attn: torch.Tensor | None = None

    def forward(self, q, kv, q_pos, kv_pos):
        qn, kvn = self.norm_q(q), self.norm_kv(kv)
        out, w = self.attn(qn + q_pos, kvn + kv_pos, kvn, need_weights=True, average_attn_weights=True)
        self.last_attn = w
        x = q + out
        return x + self.ff(self.norm_ff(x))


class CrossAttentionFusion(FusionBase):
    name = "cross_attention"

    def __init__(self, d_dino, d_clip, d_text, d_model=128, n_heads=4, n_layers=1, n_self_layers=0,
                 clip_skip: bool = True):
        super().__init__(d_dino, d_clip, d_text, d_model)
        self.in_d = nn.Sequential(nn.LayerNorm(d_dino), nn.Linear(d_dino, d_model))
        self.in_c = nn.Sequential(nn.LayerNorm(d_clip), nn.Linear(d_clip, d_model))
        self.blocks = nn.ModuleList([CrossAttentionBlock(d_model, n_heads) for _ in range(n_layers)])
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, n_heads, d_model * 2, dropout=0.0, batch_first=True,
                                       norm_first=True, activation="gelu"),
            n_self_layers) if n_self_layers > 0 else None
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_text))
        self.clip_skip = clip_skip
        if n_self_layers:
            self.name = f"cross_attention+enc{n_self_layers}"

    def embed(self, f_d, f_c, hw_d, hw_c):
        pd = sincos_pos_embed_2d(*hw_d, self.d_model, f_d.device)[None]
        pc = sincos_pos_embed_2d(*hw_c, self.d_model, f_d.device)[None]
        x, kv = self.in_d(f_d), self.in_c(f_c)
        for blk in self.blocks:
            x = blk(x, kv, pd, pc)
        if self.encoder is not None:
            x = self.encoder(x + pd)
        z = self.out(x)
        if self.clip_skip and self.d_clip == self.d_text:
            # attention-weighted language prior: keep zero-shot text alignment as a skip path
            z = F.normalize(z, dim=-1) + self.blocks[-1].last_attn @ F.normalize(f_c, dim=-1)
        return z

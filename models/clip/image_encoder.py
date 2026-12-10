"""CLIP image encoder: global embeddings and *dense* language-aligned patch embeddings.

Dense features use the MaskCLIP trick (Zhou et al., ECCV 2022): in the last
transformer block the query-key attention is replaced by the value path, so each
patch token is mapped into the joint image-text space without retraining. The
result is spatially coarse (patch 16/32) but language-aligned, which is exactly
the complement to DINOv2's fine but non-linguistic features.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class CLIPImageEncoder:
    def __init__(self, model, device: str = "cpu"):
        self.model = model.eval().to(device)
        self.device = device
        self.visual = model.visual
        self.patch_size = self.visual.conv1.kernel_size[0]

    @classmethod
    def from_pretrained(cls, name: str = "ViT-B/16", device: str = "cpu"):
        import clip
        model, _ = clip.load(name, device=device)
        return cls(model.float(), device)

    def preprocess(self, image: np.ndarray, size: tuple[int, int] | None = None) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()[None] / 255.0
        if size is None:
            h, w = image.shape[:2]
            size = (h // self.patch_size * self.patch_size, w // self.patch_size * self.patch_size)
        t = F.interpolate(t, size=size, mode="bicubic", align_corners=False).clamp(0, 1)
        m = torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
        s = torch.tensor(CLIP_STD).view(1, 3, 1, 1)
        return ((t - m) / s).to(self.device)

    @torch.inference_mode()
    def encode_global(self, image: np.ndarray) -> torch.Tensor:
        x = self.preprocess(image, (224, 224))
        return F.normalize(self.model.encode_image(x).float(), dim=-1)

    def _pos_embed(self, gh: int, gw: int) -> torch.Tensor:
        pe = self.visual.positional_embedding
        cls_pe, grid_pe = pe[:1], pe[1:]
        n = int(grid_pe.shape[0] ** 0.5)
        grid_pe = grid_pe.reshape(1, n, n, -1).permute(0, 3, 1, 2)
        grid_pe = F.interpolate(grid_pe, size=(gh, gw), mode="bicubic", align_corners=False)
        return torch.cat([cls_pe, grid_pe.permute(0, 2, 3, 1).reshape(gh * gw, -1)], 0)

    @torch.inference_mode()
    def encode_dense(self, image: np.ndarray, size: tuple[int, int] | None = None) -> torch.Tensor:
        """Returns L2-normalised (gh, gw, D) patch embeddings in CLIP's joint space."""
        v = self.visual
        x = self.preprocess(image, size)
        x = v.conv1(x)
        gh, gw = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        cls = v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], 1) + self._pos_embed(gh, gw).to(x.dtype)
        x = v.ln_pre(x).permute(1, 0, 2)  # LND
        blocks = v.transformer.resblocks
        for blk in blocks[:-1]:
            x = blk(x)
        last = blocks[-1]
        y = last.ln_1(x)
        # value path only (MaskCLIP): v = W_v y, out = W_o v
        w_qkv, b_qkv = last.attn.in_proj_weight, last.attn.in_proj_bias
        d = y.shape[-1]
        val = F.linear(y, w_qkv[2 * d:], b_qkv[2 * d:])
        val = last.attn.out_proj(val)
        x = x + val
        x = x + last.mlp(last.ln_2(x))
        x = v.ln_post(x.permute(1, 0, 2))[:, 1:]
        x = x @ v.proj
        return F.normalize(x.float(), dim=-1).reshape(gh, gw, -1)

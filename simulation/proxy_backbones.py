"""CPU surrogate backbones used ONLY when the real foundation models are unavailable.

They reproduce the *structural* properties that matter for the fusion study,
not the capability of the real models:

* ``DenseAppearanceProxy`` (stands in for DINOv2): patch-14 grid of rich,
  spatially precise appearance descriptors (colour, multi-scale texture,
  Hessian/Gabor-like energies, local context). Not language-aligned.
* ``CoarseLanguageProxy`` (stands in for dense CLIP): a small CNN with output
  stride 28 (vs. 14) whose features are trained *contrastively against text
  embeddings* on a disjoint pre-training set of worlds - language-aligned and
  zero-shot capable, but spatially coarse.
* ``BagOfWordsTextEncoder`` (stands in for the CLIP text tower): prompt
  embedding = normalised mean of fixed random word vectors, so prompts that
  share words have correlated embeddings.

The real-model drop-in replacements are in models/dinov2, models/clip.
"""
from __future__ import annotations

import re

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STOP = {"a", "an", "the", "of", "or", "and", "on", "with"}


class BagOfWordsTextEncoder:
    def __init__(self, dim: int = 64, seed: int = 1234):
        self.dim, self.seed = dim, seed
        self._cache: dict[str, np.ndarray] = {}

    def word(self, w: str) -> np.ndarray:
        if w not in self._cache:
            # stable (non-salted) hash so embeddings are identical across runs
            h = int.from_bytes(w.encode(), "little") % (2 ** 31) ^ self.seed
            self._cache[w] = np.random.default_rng(h).standard_normal(self.dim)
        return self._cache[w]

    def encode(self, prompts) -> torch.Tensor:
        out = []
        for p in prompts:
            words = [w for w in re.findall(r"[a-z]+", p.lower()) if w not in STOP]
            v = np.mean([self.word(w) for w in words], 0)
            out.append(v / np.linalg.norm(v))
        return torch.tensor(np.stack(out), dtype=torch.float32)


class DenseAppearanceProxy:
    patch = 14

    def __init__(self):
        self.mean = None
        self.std = None

    def pixel_bank(self, rgb: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
        L = lab[..., 0]
        chans = [lab[..., 0], lab[..., 1], lab[..., 2]]
        for s in (1.0, 2.0):
            g = cv2.GaussianBlur(L, (0, 0), s)
            gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
            chans.append(np.hypot(gx, gy))
        for s in (1.0, 2.0, 4.0):
            g = cv2.GaussianBlur(L, (0, 0), s)
            chans += [np.abs(cv2.Sobel(g, cv2.CV_32F, 2, 0)) * s, np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 2)) * s,
                      np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 1)) * s]
        for k in (3, 7):
            m = cv2.blur(L, (k, k))
            chans.append(np.sqrt(np.maximum(cv2.blur(L * L, (k, k)) - m * m, 0)))
        return np.stack(chans, -1)

    def raw(self, rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        h, w = rgb.shape[:2]
        gh, gw = h // self.patch, w // self.patch
        b = self.pixel_bank(rgb[: gh * self.patch, : gw * self.patch])
        c = b.shape[-1]
        p = b.reshape(gh, self.patch, gw, self.patch, c)
        mu = p.mean((1, 3))
        sd = p.std((1, 3))
        ctx = cv2.blur(mu, (3, 3))
        ctx2 = cv2.blur(mu, (7, 7))
        f = np.concatenate([mu, sd, ctx, ctx2], -1)
        return f.reshape(gh * gw, -1), (gh, gw)

    def fit(self, frames):
        X = np.concatenate([self.raw(f)[0] for f in frames])
        self.mean, self.std = X.mean(0), X.std(0) + 1e-6

    def __call__(self, rgb: np.ndarray):
        f, hw = self.raw(rgb)
        f = (f - self.mean) / self.std
        return torch.tensor(f, dtype=torch.float32)[None], hw


class _CoarseCNN(nn.Module):
    def __init__(self, d_out: int = 64, width: int = 40):
        super().__init__()
        def blk(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.BatchNorm2d(o), nn.GELU())
        # input at half resolution, network stride 4, then adaptive pooling to a stride-28 (full-res) grid
        self.net = nn.Sequential(blk(3, width, 2), blk(width, width, 1), blk(width, width * 2, 2),
                                 blk(width * 2, width * 2, 1), blk(width * 2, width * 2, 1))
        self.head = nn.Sequential(nn.Conv2d(width * 2, width * 2, 1), nn.GELU(), nn.Conv2d(width * 2, d_out, 1))

    def forward(self, x):
        gh, gw = x.shape[-2] // 14, x.shape[-1] // 14  # half-res input -> 28 px full-res cells
        return F.normalize(self.head(F.adaptive_avg_pool2d(self.net(x), (gh, gw))), dim=1)


class CoarseLanguageProxy:
    """Output stride 28 px at full resolution (input is half resolution, network stride 14)."""
    stride = 28

    def __init__(self, d_text: int = 64, seed: int = 0):
        torch.manual_seed(seed)
        self.model = _CoarseCNN(d_text)
        self.log_scale = nn.Parameter(torch.tensor(np.log(20.0), dtype=torch.float32))

    @staticmethod
    def _prep(rgb_batch: np.ndarray) -> torch.Tensor:
        x = torch.tensor(rgb_batch, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        x = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False, antialias=True)
        return (x - 0.45) / 0.25

    @staticmethod
    def region_targets(labels: np.ndarray, k: int, stride: int) -> np.ndarray:
        """Soft class distribution per stride x stride cell (sky ignored). Rows with no ground -> zeros."""
        n, h, w = labels.shape
        gh, gw = h // stride, w // stride
        lab = labels[:, : gh * stride, : gw * stride]
        oh = np.zeros((n, gh * stride, gw * stride, k), np.float32)
        m = lab >= 0
        oh[m, lab[m]] = 1
        t = oh.reshape(n, gh, stride, gw, stride, k).sum((2, 4))
        s = t.sum(-1, keepdims=True)
        return np.divide(t, s, out=np.zeros_like(t), where=s > stride * stride * 0.3)

    def train(self, rgbs: np.ndarray, labels: np.ndarray, text_emb: torch.Tensor, epochs: int = 15,
              batch: int = 16, lr: float = 3e-3, log=print):
        k = text_emb.shape[0]
        tgt = torch.tensor(self.region_targets(labels, k, self.stride))
        params = list(self.model.parameters()) + [self.log_scale]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * int(np.ceil(len(rgbs) / batch)))
        self.model.train()
        g = torch.Generator().manual_seed(0)
        for ep in range(epochs):
            perm = torch.randperm(len(rgbs), generator=g)
            tot = 0.0
            for i in range(0, len(rgbs), batch):
                idx = perm[i:i + batch].numpy()
                x = self._prep(rgbs[idx])
                if torch.rand(1, generator=g) < 0.5:  # horizontal flip augmentation
                    x = x.flip(-1); t = tgt[idx].flip(2)
                else:
                    t = tgt[idx]
                z = self.model(x).permute(0, 2, 3, 1)  # (B,gh,gw,D)
                logits = (z @ text_emb.T) * self.log_scale.exp()
                valid = t.sum(-1) > 0
                loss = -(t[valid] * logits[valid].log_softmax(-1)).sum(-1).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                tot += loss.item() * len(idx)
            log(f"  [clip-proxy] epoch {ep + 1}/{epochs} loss {tot / len(rgbs):.3f}")
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray):
        z = self.model(self._prep(rgb[None]))[0].permute(1, 2, 0)
        gh, gw = z.shape[:2]
        return z.reshape(1, gh * gw, -1), (gh, gw)

    def state_dict(self):
        return {"model": self.model.state_dict(), "log_scale": self.log_scale.data}

    def load_state_dict(self, d):
        self.model.load_state_dict(d["model"]); self.log_scale.data = d["log_scale"]; self.model.eval()

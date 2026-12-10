"""Per-pixel confidence from class distributions + calibration utilities."""
from __future__ import annotations

import numpy as np
import torch


def entropy_confidence(probs: np.ndarray) -> np.ndarray:
    """1 - H(p)/log K  in [0,1]."""
    k = probs.shape[-1]
    p = np.clip(probs, 1e-12, 1)
    return 1 - (-(p * np.log(p)).sum(-1)) / np.log(k)


def margin_confidence(probs: np.ndarray) -> np.ndarray:
    s = np.sort(probs, -1)
    return s[..., -1] - s[..., -2]


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(-1).reshape(-1)
    pred = probs.argmax(-1).reshape(-1)
    acc = (pred == labels.reshape(-1)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def fit_temperature(logits: np.ndarray, labels: np.ndarray, iters: int = 200) -> float:
    """Post-hoc temperature scaling on held-out logits (N,K)."""
    lg = torch.tensor(logits.reshape(-1, logits.shape[-1]), dtype=torch.float32)
    y = torch.tensor(labels.reshape(-1), dtype=torch.long)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lg / log_t.exp(), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.exp())

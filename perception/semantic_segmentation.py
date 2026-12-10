"""Dense open-vocabulary terrain segmentation from fused patch embeddings,
optionally refined with Grounding DINO + SAM 2 instance masks."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def patch_logits_to_pixels(logits: torch.Tensor, grid_hw: tuple[int, int], out_hw: tuple[int, int]) -> torch.Tensor:
    """(B, h*w, K) patch logits -> (B, K, H, W) bilinearly upsampled logits."""
    b, _, k = logits.shape
    g = logits.transpose(1, 2).reshape(b, k, *grid_hw)
    return F.interpolate(g, size=out_hw, mode="bilinear", align_corners=False)


def dense_probs(logits_px: torch.Tensor) -> np.ndarray:
    """(1,K,H,W) logits -> (H,W,K) float32 probabilities."""
    return logits_px[0].softmax(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)


def refine_with_masks(probs: np.ndarray, masks: np.ndarray, mask_class: np.ndarray, mask_score: np.ndarray,
                      weight: float = 0.7) -> np.ndarray:
    """Blend SAM 2 instance masks (labelled by Grounding DINO prompt ids) into dense probabilities.

    Inside each mask the class distribution becomes
        (1 - w s) p + w s onehot(k)
    where s is the detection x mask score. Highest-scoring masks are applied last.
    """
    out = probs.copy()
    k = probs.shape[-1]
    for i in np.argsort(mask_score):
        if mask_class[i] < 0:
            continue
        a = weight * float(mask_score[i])
        m = masks[i]
        out[m] *= (1 - a)
        out[m, mask_class[i]] += a
    return out / out.sum(-1, keepdims=True)


def segmentation_metrics(pred: np.ndarray, gt: np.ndarray, k: int, ignore: int = -1) -> dict:
    """mIoU, Dice, pixel accuracy, macro-F1 (computed from the confusion matrix)."""
    m = gt != ignore
    cm = np.bincount(gt[m] * k + pred[m], minlength=k * k).reshape(k, k).astype(float)
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    present = cm.sum(1) > 0
    iou = tp / np.maximum(tp + fp + fn, 1)
    dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return {"mIoU": float(iou[present].mean()), "dice": float(dice[present].mean()),
            "pixel_acc": float(tp.sum() / max(cm.sum(), 1)), "macro_f1": float(dice[present].mean()),
            "per_class_iou": iou.tolist(), "confusion": cm}

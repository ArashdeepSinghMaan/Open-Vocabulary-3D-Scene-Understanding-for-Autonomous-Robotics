"""Image-text similarity utilities shared by the CLIP branch and the fusion heads."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a: (..., D), b: (K, D) -> (..., K) cosine similarities."""
    return F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T


def zero_shot_logits(features: torch.Tensor, text_embeddings: torch.Tensor,
                     temperature: float = 0.01) -> torch.Tensor:
    """Temperature-scaled similarity logits (CLIP uses logit_scale = 1/T = 100)."""
    return cosine_similarity(features, text_embeddings) / temperature


def zero_shot_classify(features: torch.Tensor, text_embeddings: torch.Tensor,
                       temperature: float = 0.01) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (labels, probabilities) for every feature vector."""
    p = zero_shot_logits(features, text_embeddings, temperature).softmax(-1)
    return p.argmax(-1), p


def retrieval_accuracy(image_emb: torch.Tensor, text_emb: torch.Tensor, labels: torch.Tensor, k: int = 1) -> float:
    """Top-k accuracy of retrieving the correct text prompt for each image/region embedding."""
    s = cosine_similarity(image_emb, text_emb)
    topk = s.topk(k, dim=-1).indices
    return (topk == labels[:, None]).any(-1).float().mean().item()

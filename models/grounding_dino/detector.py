"""Text-conditioned open-vocabulary detection with Grounding DINO.

Uses the official ``IDEA-Research/GroundingDINO`` inference API. Prompts are
joined into a single caption ("a water puddle . loose rubble . ...") and each
returned phrase is mapped back to the prompt index it best matches.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch


@dataclass
class Detections:
    boxes_xyxy: np.ndarray  # (N,4) pixel coordinates
    scores: np.ndarray  # (N,)
    labels: list[str] = field(default_factory=list)
    prompt_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, int))

    def __len__(self):
        return len(self.scores)


def match_phrase(phrase: str, prompts: Sequence[str]) -> int:
    """Map a Grounding DINO phrase to the prompt with greatest word overlap (-1 if none)."""
    words = set(phrase.lower().split())
    best, best_i = 0.0, -1
    for i, p in enumerate(prompts):
        pw = set(p.lower().replace("a ", " ").split())
        ov = len(words & pw) / max(1, len(pw))
        if ov > best:
            best, best_i = ov, i
    return best_i


def cxcywh_norm_to_xyxy(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    b = boxes.copy().astype(np.float32)
    out = np.empty_like(b)
    out[:, 0] = (b[:, 0] - b[:, 2] / 2) * w
    out[:, 1] = (b[:, 1] - b[:, 3] / 2) * h
    out[:, 2] = (b[:, 0] + b[:, 2] / 2) * w
    out[:, 3] = (b[:, 1] + b[:, 3] / 2) * h
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5) -> np.ndarray:
    order = scores.argsort()[::-1]
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][iou < iou_thr]
    return np.array(keep, dtype=int)


class GroundingDINODetector:
    def __init__(self, config_path: str, checkpoint_path: str, device: str | None = None,
                 box_threshold: float = 0.30, text_threshold: float = 0.25):
        from groundingdino.util.inference import load_model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_model(config_path, checkpoint_path, device=self.device)
        self.box_threshold, self.text_threshold = box_threshold, text_threshold

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        import groundingdino.datasets.transforms as T
        from PIL import Image
        tf = T.Compose([T.RandomResize([800], max_size=1333), T.ToTensor(),
                        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        t, _ = tf(Image.fromarray(image), None)
        return t

    @torch.inference_mode()
    def detect(self, image: np.ndarray, prompts: Sequence[str], nms_iou: float = 0.5) -> Detections:
        from groundingdino.util.inference import predict
        caption = " . ".join(p.strip().rstrip(".") for p in prompts) + " ."
        boxes, logits, phrases = predict(self.model, self._to_tensor(image), caption,
                                         self.box_threshold, self.text_threshold, device=self.device)
        h, w = image.shape[:2]
        xyxy = cxcywh_norm_to_xyxy(boxes.cpu().numpy(), w, h)
        scores = logits.cpu().numpy()
        if len(scores):
            k = nms(xyxy, scores, nms_iou)
            xyxy, scores, phrases = xyxy[k], scores[k], [phrases[i] for i in k]
        ids = np.array([match_phrase(p, prompts) for p in phrases], dtype=int)
        return Detections(xyxy, scores, list(phrases), ids)

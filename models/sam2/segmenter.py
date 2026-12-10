"""Promptable segmentation with SAM 2 (image + video propagation)."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import torch


class SAM2Segmenter:
    def __init__(self, model_cfg: str = "configs/sam2.1/sam2.1_hiera_s.yaml",
                 checkpoint: str = "checkpoints/sam2.1_hiera_small.pt", device: str | None = None):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_cfg, self.checkpoint = model_cfg, checkpoint
        self.predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint, device=self.device))

    @torch.inference_mode()
    def segment_boxes(self, image: np.ndarray, boxes_xyxy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (masks (N,H,W) bool, scores (N,)) for each box prompt."""
        if len(boxes_xyxy) == 0:
            return np.zeros((0, *image.shape[:2]), bool), np.zeros(0)
        self.predictor.set_image(image)
        masks, scores, _ = self.predictor.predict(point_coords=None, point_labels=None,
                                                  box=boxes_xyxy, multimask_output=False)
        if masks.ndim == 4:  # (N,1,H,W)
            masks, scores = masks[:, 0], scores[:, 0]
        return masks.astype(bool), np.asarray(scores).reshape(-1)

    @torch.inference_mode()
    def segment_points(self, image: np.ndarray, points: np.ndarray, labels: np.ndarray):
        self.predictor.set_image(image)
        masks, scores, _ = self.predictor.predict(point_coords=points, point_labels=labels, multimask_output=True)
        i = int(np.argmax(scores))
        return masks[i].astype(bool), float(scores[i])

    def propagate_video(self, frames_dir: str, first_frame_boxes: np.ndarray) -> Iterable[tuple[int, np.ndarray]]:
        """Track box-prompted objects through a JPEG frame folder. Yields (frame_idx, masks (N,H,W))."""
        from sam2.build_sam import build_sam2_video_predictor
        vp = build_sam2_video_predictor(self.model_cfg, self.checkpoint, device=self.device)
        with torch.inference_mode():
            state = vp.init_state(video_path=frames_dir)
            for obj_id, box in enumerate(first_frame_boxes):
                vp.add_new_points_or_box(state, frame_idx=0, obj_id=obj_id, box=box)
            for fidx, _, logits in vp.propagate_in_video(state):
                yield fidx, (logits[:, 0] > 0).cpu().numpy()

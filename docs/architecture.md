# Architecture

```
RGB ──► DINOv2 (patch 14, dense, fine)  ─┐
    └─► dense CLIP (MaskCLIP value path) ─┼─► fusion head ─► cosine vs. prompt embeddings ─► dense class probs
         (language-aligned, coarser)      │      (models/fusion)                                   │
prompts ─► CLIP text encoder ─────────────┘                                                          │
RGB ──► Grounding DINO (prompts) ─► boxes ─► SAM 2 ─► masks ─► refine_with_masks ◄──────────────────┘
                                                                         │
depth + K ─► back-projection (geometry/depth_projection) ─► T_map_cam (TF2) ─► SemanticGridMap (mapping/)
                                                                                     │ elevation, z_min/z_max,
                                                                                     │ class evidence (temporal fusion)
                                                                                     ▼
                                                     TraversabilityEstimator: geometric ⊕ semantic cost
                                                                                     ▼
                                                     nav_msgs/OccupancyGrid ─► Nav2 StaticLayer
```

## Module map

| Spec component | Code |
|---|---|
| DINOv2 dense features | `models/dinov2/feature_extractor.py` (`DINOv2FeatureExtractor.extract`, intermediate layers) |
| Feature PCA / similarity maps | `models/dinov2/feature_visualizer.py` |
| CLIP image (global + dense) | `models/clip/image_encoder.py` (`encode_dense` = MaskCLIP value path, pos-emb interpolation) |
| CLIP text + prompt ensembling | `models/clip/text_encoder.py` |
| Zero-shot / temperature similarity | `models/clip/similarity.py` |
| Grounding DINO | `models/grounding_dino/detector.py` (caption building, phrase->prompt matching, NMS) |
| SAM 2 image + video | `models/sam2/segmenter.py` |
| Fusion: linear / similarity / cross-attention / encoder | `models/fusion/*.py` |
| Pipeline orchestration | `perception/image_pipeline.py` |
| Vocabulary + cost priors | `perception/open_vocabulary.py`, `configs/terrain_vocabulary.yaml` |
| Confidence, ECE, temperature scaling | `perception/confidence_estimation.py` |
| Camera model, SE(3), back-projection | `geometry/*.py` |
| Semantic elevation grid + temporal fusion | `mapping/semantic_mapping.py`, `mapping/temporal_fusion.py` |
| Traversability + Nav2 conversion | `mapping/traversability.py` |
| ROS 2 nodes | `ros2_ws/src/*` |
| Synthetic RGB-D benchmark + proxy backbones | `simulation/*` |

## Fusion heads (all map into the text-embedding space)

* **Linear**: `Z = a·norm(F_D W_D) + (1-a)·norm(up(F_C) W_C)`, `a = sigmoid(learned)`.
* **Similarity (affinity propagation)**: `A = softmax_local(cos(Z_D,i, Z_D,j)/tau)` within a radius,
  `Z = A·up(F_C)W_C + residual(F_D)` (residual zero-initialised). Training-free when frozen.
* **Cross-attention**: `Q = Z_D W_Q`, `K,V = Z_C W_{K,V}`, shared normalised 2-D sin-cos positions,
  FFN, plus an attention-weighted CLIP skip path; optional transformer encoder on top.

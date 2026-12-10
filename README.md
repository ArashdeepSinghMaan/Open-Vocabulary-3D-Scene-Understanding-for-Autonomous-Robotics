# Open-Vocabulary 3D Scene Understanding for Autonomous Robotics
### A Vision Foundation Model-Based Perception Framework for Semantic-Geometric Understanding and Traversability-Aware Navigation

<p align="center">

**DINOv2 · CLIP · Grounding DINO · SAM 2 · Transformers · 3D Vision · ROS 2**

</p>

---

> **Status (Dec 2026):** the full framework is implemented and every experiment that can run without the
> foundation-model weights has been run. Results are in **[RESULTS.md](RESULTS.md)**. Those numbers use a
> procedural RGB-D terrain simulator and *proxy* backbones, because the model-weight hosts were unreachable from
> the build machine. The real DINOv2 / CLIP / Grounding DINO / SAM 2 wrappers are implemented and are drop-in replacements.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests                     # 19 unit tests (geometry, mapping, fusion, detector utils)
python scripts/benchmark.py                # regenerate every result in results/ (~30 min, CPU, no downloads)
python scripts/run_inference.py --backend proxy --synthetic-seed 50   # one synthetic frame -> labels + .ply

# real foundation models (GPU + internet)
python scripts/download_models.py --all
python scripts/run_inference.py --backend foundation --rgb img.png --depth depth.png \
       --fx 615 --fy 615 --cx 320 --cy 240 --detect
```

## Results at a glance (proxy backbones, synthetic held-out worlds; see RESULTS.md)

| Question | Result |
|---|---|
| Does DINOv2 + CLIP fusion beat either alone? | Yes, given ≥32 labelled frames. Learned similarity fusion reaches **0.687 mIoU** vs. 0.600 (CLIP zero-shot) and 0.528 (DINO probe); boundary accuracy rises 0.62 → 0.75 |
| Does cross-attention win? | No. 0.651–0.666 mIoU with 9–17× the parameters, and it needs the most labels |
| Is open vocabulary preserved after training a fusion head? | **No.** Classes missing from training labels drop to ≈0 IoU. Training-free fusion keeps them (0.735 vs 0.713 zero-shot) |
| 3-D projection accuracy | 0.5 cm median with exact pose; 4 cm with 0.5° / 2 cm pose noise; 1.2 cm rock-centroid error at ~6 m |
| Semantic map (Bayesian temporal fusion) | 0.587 map mIoU (fused) vs. 0.445 DINO-only and 0.398 CLIP-only; oracle 0.860 |
| Traversability F1 | geometric 0.36 · semantic 0.79 · naive OR 0.69 · **semantic-aware 0.74** (hazard recall 0.84 vs. 0.77 semantic-only) |
| Fusion-head cost at real feature sizes | 5–15 ms on a 2-core CPU; ONNX ≤1e-5 deviation; INT8 / BF16 ≥98.7% label agreement |

![label efficiency](results/fusion/fig_label_efficiency.png)

---

## 1. Overview

Autonomous mobile robots operating in unstructured environments must understand their surroundings beyond conventional object detection and predefined semantic classes.

Traditional perception pipelines typically rely on supervised object detection and semantic segmentation models trained on fixed datasets. Although effective in controlled environments, these approaches have limited generalization to previously unseen objects, unfamiliar terrain conditions, and novel semantic concepts.

This project aims to develop an **open-vocabulary 3D scene understanding framework** for autonomous mobile robots by integrating modern Vision Foundation Models, Vision-Language Models, transformer-based visual representations, and geometric perception.

The framework combines:

- **DINOv2:** Self-supervised visual representation learning.
- **CLIP:** Vision-language semantic alignment.
- **Grounding DINO:** Text-conditioned open-vocabulary object detection.
- **SAM 2:** Promptable image and video segmentation.
- **Transformer-based feature fusion:** Cross-modal semantic and visual representation learning.
- **3D geometric reconstruction:** Projection of semantic information into 3D space.
- **ROS 2:** Integration with robotic perception and navigation pipelines.

The ultimate objective is to enable a robot to understand its environment through both visual observations and natural-language concepts, identify traversable and non-traversable regions, and construct a spatially consistent semantic-geometric representation.

### Core Idea

Instead of asking:

> Does this image contain a class that the model was trained to recognize?

The system should be capable of answering:

> Where is the loose rubble, which regions contain potential negative obstacles, and which parts of the environment are safe for robot traversal?

---

## 2. Project Objectives

The project is organized around five major objectives.

### 2.1 Visual Foundation Model Understanding

Study and implement modern transformer-based visual architectures, including:

- Vision Transformers (ViT).
- Self-attention and multi-head attention.
- Self-supervised representation learning.
- Patch-level feature extraction.
- Contrastive vision-language learning.
- Cross-modal attention and feature alignment.

### 2.2 Open-Vocabulary Perception

Enable semantic understanding beyond a fixed set of training classes.

The system should support:

- Text-conditioned object detection.
- Prompt-based segmentation.
- Zero-shot semantic classification.
- Semantic similarity estimation.
- Recognition of previously unseen concepts.

### 2.3 Multimodal Feature Fusion

Investigate the combination of different visual and language representations.

In particular:

- Dense visual features from DINOv2.
- Semantic representations from CLIP.
- Language-conditioned detections from Grounding DINO.
- Spatial segmentation masks from SAM 2.

Develop and evaluate custom feature-alignment and fusion mechanisms.

### 2.4 3D Semantic-Geometric Understanding

Convert 2D semantic predictions into 3D spatial representations using depth information and camera calibration.

Maintain:

- Semantic information.
- Spatial coordinates.
- Confidence values.
- Geometric properties.
- Temporal consistency.
- Traversability information.

### 2.5 Robotic Deployment

Integrate the perception framework into ROS 2 and investigate deployment on edge computing platforms.

Target platforms:

- NVIDIA RTX GPUs.
- NVIDIA Jetson AGX Orin.
- ROS 2-based autonomous mobile robots.

---

## 3. System Architecture

The proposed framework consists of seven major modules.

```text
                  RGB IMAGE + DEPTH
                         |
                         v
              +----------------------+
              |   Visual Perception  |
              |       Input          |
              +----------------------+
                         |
             +-----------+-----------+
             |                       |
             v                       v
      +-------------+         +-------------+
      |   DINOv2    |         |    CLIP     |
      | Visual      |         | Image       |
      | Features    |         | Embeddings  |
      +-------------+         +-------------+
             |                       |
             v                       v
      +-------------------------------------+
      |       Feature Alignment             |
      |                                     |
      | Projection / Similarity / Attention |
      +-------------------------------------+
                         |
                         v
               Semantic Representation
                         |
            +------------+------------+
            |                         |
            v                         v
     +--------------+          +--------------+
     | Grounding    |          | Text Encoder |
     | DINO         |          | / Prompts    |
     +--------------+          +--------------+
            |
            v
     +--------------+
     |    SAM 2     |
     | Segmentation|
     +--------------+
            |
            v
     +-------------------------------------+
     |       2D Semantic Understanding      |
     +-------------------------------------+
                         |
                         v
               Depth Back-Projection
                         |
                         v
               3D Geometric Mapping
                         |
                         v
     +-------------------------------------+
     |       Semantic-Geometric Fusion     |
     +-------------------------------------+
                         |
                         v
               3D Semantic Map
                         |
                         v
              Traversability Analysis
                         |
                         v
                   ROS 2 / Nav2
```

**Note:** This is the proposed research architecture. Grounding DINO and SAM 2 form one detection-to-segmentation branch, while DINOv2 and CLIP form a visual-language feature branch. Their outputs will be aligned and fused through experimentally evaluated mechanisms.

---

## 4. Foundation Models and Architectures

### 4.1 DINOv2 — Self-Supervised Visual Representation Learning

DINOv2 is a self-supervised vision foundation model that learns general-purpose visual representations from large-scale image data.

Unlike conventional supervised classification networks, its visual representations can be useful for downstream tasks without requiring task-specific labels.

**Role in this project:**

- Extract dense patch-level visual features.
- Investigate semantic correspondence between image regions.
- Perform feature similarity analysis.
- Explore visual representations across different transformer layers.
- Provide spatial visual features for downstream fusion.

**Concepts to investigate:**

- Vision Transformer architecture.
- Patch embeddings.
- Positional embeddings.
- Self-attention.
- Intermediate transformer features.
- Self-distillation.
- Feature similarity and correspondence.

Reference: https://github.com/facebookresearch/dinov2

### 4.2 CLIP — Vision-Language Representation Learning

CLIP learns aligned image and text representations using contrastive learning.

It enables semantic comparison between visual observations and natural-language descriptions.

**Role in this project:**

- Extract image embeddings.
- Extract text embeddings.
- Perform zero-shot classification.
- Calculate image-text similarity.
- Provide language-aligned semantic representations.

Example terrain descriptions:

```text
"Traversable gravel road"
"Loose stones and rubble"
"Deep water puddle"
"Unstable muddy terrain"
"Negative obstacle or trench"
"Dense vegetation"
```

The system will investigate how text-image similarity can support open-vocabulary terrain understanding.

**Concepts to investigate:**

- Contrastive learning.
- Image and text encoders.
- Embedding spaces.
- Cosine similarity.
- Zero-shot classification.
- Temperature-scaled similarity.

Reference: https://github.com/openai/CLIP

### 4.3 Grounding DINO — Open-Vocabulary Object Detection

Grounding DINO combines language understanding and visual object detection.

It enables detection through textual descriptions rather than relying exclusively on a predefined classification head.

**Role in this project:**

- Detect objects using natural-language prompts.
- Identify potential obstacles.
- Generate bounding boxes.
- Provide prompts for segmentation.
- Investigate open-vocabulary detection performance.

Example:

```python
prompts = [
    "a water puddle",
    "a deep trench",
    "loose rubble",
    "a large rock",
    "dense bushes",
    "a fallen tree"
]
```

Reference: https://github.com/IDEA-Research/GroundingDINO

### 4.4 SAM 2 — Promptable Segmentation

Segment Anything Model 2 supports promptable image and video segmentation.

It provides segmentation masks from visual prompts such as points and bounding boxes.

**Role in this project:**

- Generate object-level segmentation masks.
- Refine bounding-box-based detections.
- Extract pixel-level semantic regions.
- Investigate video segmentation and temporal propagation.
- Support geometric projection into 3D.

Reference: https://github.com/facebookresearch/sam2

### 4.5 Transformer-Based Feature Fusion

One of the primary research components is the development of a custom feature-fusion module.

The objective is to investigate how dense visual representations and language-aligned representations can be combined.

Potential approaches:

1. Linear projection and feature alignment.
2. Cosine-similarity-based feature matching.
3. Cross-attention.
4. Multi-head attention-based feature fusion.
5. Lightweight transformer encoder.

A simplified fusion formulation:

\[
F_D \in \mathbb{R}^{N \times D_D}
\]

\[
F_C \in \mathbb{R}^{N \times D_C}
\]

Where:

- \(F_D\): DINOv2 visual features.
- \(F_C\): Spatially aligned CLIP visual features, if available.
- \(N\): Number of spatial tokens.
- \(D_D,D_C\): Feature dimensions.

Project both representations into a shared embedding space:

\[
Z_D = F_D W_D
\]

\[
Z_C = F_C W_C
\]

Then investigate fusion mechanisms such as:

\[
Z_F = \alpha Z_D + (1-\alpha)Z_C
\]

where \(\alpha\) controls the relative contribution of the visual and language-aligned representations.

For cross-attention:

\[
Q = Z_D W_Q
\]

\[
K = Z_C W_K
\]

\[
V = Z_C W_V
\]

\[
Attention(Q,K,V) =
Softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

The resulting representations can be compared against individual model outputs.

**Important research question:** Can dense self-supervised visual features combined with language-aligned features improve open-vocabulary terrain understanding while preserving spatial information?

---

## 5. 3D Semantic-Geometric Understanding

The 2D perception pipeline provides semantic information, but autonomous navigation requires spatial understanding.

This module transforms image-space predictions into 3D representations.

### 5.1 Depth-Based Back-Projection

Given a pixel coordinate:

\[
p = (u,v)
\]

and its depth value \(Z\), the corresponding 3D camera coordinate is:

\[
X = \frac{(u-c_x)Z}{f_x}
\]

\[
Y = \frac{(v-c_y)Z}{f_y}
\]

\[
Z = Z
\]

Where:

- \(f_x,f_y\): Camera focal lengths.
- \(c_x,c_y\): Principal point.
- \(Z\): Depth measurement.

### 5.2 Coordinate Transformation

Transform the 3D point from the camera frame into the robot or map frame:

\[
P_{map} = T_{map}^{camera} P_{camera}
\]

The transformation will be obtained through calibrated camera extrinsics and the robot's TF2 transformation tree.

### 5.3 Semantic-Geometric Fusion

Each projected point or map cell can maintain:

```text
{
    position: [x, y, z],
    semantic_embedding: [...],
    terrain_class: "...",
    confidence: 0.0,
    traversability_score: 0.0,
    observation_count: 0
}
```

The framework will investigate semantic fusion across consecutive observations.

Potential mapping representations:

- 2D semantic occupancy maps.
- Elevation GridMaps.
- 3D point clouds.
- Voxel-based representations.
- Semantic scene graphs.

### 5.4 Traversability Estimation

The final semantic-geometric representation will support terrain traversability estimation.

Potential factors:

- Terrain semantics.
- Surface elevation.
- Local slope.
- Roughness.
- Negative obstacles.
- Obstacle geometry.
- Semantic prediction confidence.

The objective is to develop a traversability representation that can be consumed by a navigation planner.

---

## 6. Experimental Design

The project will include controlled experiments to evaluate individual architectures and proposed fusion methods.

### Experiment 1: Visual Feature Representation

Compare:

- DINOv2 visual embeddings.
- CLIP visual embeddings.
- DINOv2 + CLIP feature fusion.

Evaluate feature similarity, spatial correspondence, and semantic discrimination.

### Experiment 2: Open-Vocabulary Detection and Segmentation

Evaluate:

- Grounding DINO detection.
- SAM 2 segmentation.
- Text-conditioned detection-to-segmentation pipeline.
- Prompt sensitivity.
- Generalization to previously unseen terrain descriptions.

### Experiment 3: Feature Alignment and Fusion

Compare:

| Approach | Description |
|---|---|
| DINOv2 only | Dense visual features |
| CLIP only | Vision-language representation |
| Linear fusion | Projected feature combination |
| Similarity fusion | Similarity-guided feature alignment |
| Cross-attention | Transformer-based feature interaction |

### Experiment 4: 3D Semantic Mapping

Evaluate:

- 2D-to-3D projection accuracy.
- Semantic map consistency.
- Temporal fusion.
- Geometric alignment.
- Confidence aggregation.

### Experiment 5: Deployment and Optimization

Investigate:

- FP32 versus FP16 inference.
- ONNX export.
- TensorRT optimization.
- GPU memory consumption.
- Inference latency.
- End-to-end pipeline throughput.

---

## 7. Evaluation Metrics

| Module | Evaluation metrics |
|---|---|
| Object detection | mAP@50, mAP@50-95 |
| Segmentation | mIoU, Dice coefficient |
| Zero-shot recognition | Accuracy, macro F1 |
| Feature alignment | Cosine similarity, retrieval accuracy |
| 3D projection | 3D position error |
| Semantic mapping | Semantic consistency, map IoU |
| Traversability | Precision, recall, F1 |
| Deployment | FPS, latency, GPU memory |

Results will be reported separately for individual modules and the complete pipeline.

---

## 8. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, C++ |
| Deep Learning | PyTorch |
| Vision Transformers | DINOv2, ViT |
| Vision-Language Models | CLIP |
| Open-Vocabulary Detection | Grounding DINO |
| Segmentation | SAM 2 |
| Geometry | Open3D, NumPy |
| Image Processing | OpenCV |
| Robotics | ROS 2 Humble |
| Mapping | GridMap, PointCloud2 |
| Navigation | Nav2 |
| GPU Acceleration | CUDA |
| Model Deployment | ONNX, TensorRT |
| Visualization | RViz2, Open3D |

---

## 9. Hardware Requirements

### Development Hardware

The framework is intended to support GPU-based development.

Initial development targets:

- NVIDIA RTX 4060 (8 GB VRAM).
- NVIDIA Quadro P6000 (24 GB VRAM).

### Edge Deployment

Target platform:

- NVIDIA Jetson AGX Orin.

The framework will investigate model selection, memory optimization, mixed precision, and inference scheduling for edge deployment.

**Note:** Running all foundation models simultaneously is not a requirement. Initial development will use modular inference and sequential model execution where necessary.

---

## 10. Repository Structure

Repository organization:

```text
open-vocabulary-3d-robot-perception/
│
├── README.md
├── LICENSE
├── requirements.txt
├── setup.py
├── .gitignore
│
├── configs/
│   ├── dinov2.yaml
│   ├── clip.yaml
│   ├── grounding_dino.yaml
│   ├── sam2.yaml
│   ├── feature_fusion.yaml
│   └── mapping.yaml
│
├── models/
│   ├── dinov2/
│   │   ├── feature_extractor.py
│   │   └── feature_visualizer.py
│   │
│   ├── clip/
│   │   ├── image_encoder.py
│   │   ├── text_encoder.py
│   │   └── similarity.py
│   │
│   ├── grounding_dino/
│   │   └── detector.py
│   │
│   ├── sam2/
│   │   └── segmenter.py
│   │
│   └── fusion/
│       ├── projection.py
│       ├── similarity_fusion.py
│       └── cross_attention.py
│
├── perception/
│   ├── image_pipeline.py
│   ├── open_vocabulary.py
│   ├── semantic_segmentation.py
│   └── confidence_estimation.py
│
├── geometry/
│   ├── depth_projection.py
│   ├── camera_model.py
│   ├── pointcloud_utils.py
│   └── coordinate_transform.py
│
├── mapping/
│   ├── semantic_mapping.py
│   ├── temporal_fusion.py
│   ├── traversability.py
│   └── map_visualization.py
│
├── ros2_ws/
│   └── src/
│       ├── foundation_model_perception/
│       ├── semantic_mapping/
│       └── traversability_mapping/
│
├── simulation/                 # procedural RGB-D terrain benchmark + CPU proxy backbones
│   ├── terrain_sim.py
│   ├── raycast.c
│   └── proxy_backbones.py
│
├── results/                    # JSON + figures from every experiment (see RESULTS.md)
│
├── deployment/
│   ├── onnx/
│   ├── tensorrt/
│   └── jetson/
│
├── experiments/
│   ├── feature_extraction/
│   ├── feature_alignment/
│   ├── open_vocabulary/
│   ├── segmentation/
│   ├── mapping/
│   ├── deployment/
│   ├── common.py
│   └── make_report.py
│
├── scripts/
│   ├── download_models.py
│   ├── run_inference.py
│   └── benchmark.py
│
├── tests/
│
└── docs/
    ├── architecture.md
    ├── experiments.md
    └── deployment.md
```

---

## 11. Development Roadmap

The development will follow incremental milestones.

| Phase | Development milestone | Status |
|---|---|---|
| 1 | Vision Transformer fundamentals | Done: ViT/attention used throughout `models/` |
| 2 | DINOv2 feature extraction | Implemented (`models/dinov2`); not run, weights unreachable |
| 3 | CLIP image-text alignment | Implemented incl. dense MaskCLIP (`models/clip`); not run |
| 4 | Grounding DINO + SAM 2 | Implemented + mask refinement; not run |
| 5 | Custom feature fusion module | **Done + evaluated** (5 variants, Exp 1/3) |
| 6 | Open-vocabulary terrain understanding | **Done + evaluated** (unseen-class study) |
| 7 | 3D semantic-geometric mapping | **Done + evaluated** (Exp 4a/4b) |
| 8 | ROS 2 integration | 3 packages written + launch/Nav2 config; not run on ROS |
| 9 | Traversability estimation | **Done + evaluated** (geometric / semantic / semantic-aware) |
| 10 | TensorRT and Jetson deployment | CPU / ONNX / INT8 measured; TensorRT & Jetson scripts not run |

---

## 12. Expected Outcomes

The expected deliverables are:

1. A modular framework for integrating vision foundation models.
2. A DINOv2-based dense visual feature extraction pipeline.
3. A CLIP-based vision-language alignment module.
4. An open-vocabulary detection and segmentation pipeline.
5. A custom transformer-based feature-fusion implementation.
6. A 3D semantic-geometric mapping framework.
7. A terrain traversability estimation module.
8. ROS 2 integration for autonomous mobile robots.
9. GPU profiling and edge deployment benchmarks.
10. Comparative experimental results and technical documentation.

---

## 13. Research Direction

The primary research direction is:

**Efficient Multimodal Feature Alignment for Open-Vocabulary 3D Terrain Understanding in Autonomous Mobile Robots.**

Potential research questions:

- How can self-supervised visual representations and language-aligned representations be combined effectively?
- Can cross-attention improve spatial-semantic feature alignment?
- How robust are open-vocabulary models to unseen terrain categories?
- How can semantic information be propagated consistently into 3D maps?
- Can foundation-model features improve traversability estimation?
- How can multimodal foundation-model perception be optimized for real-time robotic deployment?

A successful implementation may provide a foundation for further research in embodied AI, semantic navigation, and vision-language-action systems.

---

## 14. References and Resources

### Research Papers

1. [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193)
2. [Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020)
3. [Segment Anything](https://arxiv.org/abs/2304.02643)
4. [Grounding DINO: Marrying DINO with Grounded Pre-Training](https://arxiv.org/abs/2303.05499)
5. [Talk2DINO](https://arxiv.org/abs/2503.10617)
6. [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818)

### Official Implementations

- [DINOv2](https://github.com/facebookresearch/dinov2)
- [CLIP](https://github.com/openai/CLIP)
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
- [SAM 2](https://github.com/facebookresearch/sam2)
- [PyTorch](https://pytorch.org/)
- [ROS 2](https://docs.ros.org/en/humble/)

---

## 15. Project Philosophy

This project is not intended to be another repository demonstrating pretrained model inference.

The emphasis is on understanding the architectures, investigating their representations, developing custom feature-alignment methods, and evaluating how their capabilities can be translated into reliable robotic perception.

The long-term goal is to bridge the gap between modern vision foundation models and practical autonomous robotic systems.

**From visual recognition to semantic understanding. From 2D perception to 3D intelligence. From foundation models to embodied robotics.**

---

<p align="center">

**Open-Vocabulary Perception | Multimodal Learning | 3D Vision | Autonomous Robotics**

</p>

*Experimental results: [RESULTS.md](RESULTS.md) · all tables: [results/RESULTS_TABLES.md](results/RESULTS_TABLES.md).*


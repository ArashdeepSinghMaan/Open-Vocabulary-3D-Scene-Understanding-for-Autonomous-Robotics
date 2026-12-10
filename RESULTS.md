# Results: What Has Been Measured So Far

> **Read this first: how these numbers were produced.**
> The build environment had a 2-core CPU, no GPU, and **no network access to the model-weight hosts**
> (Hugging Face, dl.fbaipublicfiles.com, openaipublic). So the real DINOv2 / CLIP / Grounding DINO / SAM 2
> checkpoints could not be downloaded. Their wrappers are implemented (`models/`), but **none of the numbers
> below come from those models.** Instead:
>
> * **Data**: a procedural off-road RGB-D simulator (`simulation/terrain_sim.py`, a C ray-caster over a
>   2 cm height field) with exact ground truth for 9 terrain classes, metric depth, poses and traversability.
>   Classes are chosen so that neither geometry nor appearance alone is enough: water and mud are flat but
>   lethal, tall grass is bumpy but traversable, and trenches are negative obstacles.
> * **Backbones**: *proxies* with the same structural roles (`simulation/proxy_backbones.py`).
>   * The **DINOv2 proxy** is dense, patch-14 appearance descriptors. It is spatially sharp but not tied to language.
>   * The **CLIP proxy** is a stride-28 CNN trained contrastively against prompt embeddings on 12 *disjoint*
>     worlds. It is tied to language and can do zero-shot recognition, but it is spatially coarse.
>   * The **text encoder** is a bag of fixed random word vectors.
>
> So the fusion, mapping and traversability **methods** are the real code, evaluated on held-out worlds.
> The **absolute accuracies say nothing about the real foundation models.** Treat them as a controlled study of
> the fusion and mapping design choices. Rerun with the real backbones before drawing conclusions about DINOv2 or CLIP.
>
> Known limitation: the CLIP proxy was pretrained in the *same simulator domain* (different worlds). That
> probably makes it stronger in-domain than real CLIP would be on robot imagery, which favours the
> "CLIP only" and "training-free" rows.

Everything can be regenerated with `python scripts/benchmark.py` (~30 min on 2 CPU cores, no downloads).
All tables are in [`results/RESULTS_TABLES.md`](results/RESULTS_TABLES.md); the raw numbers are the JSON files under `results/`.

Test set: 5 held-out worlds × 12 frames (448×336) for segmentation, and 3 held-out worlds × 60-frame drives for mapping.

---

## Headline findings

| # | Finding | Evidence |
|---|---|---|
| 1 | **With enough labels, fusion beats either branch alone.** Learned similarity fusion (DINO affinities propagating CLIP semantics) is best: **0.687 ± 0.006 mIoU** vs. 0.600 (CLIP zero-shot) and 0.528 (DINO linear probe), at 17 k parameters. | Exp 3 |
| 2 | **Fusion mainly helps at boundaries.** Boundary-pixel accuracy rises from 0.62 (CLIP) to **0.75**. | Exp 3 |
| 3 | **With few labels, trained fusion is worse than zero-shot.** At 8 labelled frames every trained head scores below CLIP zero-shot (best 0.525 vs. 0.600). The crossover falls between 8 and 32 frames. Cross-attention needs the most labels. | Label-efficiency curve |
| 4 | **Supervised fusion erases open-vocabulary ability.** If a class is missing from the training labels, every trained head loses it completely (mud IoU 0.71 → 0.00). The training-free similarity fusion keeps it (0.735). A seen-vocabulary softmax only partly helps (water 0.003 → 0.425 for similarity fusion), and does not help cross-attention. | Open-vocab exp |
| 5 | **Temporal Bayesian fusion helps, but only a little.** It is the best of the four fusion rules, and fused semantics beat single-source maps by a wide margin (map mIoU 0.587 vs. 0.445 DINO-only and 0.398 CLIP-only). | Exp 4b |
| 6 | **Combining geometry and semantics naively makes things worse.** A probabilistic OR scores *lower* F1 (0.689) than semantics alone (0.792), because geometry marks compliant tall grass as lethal. A **semantic-aware** combination (geometric cost discounted by a per-class compliance prior) recovers to 0.739. It also raises hazard recall over semantics alone (0.84 vs. 0.77) and doubles trench recall (0.32 → 0.67). | Traversability |
| 7 | **The fusion stage is cheap; the backbones are the deployment problem.** At real DINOv2-S / CLIP-B/16 feature sizes the fusion head runs in 2–15 ms on a 2-core CPU. ONNX export matches PyTorch to ≤1e-5. INT8 and BF16 keep ≥98.7% of argmax labels. | Exp 5 |

![label efficiency](results/fusion/fig_label_efficiency.png)

---

## Experiment 1: Feature representation

Linear and k-NN probes on patch features (held-out worlds):

| Features | Linear-probe acc | Macro-F1 | 10-NN acc |
|---|---|---|---|
| DINOv2 proxy (dense appearance) | 0.938 | 0.739 | 0.917 |
| CLIP proxy (upsampled) | 0.910 | 0.667 | 0.895 |
| Concatenation | **0.946** | **0.757** | 0.917 |

The two feature streams complement each other: concatenating them improves the probes, and the CLIP proxy alone retrieves the correct prompt for 92.5% of 28-px cells zero-shot.
PCA visualisations are in `results/fusion/fig_feature_pca.jpg` (columns: RGB, GT, DINO-proxy PCA, CLIP-proxy PCA).

## Experiment 3: Fusion

Results at 96 labelled frames, 3 seeds, pixel-level on held-out worlds:

| Method | Params | mIoU | Macro-F1 | Boundary acc | ECE |
|---|---|---|---|---|---|
| CLIP only (zero-shot) | 0 | 0.600 | 0.708 | 0.621 | 0.037 |
| DINOv2 only (linear probe) | 4.3 k | 0.528 ± 0.008 | 0.631 | 0.645 | 0.012 |
| Linear fusion (learned α) | 8.5 k | 0.654 ± 0.002 | 0.745 | 0.722 | 0.009 |
| Similarity fusion (training-free) | 0 | 0.603 | 0.707 | 0.622 | 0.035 |
| **Similarity fusion (learned)** | 17 k | **0.687 ± 0.006** | **0.768** | **0.752** | 0.008 |
| Cross-attention | 158 k | 0.651 ± 0.010 | 0.740 | 0.742 | 0.008 |
| Cross-attention + encoder | 291 k | 0.666 ± 0.012 | 0.753 | 0.748 | 0.008 |

Per-class detail: every learned head almost loses the rare **trench** class (IoU ≈ 0.02), while zero-shot CLIP keeps 0.40.
Trench pixels look like mud or dirt, and with few labels the supervised loss overrides the language prior.
Geometry recovers trenches in the map (see Traversability). Qualitative results are in `results/fusion/fig_qualitative.jpg`
(columns: RGB, GT, CLIP zero-shot, DINO-only, similarity fusion, cross-attention).

**Open-vocabulary test.** Each held-out class was removed from all fusion-training labels and then queried with its prompt at test time:

| Held out | CLIP zero-shot | Linear (std / seen-softmax) | Similarity learned (std / seen-softmax) | Cross-attn (std / seen-softmax) |
|---|---|---|---|---|
| mud | 0.713 | 0.000 / 0.164 | 0.027 / 0.001 | 0.000 / 0.000 |
| water | 0.781 | 0.002 / 0.246 | 0.003 / **0.425** | 0.000 / 0.009 |
| rubble | 0.054 | 0.000 / 0.008 | 0.000 / 0.009 | 0.000 / 0.000 |

(The rubble row is not informative: the CLIP proxy itself does not recognise rubble.)
**Research implication:** a fusion head trained on a closed label set is no longer open-vocabulary.
Candidate fixes are regularising towards the zero-shot logits, freezing the CLIP path, or training on prompts only.
None of these is solved yet, which makes this a strong research thread for the project.

## Experiment 4a: 2D → 3D projection

Back-projection with exact depth and pose reproduces the ray-cast surface to 0.000 m, which validates the intrinsics, the TF chain and the back-projection maths.
Under a realistic stereo noise model (σ_z = 0.0025·z²):

| Pose noise | Median error | 0–3 m | 6–10 m | 10–25 m |
|---|---|---|---|---|
| none | 0.005 m | 0.004 | 0.103 | 0.266 |
| 0.5° / 2 cm | 0.041 m | 0.039 | 0.140 | 0.301 |
| 1.0° / 5 cm | 0.102 m | 0.099 | 0.214 | 0.388 |

Object-level results (median of back-projected mask pixels, at 6–9 m): rock centroids have **1.2 cm** median error (n = 21) and bushes **2.4 cm** (n = 33).
Because error grows as z², the map only integrates points within 8 m. Integrating to 15 m filled the geometric layer with false steps.

![projection](results/mapping/fig_projection_error.png)

## Experiment 4b: Semantic mapping

Setup: 0.10 m grid, 60-frame drives, map mIoU over observed cells.

| Semantic source | Single frame | Latest | Majority | Confidence-weighted | Bayesian |
|---|---|---|---|---|---|
| Cross-attention fusion | 0.574 | 0.578 | 0.550 | 0.587 | **0.587** |
| Similarity fusion (learned) | 0.560 | 0.553 | 0.525 | 0.561 | 0.566 |
| DINOv2 only | 0.462 | 0.441 | 0.407 | 0.439 | 0.445 |
| CLIP only (zero-shot) | 0.413 | 0.411 | 0.356 | 0.400 | 0.398 |
| Oracle (GT pixel labels) | – | 0.869 | 0.864 | 0.861 | 0.860 |

Confidence-weighted and Bayesian log-space fusion beat "latest wins" by +0.01, and majority vote is worst.
The gap to the oracle (0.86) is the cost of perception errors. The oracle's own shortfall from 1.0 is caused by depth noise and by cells that straddle class boundaries.
Between the two fusion heads, the ranking in the map (cross-attention ahead) differs from the per-pixel ranking (similarity fusion ahead).

![map](results/mapping/fig_semantic_map.png)

*Top row: GT classes · fused semantic map · elevation. Bottom row: geometric-lethal · semantic-aware lethal · GT non-traversable.*

## Traversability

Task: detect non-traversable map cells. Results are the mean of 3 worlds.

| Estimator (semantic source = cross-attention) | Precision | Recall | F1 | Trench recall | Water recall | Tall grass falsely lethal |
|---|---|---|---|---|---|---|
| Geometric only | 0.535 | 0.267 | 0.355 | 0.48 | 0.04 | 0.21 |
| Semantic only | **0.815** | 0.773 | **0.792** | 0.32 | 0.81 | 0.08 |
| Geometric OR semantic | 0.580 | **0.851** | 0.689 | **0.70** | 0.84 | 0.51 |
| Semantic-aware (compliance prior) | 0.659 | 0.842 | 0.739 | 0.67 | 0.84 | 0.19 |

Geometry by itself misses every flat hazard (water and mud recall < 0.1). Semantics by itself misses trenches.
For a safety-critical planner, recall on hazards matters more, so the semantic-aware combination is the recommended default: it has the highest recall short of naive OR, without OR's tall-grass false positives.
With oracle semantics the same ordering holds (0.936 / 0.811 / 0.891). The remaining gap comes from geometric footprint inflation at obstacle borders.
The compliance prior here is a single hand-set value (tall grass = 0.8, everything else 0). It was not tuned on the test worlds.

![traversability](results/mapping/fig_traversability_f1.png)

## Experiment 5: Deployment (CPU only)

Fusion heads at **real** feature sizes (DINOv2-S/14: 384-d on a 24×32 grid; dense CLIP-B/16: 512-d on a 21×28 grid), median latency per frame on 2 threads:

| Head | Params | PyTorch FP32 | PyTorch BF16 | ORT FP32 | ORT INT8 | INT8 label agreement |
|---|---|---|---|---|---|---|
| Linear fusion | 461 k | 5.0 ms | 3.0 ms | 5.9 ms | 4.0 ms | 0.987 |
| Similarity fusion | 511 k | 10.2 ms | 6.2 ms | 12.4 ms | 9.2 ms | 0.992 |
| Cross-attention | 316 k | 9.6 ms | 7.4 ms | 11.1 ms | 10.3 ms | 0.991 |
| Cross-attention + encoder | 448 k | 14.3 ms | 9.5 ms | 15.1 ms | 13.5 ms | 0.993 |

ONNX vs. PyTorch max abs diff ≤ 1e-5 for every head.
Mapping-stack CPU cost per frame: back-projection 1.6 ms, grid integration 12.4 ms. A traversability pass over a 240×240 (24 m) map takes 129 ms, so it should run at 2–5 Hz rather than per frame.

**Not measured:** latency of DINOv2, CLIP, Grounding DINO and SAM 2, GPU/TensorRT FP16 numbers, and anything on Jetson AGX Orin.
These need the weights and the hardware. Scripts are ready: `deployment/tensorrt/build_engines.sh` and `deployment/jetson/README.md`.

---

## What still has to be done to finish the README's roadmap

1. Run `scripts/download_models.py --all` on a machine with internet access and a GPU. Then swap the proxies for `perception.image_pipeline.build_foundation_backends` and rerun Exps 1–4 on the same simulator (the wrappers produce the same tensor shapes).
2. Evaluate on real data with terrain labels (for example RUGD or RELLIS-3D) to obtain real mIoU and traversability numbers.
3. Exp 2 (Grounding DINO + SAM 2 mAP / mIoU, prompt sensitivity) depends entirely on the real models. A paraphrase test is meaningless with the bag-of-words proxy text encoder, so it was not run.
4. ROS 2 nodes are written and byte-compile, but have not been run against ROS 2 Humble (it was not available here).
5. Pursue finding 4: a fusion training objective that preserves open vocabulary.

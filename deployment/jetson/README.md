# Jetson AGX Orin deployment notes

Status: **not yet run on hardware** (no Jetson was available when the results in `results/` were produced).

Recommended configuration (JetPack 6.x, L4T r36, ROS 2 Humble in the `dustynv/ros:humble-pytorch` container):

1. `sudo nvpmodel -m 0 && sudo jetson_clocks` (MAXN power mode).
2. Install PyTorch for JetPack from NVIDIA's wheel index, then `pip install -r requirements.txt` (skip `torch`).
3. Export backbones + fusion to ONNX and build FP16 engines with `deployment/tensorrt/build_engines.sh`.
4. Schedule models instead of running everything every frame (the spec allows sequential execution):
   * DINOv2 + dense CLIP + fusion: every frame (dense terrain semantics feed the map).
   * Grounding DINO -> SAM 2: every Nth frame (e.g. N = 5), with SAM 2 video propagation in between.
5. Measure with `python scripts/benchmark.py --device cuda` and `tegrastats` for memory/power.

Memory budget to verify on-device (fp16 weights only, from parameter counts):
DINOv2 ViT-S/14 ~22 M params (~44 MB), CLIP ViT-B/16 image tower ~86 M (~172 MB),
Grounding DINO Swin-T ~172 M (~344 MB), SAM 2.1 Hiera-S ~46 M (~92 MB), fusion head < 1 M.
Activations dominate at high resolution; profile before enabling all branches concurrently.

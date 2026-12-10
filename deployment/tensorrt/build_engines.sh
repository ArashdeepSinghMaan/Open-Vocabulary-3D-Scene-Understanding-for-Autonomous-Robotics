#!/usr/bin/env bash
# Build TensorRT engines (run on the target GPU / Jetson; NOT executed in this repo's CI).
# Requires: TensorRT >= 8.6 (trtexec on PATH), ONNX files exported with deployment/onnx/*.
set -euo pipefail
OUT=${OUT:-engines}; mkdir -p "$OUT"

# 1) Fusion head (tiny; FP16 is safe - see results/deployment for BF16/INT8 agreement on CPU)
trtexec --onnx=fusion.onnx --saveEngine=$OUT/fusion_fp16.plan --fp16 --memPoolSize=workspace:512

# 2) DINOv2 ViT-S/14 backbone at 336x448 (export with: python scripts/export_dinov2_onnx.py)
trtexec --onnx=dinov2_vits14_336x448.onnx --saveEngine=$OUT/dinov2_vits14_fp16.plan --fp16 \
        --memPoolSize=workspace:2048

# 3) CLIP ViT-B/16 dense image tower (MaskCLIP value path) at 336x448
trtexec --onnx=clip_vitb16_dense_336x448.onnx --saveEngine=$OUT/clip_dense_fp16.plan --fp16 \
        --memPoolSize=workspace:2048

# Grounding DINO and SAM 2 are run in PyTorch (FP16 autocast) by default; their community
# TensorRT ports exist but are version-sensitive, so they are kept out of this script.
for e in $OUT/*.plan; do trtexec --loadEngine=$e --iterations=200 --avgRuns=50 | grep -E "mean|GPU Compute"; done

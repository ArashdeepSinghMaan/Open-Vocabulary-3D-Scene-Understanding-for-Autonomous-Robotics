"""Run the perception pipeline on one RGB(-D) frame.

Real foundation models (GPU recommended, weights from scripts/download_models.py):
    python scripts/run_inference.py --rgb img.png --depth depth.png --fx 615 --fy 615 --cx 320 --cy 240 \
        --backend foundation --fusion-ckpt data/checkpoints/fusion_cross_attention_real.pt --detect

CPU proxy backbones on a synthetic frame (no downloads; what the repository results use):
    python scripts/run_inference.py --backend proxy --synthetic-seed 50
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from geometry.camera_model import PinholeCamera  # noqa: E402
from perception.image_pipeline import PerceptionPipeline  # noqa: E402
from perception.open_vocabulary import TerrainVocabulary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["foundation", "proxy"], default="proxy")
    ap.add_argument("--rgb"); ap.add_argument("--depth"); ap.add_argument("--depth-scale", type=float, default=0.001)
    for k in ("fx", "fy", "cx", "cy"):
        ap.add_argument(f"--{k}", type=float)
    ap.add_argument("--fusion-ckpt"); ap.add_argument("--detect", action="store_true")
    ap.add_argument("--synthetic-seed", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="inference_out.png")
    a = ap.parse_args()
    vocab = TerrainVocabulary.from_yaml(os.path.join(ROOT, "configs/terrain_vocabulary.yaml"))
    from models.fusion import CrossAttentionFusion

    if a.backend == "foundation":
        from perception.image_pipeline import build_foundation_backends
        dino, clip, text_fn = build_foundation_backends(a.device)
        text = text_fn(vocab.prompts).float().cpu()
        cpu = lambda fn: (lambda im: tuple(x.cpu() if torch.is_tensor(x) else x for x in fn(im)))
        dino, clip = cpu(dino), cpu(clip)
        fusion = CrossAttentionFusion(384, 512, text.shape[1], 128, 4, 1)
        det = seg = None
        if a.detect:
            import yaml
            from models.grounding_dino.detector import GroundingDINODetector
            from models.sam2.segmenter import SAM2Segmenter
            g = yaml.safe_load(open(os.path.join(ROOT, "configs/grounding_dino.yaml")))
            s = yaml.safe_load(open(os.path.join(ROOT, "configs/sam2.yaml")))
            det = GroundingDINODetector(g["config"], g["checkpoint"], a.device, g["box_threshold"], g["text_threshold"])
            seg = SAM2Segmenter(s["model_cfg"], s["checkpoint"], a.device)
        rgb = cv2.cvtColor(cv2.imread(a.rgb), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(a.depth, cv2.IMREAD_UNCHANGED).astype(np.float32) * a.depth_scale if a.depth else None
        cam = PinholeCamera(a.fx, a.fy, a.cx, a.cy, rgb.shape[1], rgb.shape[0]) if a.fx else None
    else:
        from experiments.common import build_split
        from simulation.proxy_backbones import BagOfWordsTextEncoder, CoarseLanguageProxy, DenseAppearanceProxy
        from simulation.terrain_sim import default_camera, make_world, random_pose, render
        text = BagOfWordsTextEncoder(64).encode(vocab.prompts)
        clip = CoarseLanguageProxy(64); clip.load_state_dict(torch.load(os.path.join(ROOT, "data/checkpoints/clip_proxy.pt")))
        dino = DenseAppearanceProxy(); dino.fit(build_split("train")["rgb"][::4])
        fusion = CrossAttentionFusion(64, 64, 64, 128, 4, 1)
        a.fusion_ckpt = a.fusion_ckpt or os.path.join(ROOT, "data/checkpoints/fusion_cross_attention.pt")
        det = seg = None
        w = make_world(a.synthetic_seed); cam = default_camera()
        f = render(w, cam, random_pose(w, np.random.default_rng(0)), np.random.default_rng(0))
        rgb, depth = f.rgb, f.depth
    if a.fusion_ckpt and os.path.exists(a.fusion_ckpt):
        fusion.load_state_dict(torch.load(a.fusion_ckpt, map_location="cpu"))
    pipe = PerceptionPipeline(dino, clip, fusion, text, det, seg, vocab.detection_prompts)
    res = pipe.segment(rgb)
    vis = np.hstack([rgb, vocab.palette[res.labels], (np.dstack([res.confidence] * 3) * 255).astype(np.uint8)])
    cv2.imwrite(a.out, vis[..., ::-1])
    print("timings (ms):", {k: round(v * 1e3, 1) for k, v in res.timings.items()}, "->", a.out)
    if depth is not None and cam is not None:
        from geometry.depth_projection import backproject_depth
        from geometry.pointcloud_utils import save_ply
        pts = backproject_depth(depth, cam, stride=2, labels=res.labels, max_depth=15)
        save_ply(a.out.rsplit(".", 1)[0] + ".ply", pts.xyz, vocab.palette[pts.labels])


if __name__ == "__main__":
    main()

"""Experiment 4 (3-D semantic mapping) + traversability estimation.

For held-out test worlds the robot drives a road trajectory; each frame is
rendered (RGB-D), segmented by the trained fusion model, back-projected with
the camera intrinsics and T_map_camera, and integrated into a 0.10 m semantic
elevation grid. Evaluated against the world's ground-truth label/height maps.

  4a  2-D -> 3-D projection error under depth and pose noise
  4b  semantic-map IoU per temporal-fusion rule and per semantic source
  4c  traversability (non-traversable detection) P / R / F1:
      geometric-only vs semantic-only vs combined (+ oracle-semantics bound)
"""
from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import DATA, RESULTS, build_split, log, save_json, seed_all  # noqa: E402

from feature_alignment.run_fusion import patch_targets, train_head  # noqa: E402
from geometry.coordinate_transform import make_transform, rpy_to_matrix  # noqa: E402
from geometry.depth_projection import backproject_depth, mask_centroid_3d  # noqa: E402
from mapping.map_visualization import colorize_labels, colorize_scalar, upscale  # noqa: E402
from mapping.semantic_mapping import GridSpec, SemanticGridMap  # noqa: E402
from mapping.temporal_fusion import FUSION_RULES  # noqa: E402
from mapping.traversability import TraversabilityEstimator, to_nav2_occupancy  # noqa: E402
from models.fusion import ClipOnly, CrossAttentionFusion, DinoOnly, SimilarityFusion  # noqa: E402
from perception.confidence_estimation import entropy_confidence  # noqa: E402
from perception.semantic_segmentation import patch_logits_to_pixels  # noqa: E402
from simulation.proxy_backbones import BagOfWordsTextEncoder, CoarseLanguageProxy, DenseAppearanceProxy  # noqa: E402
from simulation.terrain_sim import (COMPLIANCE, COSTS, K, NAMES, PALETTE, PROMPTS, TRAVERSABLE, default_camera,  # noqa: E402
                                    make_world, render, road_trajectory)

OUT = os.path.join(RESULTS, "mapping")
CKPT = os.path.join(os.path.dirname(DATA), "checkpoints")
WORLDS = [50, 51, 52]
N_FRAMES = 60
RES = 0.10
DEPTH_NOISE_K = 0.0025  # sigma_z = k z^2 (stereo-like); 4 cm at 4 m
MAX_RANGE = 8.0  # m, integration range (stereo depth noise grows as z^2)
PRIMARY = "Similarity fusion (learned)"  # best fusion head in Experiment 3
torch.set_num_threads(2)


def noisy_depth(depth, k, rng):
    if k <= 0:
        return depth
    d = depth.astype(np.float64)
    n = rng.standard_normal(d.shape) * k * d ** 2
    return np.where(np.isfinite(d), d + n, d)


def perturb_pose(T, rng, rot_deg, trans_m):
    if rot_deg == 0 and trans_m == 0:
        return T
    dR = rpy_to_matrix(*np.deg2rad(rng.normal(0, rot_deg, 3)))
    return make_transform(dR @ T[:3, :3], T[:3, 3] + rng.normal(0, trans_m, 3))


def gt_cell_labels(world, spec):
    xs, ys = spec.cell_centers()
    r, c = world.cell(xs.ravel(), ys.ravel())
    return world.labels[r, c].reshape(xs.shape)


def prf(pred, gt, mask):
    p, g = pred[mask], gt[mask]
    tp = (p & g).sum(); fp = (p & ~g).sum(); fn = (~p & g).sum()
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return {"precision": float(pr), "recall": float(rc), "f1": float(2 * pr * rc / max(pr + rc, 1e-9)),
            "iou": float(tp / max(tp + fp + fn, 1))}


def map_miou(pred, gt, mask):
    ious = []
    for k in range(K):
        g, p = (gt == k) & mask, (pred == k) & mask
        if g.sum() == 0:
            continue
        ious.append((g & p).sum() / max((g | p).sum(), 1))
    return float(np.mean(ious)), float((pred[mask] == gt[mask]).mean())


def main():
    seed_all(0)
    os.makedirs(OUT, exist_ok=True)
    tr = build_split("train")
    text = BagOfWordsTextEncoder(64).encode(PROMPTS)
    clip = CoarseLanguageProxy(64); clip.load_state_dict(torch.load(os.path.join(CKPT, "clip_proxy.pt")))
    dino = DenseAppearanceProxy(); dino.fit(tr["rgb"][::4])
    fd_tr = torch.stack([dino(im)[0][0] for im in tr["rgb"]])
    fc_tr = torch.stack([clip(im)[0][0] for im in tr["rgb"]])
    hw_d, hw_c = dino(tr["rgb"][0])[1], clip(tr["rgb"][0])[1]
    dd, dc = fd_tr.shape[-1], fc_tr.shape[-1]
    tgt = torch.tensor(patch_targets(tr["labels"], K))
    sources = {PRIMARY: SimilarityFusion(dd, dc, 64, learnable=True)}
    train_head(sources[PRIMARY], fd_tr, fc_tr, tgt, hw_d, hw_c, text, steps=400)
    sources["Cross-attention fusion"] = CrossAttentionFusion(dd, dc, 64, d_model=128, n_heads=4, n_layers=1)
    sources["Cross-attention fusion"].load_state_dict(torch.load(os.path.join(CKPT, "fusion_cross_attention.pt")))
    sources["DINOv2 only"] = DinoOnly(dd, dc, 64)
    train_head(sources["DINOv2 only"], fd_tr, fc_tr, tgt, hw_d, hw_c, text, steps=400)
    sources["CLIP only (zero-shot)"] = ClipOnly(dd, dc, 64)
    for m in sources.values():
        m.eval()

    cam = default_camera()
    proj_rows, map_rows, trav_rows, timing = [], [], [], {"segment": [], "backproject": [], "integrate": [], "traversability": []}
    est = TraversabilityEstimator(COSTS, compliance=COMPLIANCE)
    figure_done = False

    for wseed in WORLDS:
        world = make_world(wseed)
        spec = GridSpec(world.x0, world.y0, *world.size, RES)
        gt_lab = gt_cell_labels(world, spec)
        gt_nontrav = ~TRAVERSABLE[gt_lab]
        poses = road_trajectory(world, N_FRAMES, step=0.3)
        rng = np.random.default_rng(wseed)
        maps = {(src, rule): SemanticGridMap(spec, K, fusion=rule) for src in sources for rule in FUSION_RULES}
        for rule in FUSION_RULES:
            maps[("Oracle (GT labels)", rule)] = SemanticGridMap(spec, K, fusion=rule)
        single_frame_iou = {src: [] for src in sources}
        for fi, T in enumerate(poses):
            f = render(world, cam, T, rng)
            valid = np.isfinite(f.depth)
            # ---------------- 4a projection error (every 10th frame)
            if fi % 10 == 0:
                gt_xyz = f.hit[valid].astype(np.float64)
                for k in (0.0, 0.001, DEPTH_NOISE_K, 0.005):
                    for rot, trans in ((0, 0), (0.5, 0.02), (1.0, 0.05)):
                        d = noisy_depth(f.depth, k, rng)
                        Tn = perturb_pose(T, rng, rot, trans)
                        pts = backproject_depth(np.where(valid, d, np.nan), cam, Tn, max_depth=1e9, min_depth=0)
                        sel = valid[pts.pixels[:, 1].astype(int), pts.pixels[:, 0].astype(int)]
                        err = np.linalg.norm(pts.xyz - f.hit[pts.pixels[:, 1].astype(int), pts.pixels[:, 0].astype(int)], axis=1)
                        z = f.depth[pts.pixels[:, 1].astype(int), pts.pixels[:, 0].astype(int)]
                        row = {"world": wseed, "depth_noise_k": k, "rot_noise_deg": rot, "trans_noise_m": trans,
                               "mean": float(err.mean()), "median": float(np.median(err)),
                               "p90": float(np.percentile(err, 90))}
                        for lo, hi in ((0, 3), (3, 6), (6, 10), (10, 25)):
                            b = (z >= lo) & (z < hi)
                            row[f"median_{lo}-{hi}m"] = float(np.median(err[b])) if b.any() else None
                        proj_rows.append(row)
                # object-level: rock / bush instance centroids from GT masks with realistic depth noise
                for cls in ("rock", "bushes"):
                    cc, n = ndi.label(f.labels == NAMES.index(cls))
                    for j in range(1, n + 1):
                        m = cc == j
                        if m.sum() < 150:
                            continue
                        c_est = mask_centroid_3d(m, noisy_depth(f.depth, DEPTH_NOISE_K, rng), cam, T)
                        c_gt = np.median(f.hit[m], 0)
                        proj_rows.append({"world": wseed, "object": cls, "pixels": int(m.sum()),
                                          "range_m": float(np.median(f.depth[m])),
                                          "centroid_err": float(np.linalg.norm(c_est - c_gt))})
            # ---------------- semantics
            depth_n = noisy_depth(f.depth, DEPTH_NOISE_K, rng).astype(np.float32)
            gt_probs = np.zeros((*f.labels.shape, K), np.float32)
            gt_probs[valid, f.labels[valid]] = 1
            per_src = {"Oracle (GT labels)": (gt_probs, np.ones(f.labels.shape, np.float32))}
            t0 = time.perf_counter()
            a, _ = dino(f.rgb); b, _ = clip(f.rgb)
            for src, model in sources.items():
                with torch.inference_mode():
                    lg = model(a, b, hw_d, hw_c, text)
                    pr = patch_logits_to_pixels(lg, hw_d, f.rgb.shape[:2])[0].softmax(0).permute(1, 2, 0).numpy()
                per_src[src] = (pr, entropy_confidence(pr).astype(np.float32))
            timing["segment"].append((time.perf_counter() - t0) / len(sources))
            for src, (pr, conf) in per_src.items():
                t0 = time.perf_counter()
                pts = backproject_depth(depth_n, cam, T, stride=2, probs=pr, confidence=conf, max_depth=MAX_RANGE)
                tb = time.perf_counter() - t0
                for rule in FUSION_RULES:
                    t0 = time.perf_counter()
                    maps[(src, rule)].integrate(pts.xyz, probs=pts.probs, confidence=pts.confidence)
                    if src == PRIMARY and rule == "bayesian":
                        timing["integrate"].append(time.perf_counter() - t0); timing["backproject"].append(tb)
                if src in single_frame_iou:
                    one = SemanticGridMap(spec, K, fusion="latest")
                    one.integrate(pts.xyz, probs=pts.probs)
                    msk = one.frames_seen > 0
                    single_frame_iou[src].append(map_miou(one.labels(), gt_lab, msk)[0])
        # ---------------- 4b map metrics
        for (src, rule), m in maps.items():
            msk = m.frames_seen > 0
            miou, acc = map_miou(m.labels(), gt_lab, msk)
            map_rows.append({"world": wseed, "source": src, "fusion": rule, "map_mIoU": miou, "map_acc": acc,
                             "observed_cells": int(msk.sum()),
                             "single_frame_mIoU": float(np.mean(single_frame_iou[src])) if src in single_frame_iou else None})
        # ---------------- 4c traversability
        for src in list(sources) + ["Oracle (GT labels)"]:
            m = maps[(src, "bayesian")]
            for mode in ("geometric", "semantic", "combined", "semantic_aware"):
                if mode == "geometric" and src != PRIMARY:
                    continue  # geometry does not depend on the semantic source
                t0 = time.perf_counter()
                out = est(m, mode)
                if mode == "semantic_aware" and src == PRIMARY:
                    timing["traversability"].append(time.perf_counter() - t0)
                known = out["known"] & (m.frames_seen > 0)
                r = prf(out["lethal"], gt_nontrav, known)
                # per hazard-class recall
                for cls in ("water", "mud", "trench", "rock", "bushes", "rubble"):
                    g = known & (gt_lab == NAMES.index(cls))
                    r[f"recall_{cls}"] = float(out["lethal"][g].mean()) if g.any() else None
                g = known & (gt_lab == NAMES.index("tall_grass"))
                r["false_lethal_tall_grass"] = float(out["lethal"][g].mean()) if g.any() else None
                trav_rows.append({"world": wseed, "semantic_source": "-" if mode == "geometric" else src,
                                  "mode": mode, **r})
        log(f"world {wseed} done")
        # ---------------- figure for the first world
        if not figure_done:
            m = maps[(PRIMARY, "bayesian")]
            out = est(m, "semantic_aware"); geo = est(m, "geometric")
            obs = m.frames_seen > 0
            ys, xs = np.nonzero(obs)
            sl = (slice(max(0, ys.min() - 5), ys.max() + 5), slice(max(0, xs.min() - 5), xs.max() + 5))
            gtv = colorize_labels(np.where(obs, gt_lab, -1), PALETTE)
            pv = colorize_labels(m.labels(), PALETTE)
            ev = colorize_scalar(m.elevation, cmap=cv2.COLORMAP_TURBO)
            def lethal_img(o):
                im = np.full((*obs.shape, 3), 40, np.uint8)
                im[obs & ~o["lethal"]] = (60, 170, 60); im[obs & o["lethal"]] = (200, 40, 40)
                return im
            gtt = np.full((*obs.shape, 3), 40, np.uint8)
            gtt[obs & ~gt_nontrav] = (60, 170, 60); gtt[obs & gt_nontrav] = (200, 40, 40)
            panels = [gtv, pv, ev, lethal_img(geo), lethal_img(out), gtt]
            panels = [upscale(p[sl][::-1], 3) for p in panels]  # flip so +y is up
            for p_, t in zip(panels, ["GT classes", "Fused semantic map", "Elevation", "Geometric lethal",
                                      "Semantic-aware lethal", "GT non-traversable"]):
                cv2.putText(p_, t, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(os.path.join(OUT, "fig_semantic_map.png"), np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])[..., ::-1])
            np.save(os.path.join(OUT, "nav2_occupancy_world50.npy"), to_nav2_occupancy(out["cost"]))
            figure_done = True

    save_json(proj_rows, os.path.join(OUT, "exp4a_projection.json"))
    save_json(map_rows, os.path.join(OUT, "exp4b_map.json"))
    save_json(trav_rows, os.path.join(OUT, "exp4c_traversability.json"))
    save_json({k: {"mean_ms": float(np.mean(v) * 1e3), "n": len(v)} for k, v in timing.items()},
              os.path.join(OUT, "timing_cpu.json"))
    log("done")


if __name__ == "__main__":
    main()

"""Experiments 1 + 3 (+ open-vocabulary generalisation): feature representation & fusion.

Protocol
  1. Train the CLIP-like coarse language-aligned proxy on the disjoint *pretrain*
     worlds (all 9 terrain prompts) - plays the role of web-scale CLIP pre-training.
  2. Freeze both backbones. Train each fusion head on the *train* worlds with
     N in {8, 32, 96} labelled frames (3 seeds each), fixed 400 optimiser steps.
  3. Evaluate dense, pixel-level open-vocabulary segmentation on held-out *test*
     worlds by cosine similarity to the prompt embeddings.
  4. Unseen-class test: retrain with every 'mud' label removed, then query the
     model with the 'unstable muddy terrain' prompt at test time.

Usage: python experiments/feature_alignment/run_fusion.py [--quick]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import DATA, RESULTS, build_split, log, save_json, seed_all  # noqa: E402

from models.fusion import ClipOnly, CrossAttentionFusion, DinoOnly, LinearFusion, SimilarityFusion  # noqa: E402
from models.dinov2.feature_visualizer import pca_rgb  # noqa: E402
from perception.confidence_estimation import expected_calibration_error  # noqa: E402
from perception.semantic_segmentation import patch_logits_to_pixels, segmentation_metrics  # noqa: E402
from simulation.proxy_backbones import BagOfWordsTextEncoder, CoarseLanguageProxy, DenseAppearanceProxy  # noqa: E402
from simulation.terrain_sim import K, NAMES, PALETTE, PROMPTS  # noqa: E402

OUT = os.path.join(RESULTS, "fusion")
CKPT = os.path.join(os.path.dirname(DATA), "checkpoints")
torch.set_num_threads(2)


def method_factories(dd, dc, dt):
    return {
        "CLIP only (zero-shot)": lambda: ClipOnly(dd, dc, dt),
        "DINOv2 only (linear probe)": lambda: DinoOnly(dd, dc, dt),
        "Linear fusion": lambda: LinearFusion(dd, dc, dt),
        "Similarity fusion (training-free)": lambda: SimilarityFusion(dd, dc, dt, learnable=False, tau=0.1, radius=6),
        "Similarity fusion (learned)": lambda: SimilarityFusion(dd, dc, dt, learnable=True),
        "Cross-attention": lambda: CrossAttentionFusion(dd, dc, dt, d_model=128, n_heads=4, n_layers=1),
        "Cross-attention + encoder": lambda: CrossAttentionFusion(dd, dc, dt, d_model=128, n_heads=4, n_layers=1,
                                                                  n_self_layers=1),
    }


def patch_targets(labels: np.ndarray, k: int, p: int = 14) -> np.ndarray:
    return CoarseLanguageProxy.region_targets(labels.astype(np.int64), k, p).reshape(len(labels), -1, k)


def featurize(rgbs, dino, clip):
    fd, fc = [], []
    for im in rgbs:
        a, hw_d = dino(im); b, hw_c = clip(im)
        fd.append(a[0]); fc.append(b[0])
    return torch.stack(fd), torch.stack(fc), hw_d, hw_c


def train_head(model, f_d, f_c, tgt, hw_d, hw_c, text, steps=400, batch=8, lr=2e-3, seed=0):
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return 0.0
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    model.train()
    t0 = time.perf_counter()
    n = len(f_d)
    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch, n),), generator=g)
        logits = model(f_d[idx], f_c[idx], hw_d, hw_c, text)
        t = tgt[idx]
        valid = t.sum(-1) > 0
        loss = -(t[valid] * logits[valid].log_softmax(-1)).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()
    return time.perf_counter() - t0


def boundary_mask(lab: np.ndarray, width: int = 4) -> np.ndarray:
    l = lab.astype(np.float32)
    k = np.ones((3, 3), np.uint8)
    edge = (cv2.dilate(l, k) != cv2.erode(l, k))
    return cv2.dilate(edge.astype(np.uint8), np.ones((2 * width + 1, 2 * width + 1), np.uint8)).astype(bool)


@torch.inference_mode()
def evaluate(model, f_d, f_c, hw_d, hw_c, text, labels, return_preds=False):
    preds, probs_all, lab_all = [], [], []
    bnd_correct = bnd_total = 0
    H, W = labels.shape[1:]
    for i in range(len(f_d)):
        lg = model(f_d[i:i + 1], f_c[i:i + 1], hw_d, hw_c, text)
        px = patch_logits_to_pixels(lg, hw_d, (H, W))[0]
        pred = px.argmax(0).numpy()
        gt = labels[i].astype(np.int64)
        preds.append(pred)
        valid = gt >= 0
        b = boundary_mask(np.where(valid, gt, -1)) & valid
        bnd_correct += (pred[b] == gt[b]).sum(); bnd_total += b.sum()
        # subsample pixels for calibration
        sel = np.flatnonzero(valid.ravel())[::17]
        probs_all.append(px.softmax(0).reshape(K, -1)[:, sel].T.numpy()); lab_all.append(gt.ravel()[sel])
    pred = np.stack(preds)
    m = segmentation_metrics(pred.ravel(), labels.astype(np.int64).ravel(), K)
    m["boundary_acc"] = float(bnd_correct / max(bnd_total, 1))
    m["ece"] = expected_calibration_error(np.concatenate(probs_all), np.concatenate(lab_all))
    m.pop("confusion")
    return (m, pred) if return_preds else m


def main(quick=False):
    seed_all(0)
    os.makedirs(OUT, exist_ok=True); os.makedirs(CKPT, exist_ok=True)
    pre, tr, te = build_split("pretrain"), build_split("train"), build_split("test")
    text_enc = BagOfWordsTextEncoder(64)
    text = text_enc.encode(PROMPTS)
    log("prompt-embedding cosine similarity (off-diagonal max):",
        float((text @ text.T - torch.eye(K)).max()))

    # ---------------------------------------------------------- backbones
    clip = CoarseLanguageProxy(64)
    cpath = os.path.join(CKPT, "clip_proxy.pt")
    if os.path.exists(cpath):
        clip.load_state_dict(torch.load(cpath))
    else:
        log("training CLIP-like proxy on pretrain worlds", pre["rgb"].shape)
        t0 = time.time()
        clip.train(pre["rgb"], pre["labels"].astype(np.int64), text, epochs=4 if quick else 14)
        log(f"  done in {time.time() - t0:.0f}s")
        torch.save(clip.state_dict(), cpath)
    dino = DenseAppearanceProxy()
    dino.fit(tr["rgb"][::4])

    log("featurising")
    fd_tr, fc_tr, hw_d, hw_c = featurize(tr["rgb"], dino, clip)
    fd_te, fc_te, _, _ = featurize(te["rgb"], dino, clip)
    tgt_tr = torch.tensor(patch_targets(tr["labels"], K))
    dd, dc, dt = fd_tr.shape[-1], fc_tr.shape[-1], text.shape[-1]
    log(f"DINO-proxy grid {hw_d} dim {dd}; CLIP-proxy grid {hw_c} dim {dc}")

    # ---------------------------------------------------- Exp 1: features
    exp1 = {}
    pt_te = patch_targets(te["labels"], K)
    lab_patch = pt_te.argmax(-1).reshape(-1); valid_patch = pt_te.sum(-1).reshape(-1) > 0
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    pt_tr = patch_targets(tr["labels"], K)
    ltr = pt_tr.argmax(-1).reshape(-1); vtr = pt_tr.sum(-1).reshape(-1) > 0
    up = lambda f: F.interpolate(f.reshape(len(f), *hw_c, -1).permute(0, 3, 1, 2), size=hw_d, mode="bilinear",
                                 align_corners=False).permute(0, 2, 3, 1).reshape(len(f), -1, f.shape[-1])
    feats = {"DINOv2-proxy (dense appearance)": (fd_tr, fd_te),
             "CLIP-proxy (language-aligned, upsampled)": (up(fc_tr), up(fc_te)),
             "Concatenation [DINOv2 ; CLIP]": (torch.cat([fd_tr, up(fc_tr)], -1), torch.cat([fd_te, up(fc_te)], -1))}
    rng = np.random.default_rng(0)
    for name, (a, b) in feats.items():
        Xa, Xb = a.reshape(-1, a.shape[-1]).numpy()[vtr], b.reshape(-1, b.shape[-1]).numpy()[valid_patch]
        ya, yb = ltr[vtr], lab_patch[valid_patch]
        sub = rng.choice(len(Xa), min(20000, len(Xa)), replace=False)
        lr_ = LogisticRegression(max_iter=300).fit(Xa[sub], ya[sub])
        knn = KNeighborsClassifier(10).fit(Xa[sub], ya[sub])
        from sklearn.metrics import f1_score
        p1, p2 = lr_.predict(Xb), knn.predict(Xb)
        exp1[name] = {"dim": int(a.shape[-1]), "linear_probe_acc": float((p1 == yb).mean()),
                      "linear_probe_macro_f1": float(f1_score(yb, p1, average="macro")),
                      "knn10_acc": float((p2 == yb).mean())}
        log("  exp1", name, exp1[name])
    # zero-shot retrieval accuracy of CLIP-proxy cells (language alignment)
    zs = (F.normalize(fc_te, dim=-1) @ text.T).argmax(-1).reshape(-1).numpy()
    ct = CoarseLanguageProxy.region_targets(te["labels"].astype(np.int64), K, 28).reshape(-1, K)
    cv = ct.sum(-1) > 0
    exp1["clip_proxy_zero_shot_cell_acc"] = float((zs[cv] == ct.argmax(-1)[cv]).mean())
    save_json(exp1, os.path.join(OUT, "exp1_feature_representation.json"))
    # PCA visualisation
    vis = []
    for i in (0, 13, 31):
        a = pca_rgb(fd_te[i].reshape(*hw_d, -1).numpy()); b = pca_rgb(fc_te[i].reshape(*hw_c, -1).numpy())
        H, W = te["rgb"].shape[1:3]
        gt = np.where(te["labels"][i][..., None] >= 0, PALETTE[np.clip(te["labels"][i], 0, None)], 0).astype(np.uint8)
        vis.append(np.hstack([te["rgb"][i], gt, cv2.resize(a, (W, H), interpolation=cv2.INTER_NEAREST),
                              cv2.resize(b, (W, H), interpolation=cv2.INTER_NEAREST)]))
    cv2.imwrite(os.path.join(OUT, "fig_feature_pca.jpg"), np.vstack(vis)[..., ::-1])

    # ---------------------------------------------- Exp 3: fusion heads
    facts = method_factories(dd, dc, dt)
    sizes = [8, 32] if quick else [8, 32, 96]
    seeds = [0] if quick else [0, 1, 2]
    steps = 150 if quick else 400
    rows = []
    best = None
    for n in sizes:
        for s in seeds:
            rs = np.random.default_rng(100 + s)
            idx = np.sort(rs.choice(len(fd_tr), n, replace=False))
            for name, fac in facts.items():
                if name.startswith("CLIP only") or "training-free" in name:
                    if s > 0 or n != sizes[0]:
                        continue
                torch.manual_seed(s)
                model = fac()
                t_train = train_head(model, fd_tr[idx], fc_tr[idx], tgt_tr[idx], hw_d, hw_c, text, steps=steps, seed=s)
                m = evaluate(model, fd_te, fc_te, hw_d, hw_c, text, te["labels"])
                nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
                row = {"method": name, "n_train_frames": n, "seed": s, "params": nparam, "train_s": t_train, **m}
                if isinstance(model, LinearFusion):
                    row["alpha"] = model.alpha
                rows.append(row)
                log(f"  n={n:3d} s={s} {name:36s} mIoU={m['mIoU']:.3f} acc={m['pixel_acc']:.3f} "
                    f"bnd={m['boundary_acc']:.3f} F1={m['macro_f1']:.3f}")
                if n == sizes[-1] and s == 0 and name == "Cross-attention":
                    torch.save(model.state_dict(), os.path.join(CKPT, "fusion_cross_attention.pt"))
                if n == sizes[-1] and s == 0 and (best is None or m["mIoU"] > best[1]) and "zero-shot" not in name:
                    best = (name, m["mIoU"])
    save_json(rows, os.path.join(OUT, "exp3_fusion_rows.json"))

    # ------------------------------------- open-vocabulary: unseen 'mud'
    mud = NAMES.index("mud")
    tgt_nomud = tgt_tr.clone()
    tgt_nomud[..., mud] = 0
    keep = tgt_nomud.sum(-1, keepdim=True)
    tgt_nomud = torch.where(keep > 0.5, tgt_nomud / keep.clamp(min=1e-6), torch.zeros_like(tgt_nomud))
    unseen = []
    n = sizes[-1]
    idx = np.sort(np.random.default_rng(100).choice(len(fd_tr), n, replace=False))
    for name, fac in facts.items():
        if "encoder" in name:
            continue
        torch.manual_seed(0)
        model = fac()
        train_head(model, fd_tr[idx], fc_tr[idx], tgt_nomud[idx], hw_d, hw_c, text, steps=steps)
        m, pred = evaluate(model, fd_te, fc_te, hw_d, hw_c, text, te["labels"], return_preds=True)
        gt = te["labels"].astype(np.int64)
        mud_px = gt == mud
        rec = float((pred[mud_px] == mud).mean())
        prec = float((gt[pred == mud] == mud).mean()) if (pred == mud).any() else 0.0
        unseen.append({"method": name, "mud_iou": m["per_class_iou"][mud], "mud_recall": rec, "mud_precision": prec,
                       "mIoU_all": m["mIoU"],
                       "mIoU_seen": float(np.mean([v for j, v in enumerate(m["per_class_iou"]) if j != mud]))})
        log("  unseen-mud", unseen[-1])
    save_json(unseen, os.path.join(OUT, "exp_open_vocab_unseen_mud.json"))

    # ---------------------------------------------- qualitative figure
    show = ["CLIP only (zero-shot)", "DINOv2 only (linear probe)", "Similarity fusion (learned)", "Cross-attention"]
    models_ = {}
    for name in show:
        torch.manual_seed(0); mdl = facts[name]()
        train_head(mdl, fd_tr[idx], fc_tr[idx], tgt_tr[idx], hw_d, hw_c, text, steps=steps)
        models_[name] = mdl
    tiles = []
    H, W = te["rgb"].shape[1:3]
    for i in (2, 17, 29, 44):
        gt = te["labels"][i].astype(np.int64)
        row = [te["rgb"][i], np.where(gt[..., None] >= 0, PALETTE[np.clip(gt, 0, None)], 0).astype(np.uint8)]
        for name in show:
            _, pr = evaluate(models_[name], fd_te[i:i + 1], fc_te[i:i + 1], hw_d, hw_c, text, te["labels"][i:i + 1],
                             return_preds=True)
            row.append(np.where(gt[..., None] >= 0, PALETTE[pr[0]], 0).astype(np.uint8))
        tiles.append(np.hstack([cv2.resize(t, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST) for t in row]))
    cv2.imwrite(os.path.join(OUT, "fig_qualitative.jpg"), np.vstack(tiles)[..., ::-1])
    save_json({"best_trained_at_max_labels": best, "columns": ["RGB", "GT"] + show},
              os.path.join(OUT, "fig_meta.json"))
    log("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(**vars(ap.parse_args()))

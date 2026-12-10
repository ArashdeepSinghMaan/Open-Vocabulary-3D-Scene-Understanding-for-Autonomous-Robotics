"""Aggregate results/*.json into results/RESULTS_TABLES.md and charts (PNG)."""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})


def load(p):
    with open(os.path.join(RESULTS, p)) as f:
        return json.load(f)


def ms(vals):
    v = np.array(vals, float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def fmt(m, s=None, d=3):
    return f"{m:.{d}f}" if not s else f"{m:.{d}f} ± {s:.{d}f}"


def main():
    md = []
    # ------------------------------------------------------------ Exp 1
    e1 = load("fusion/exp1_feature_representation.json")
    md += ["## Experiment 1 - Feature representation (patch level, held-out worlds)", "",
           "| Features | Dim | Linear-probe acc | Linear-probe macro-F1 | 10-NN acc |", "|---|---|---|---|---|"]
    for k, v in e1.items():
        if isinstance(v, dict):
            md.append(f"| {k} | {v['dim']} | {v['linear_probe_acc']:.3f} | {v['linear_probe_macro_f1']:.3f} | {v['knn10_acc']:.3f} |")
    md += ["", f"CLIP-proxy zero-shot cell accuracy (prompt retrieval, 28 px cells): **{e1['clip_proxy_zero_shot_cell_acc']:.3f}**", ""]

    # ------------------------------------------------------------ Exp 3
    rows = load("fusion/exp3_fusion_rows.json")
    g = defaultdict(list)
    for r in rows:
        g[(r["method"], r["n_train_frames"])].append(r)
    methods = list(dict.fromkeys(r["method"] for r in rows))
    sizes = sorted({r["n_train_frames"] for r in rows})
    md += ["## Experiment 3 - Feature alignment & fusion (pixel-level, held-out worlds)", "",
           f"Mean ± std over seeds; training-free rows are evaluated once. Largest label budget = {sizes[-1]} frames.", "",
           "| Method | Trainable params | mIoU | Macro-F1 | Pixel acc | Boundary acc | ECE |", "|---|---|---|---|---|---|---|"]
    for m in methods:
        key = (m, sizes[-1]) if (m, sizes[-1]) in g else (m, sizes[0])
        rr = g[key]
        cells = [fmt(*ms([r[k] for r in rr])) for k in ("mIoU", "macro_f1", "pixel_acc", "boundary_acc", "ece")]
        md.append(f"| {m} | {rr[0]['params']:,} | " + " | ".join(cells) + " |")
    md += ["", "### Label efficiency (mIoU vs. number of labelled training frames)", "",
           "| Method | " + " | ".join(f"N={n}" for n in sizes) + " |", "|---|" + "---|" * len(sizes)]
    for m in methods:
        md.append(f"| {m} | " + " | ".join(fmt(*ms([r["mIoU"] for r in g[(m, n)]])) if (m, n) in g else "(same, no training)"
                                           for n in sizes) + " |")
    names = ["gravel_road", "grass", "tall_grass", "rubble", "water", "mud", "trench", "bushes", "rock"]
    md += ["", f"### Per-class IoU at N={sizes[-1]} (seed-mean)", "", "| Method | " + " | ".join(names) + " |",
           "|---|" + "---|" * len(names)]
    for m in methods:
        rr = g[(m, sizes[-1])] if (m, sizes[-1]) in g else g[(m, sizes[0])]
        pc = np.mean([r["per_class_iou"] for r in rr], 0)
        md.append(f"| {m} | " + " | ".join(f"{v:.2f}" for v in pc) + " |")

    fig, ax = plt.subplots(figsize=(5.6, 3.4), dpi=150)
    ci = 0
    for m in methods:
        if (m, sizes[-1]) in g:
            mu = [ms([r["mIoU"] for r in g[(m, n)]])[0] for n in sizes]
            sd = [ms([r["mIoU"] for r in g[(m, n)]])[1] for n in sizes]
            c = SERIES[ci % 8]; ci += 1
            ax.errorbar(sizes, mu, yerr=sd, color=c, lw=2, marker="o", ms=5, capsize=2, label=m)
        else:
            v = g[(m, sizes[0])][0]["mIoU"]
            ax.axhline(v, color=INK2 if "zero" in m else "#9c9c9c", lw=1.4, ls="--" if "zero" in m else ":", label=m)
    ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels([str(s) for s in sizes]); ax.minorticks_off()
    ax.set_xlabel("Labelled training frames"); ax.set_ylabel("Test mIoU (9 terrain classes)")
    ax.set_title("Open-vocabulary terrain segmentation vs. label budget (proxy backbones)", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, loc="lower right", ncol=1)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fusion", "fig_label_efficiency.png")); plt.close(fig)

    # ------------------------------------------------------- open vocab
    u = load("fusion/exp_open_vocab_unseen_mud.json")
    md += ["", "## Open-vocabulary generalisation - 'mud' removed from all fusion-training labels", "",
           "Queried at test time with the prompt *\"unstable muddy terrain\"*.", "",
           "| Method | Unseen-class IoU (mud) | Mud recall | Mud precision | mIoU (8 seen classes) |", "|---|---|---|---|---|"]
    for r in u:
        md.append(f"| {r['method']} | {r['mud_iou']:.3f} | {r['mud_recall']:.3f} | {r['mud_precision']:.3f} | {r['mIoU_seen']:.3f} |")

    sv = os.path.join(RESULTS, "fusion/exp_open_vocab_seen_softmax.json")
    if os.path.exists(sv):
        md += ["", "### Mitigation: seen-vocabulary softmax during training (N=96, seed 0)", "",
               "| Held-out class | Method | Training loss | Unseen-class IoU | Unseen recall | mIoU (seen classes) |",
               "|---|---|---|---|---|---|"]
        for r in load("fusion/exp_open_vocab_seen_softmax.json"):
            md.append(f"| {r['held_out']} | {r['method']} | {r['training_loss']} | {r['unseen_iou']:.3f} | "
                      f"{r['unseen_recall']:.3f} | {r['mIoU_seen']:.3f} |")

    # ------------------------------------------------------------ Exp 4
    pj = load("mapping/exp4a_projection.json")
    pix = [r for r in pj if "depth_noise_k" in r]
    obj = [r for r in pj if "object" in r]
    gg = defaultdict(list)
    for r in pix:
        gg[(r["depth_noise_k"], r["rot_noise_deg"], r["trans_noise_m"])].append(r)
    md += ["", "## Experiment 4a - 2D-to-3D projection error (metres, per pixel, map frame)", "",
           "Depth noise model sigma_z = k * z^2; pose noise = per-axis Gaussian rotation (deg) / translation (m).", "",
           "| k | Pose noise (deg / m) | Mean | Median | P90 | Median 0-3 m | Median 3-6 m | Median 6-10 m | Median 10-25 m |",
           "|---|---|---|---|---|---|---|---|---|"]
    for key, rr in sorted(gg.items()):
        f = lambda k: np.nanmean([r[k] for r in rr if r.get(k) is not None]) if any(r.get(k) is not None for r in rr) else float("nan")
        md.append(f"| {key[0]} | {key[1]} / {key[2]} | {f('mean'):.3f} | {f('median'):.3f} | {f('p90'):.3f} | "
                  f"{f('median_0-3m'):.3f} | {f('median_3-6m'):.3f} | {f('median_6-10m'):.3f} | {f('median_10-25m'):.3f} |")
    if obj:
        for cls in ("rock", "bushes"):
            o = [r for r in obj if r["object"] == cls]
            if o:
                e = np.array([r["centroid_err"] for r in o]); rg = np.array([r["range_m"] for r in o])
                md.append(f"\nObject centroid error ({cls}, n={len(o)} mask instances, median range {np.median(rg):.1f} m, k=0.0025): "
                          f"median **{np.median(e):.3f} m**, P90 {np.percentile(e, 90):.3f} m")
    fig, ax = plt.subplots(figsize=(4.6, 3.0), dpi=150)
    for i, pose in enumerate(sorted({(k[1], k[2]) for k in gg})):
        ks = sorted({k[0] for k in gg})
        ax.plot(ks, [np.mean([r["median"] for r in gg[(k, *pose)]]) for k in ks], color=SERIES[i], lw=2, marker="o", ms=5,
                label=f"pose noise {pose[0]}° / {pose[1]} m")
    ax.set_xlabel("Depth-noise coefficient k  (σ = k·z²)"); ax.set_ylabel("Median 3-D error (m)")
    ax.set_title("Back-projection error vs. depth and pose noise", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "mapping", "fig_projection_error.png")); plt.close(fig)

    mp = load("mapping/exp4b_map.json")
    gm = defaultdict(list)
    for r in mp:
        gm[(r["source"], r["fusion"])].append(r)
    srcs = list(dict.fromkeys(r["source"] for r in mp)); rules = list(dict.fromkeys(r["fusion"] for r in mp))
    md += ["", "## Experiment 4b - Semantic map quality (0.10 m grid, 3 test worlds x 60 frames, k=0.0025 depth noise)", "",
           "Map mIoU over observed cells vs. ground-truth top-down labels.", "",
           "| Semantic source | Single frame | " + " | ".join(rules) + " |", "|---|---|" + "---|" * len(rules)]
    for s in srcs:
        sf = [r["single_frame_mIoU"] for r in gm[(s, rules[0])] if r["single_frame_mIoU"] is not None]
        md.append(f"| {s} | {fmt(np.mean(sf)) if sf else '-'} | " +
                  " | ".join(fmt(np.mean([r["map_mIoU"] for r in gm[(s, ru)]])) for ru in rules) + " |")
    md.append(f"\nObserved cells per world (mean): {np.mean([r['observed_cells'] for r in gm[(srcs[0], rules[0])]]):.0f}")

    tv = load("mapping/exp4c_traversability.json")
    gt_ = defaultdict(list)
    for r in tv:
        gt_[(r["mode"], r["semantic_source"])].append(r)
    md += ["", "## Traversability - non-traversable cell detection (Bayesian map, mean of 3 worlds)", "",
           "| Estimator | Semantic source | Precision | Recall | F1 | Recall water | Recall mud | Recall trench | Recall rock | Recall bushes | Recall rubble | Tall grass wrongly lethal |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = sorted(gt_, key=lambda k: (["geometric", "semantic", "combined", "semantic_aware"].index(k[0]), k[1]))
    bars = []
    for k in order:
        rr = gt_[k]
        a = lambda key: np.mean([r[key] for r in rr if r.get(key) is not None]) if any(r.get(key) is not None for r in rr) else float("nan")
        md.append(f"| {k[0]} | {k[1]} | {a('precision'):.3f} | {a('recall'):.3f} | **{a('f1'):.3f}** | {a('recall_water'):.2f} | "
                  f"{a('recall_mud'):.2f} | {a('recall_trench'):.2f} | {a('recall_rock'):.2f} | {a('recall_bushes'):.2f} | "
                  f"{a('recall_rubble'):.2f} | {a('false_lethal_tall_grass'):.2f} |")
        bars.append((f"{k[0]}" + ("" if k[1] == "-" else f"\n({k[1]})"), a("f1")))
    src_order = ["CLIP only (zero-shot)", "DINOv2 only", "Similarity fusion (learned)", "Cross-attention fusion",
                 "Oracle (GT labels)"]
    modes = [("semantic", "Semantic only"), ("combined", "Geometric OR semantic"),
             ("semantic_aware", "Semantic-aware (compliance)")]
    f1 = lambda k: np.mean([r["f1"] for r in gt_[k]])
    fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=150)
    y = np.arange(len(src_order)); h = 0.26
    for j, (mo, lab) in enumerate(modes):
        vals = [f1((mo, s_)) for s_ in src_order]
        ax.barh(y + (j - 1) * h, vals, h * 0.9, color=SERIES[j], label=lab)
        for yi, v in zip(y, vals):
            ax.text(v + 0.01, yi + (j - 1) * h, f"{v:.2f}", va="center", fontsize=6, color=INK)
    ax.axvline(f1(("geometric", "-")), color=INK2, ls="--", lw=1.2, label="Geometric only")
    ax.set_yticks(y); ax.set_yticklabels(src_order, fontsize=7); ax.invert_yaxis()
    ax.set_xlim(0, 1.05); ax.set_xlabel("F1, non-traversable cells (mean of 3 worlds)"); ax.grid(axis="y", visible=False)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2)
    ax.set_title("Traversability F1 by semantic source and estimator", fontsize=9, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "mapping", "fig_traversability_f1.png")); plt.close(fig)

    t = load("mapping/timing_cpu.json")
    md += ["", "### Per-frame CPU timing of the mapping stack (2 vCPU, no GPU)", "", "| Stage | Mean (ms) |", "|---|---|"]
    for k, v in t.items():
        md.append(f"| {k} | {v['mean_ms']:.1f} |")

    # ------------------------------------------------------------ Exp 5
    d5 = load("deployment/exp5_fusion_latency_cpu.json")
    md += ["", "## Experiment 5 - Fusion-head deployment (CPU, 2 threads, batch 1, median of 30 runs)", "",
           "| Config | Method | Params | Torch FP32 (ms) | Torch BF16 (ms) | ORT FP32 (ms) | ORT INT8 (ms) | ONNX max abs diff | INT8 argmax agreement | BF16 argmax agreement | ONNX FP32 / INT8 size (MB) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in d5:
        g2 = lambda k, d=2: (f"{r[k]:.{d}f}" if isinstance(r.get(k), (int, float)) else "n/a")
        md.append(f"| {r['config']} | {r['method']} | {r['params']:,} | {g2('torch_fp32_ms')} | {g2('torch_bf16_ms')} | "
                  f"{g2('ort_fp32_ms')} | {g2('ort_int8_ms')} | {g2('onnx_max_abs_diff', 6)} | {g2('int8_argmax_agreement', 3)} | "
                  f"{g2('bf16_argmax_agreement', 3)} | {g2('onnx_fp32_MB')} / {g2('onnx_int8_MB')} |")
    real = [r for r in d5 if r["config"].startswith("real")]
    fig, ax = plt.subplots(figsize=(5.6, 3.5), dpi=150)
    y = np.arange(len(real)); h = 0.26
    for j, (k, lab) in enumerate([("torch_fp32_ms", "PyTorch FP32"), ("ort_fp32_ms", "ONNX Runtime FP32"), ("ort_int8_ms", "ONNX Runtime INT8")]):
        vals = [r.get(k, np.nan) for r in real]
        ax.barh(y + (j - 1) * h, vals, h * 0.9, color=SERIES[j], label=lab)
    ax.set_yticks(y); ax.set_yticklabels([r["method"] for r in real], fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("Latency per frame (ms)"); ax.grid(axis="y", visible=False); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3)
    ax.set_title("Fusion-head latency at real DINOv2-S / CLIP-B/16 dims (2-core CPU)", fontsize=9, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "deployment", "fig_fusion_latency.png")); plt.close(fig)

    with open(os.path.join(RESULTS, "RESULTS_TABLES.md"), "w") as f:
        f.write("# Auto-generated result tables\n\nGenerated by `experiments/make_report.py` from the JSON files in this folder.\n\n")
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

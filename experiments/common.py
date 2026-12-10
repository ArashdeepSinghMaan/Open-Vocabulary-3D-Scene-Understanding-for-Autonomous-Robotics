"""Shared experiment utilities: synthetic dataset generation/caching, seeding, logging."""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from simulation.terrain_sim import default_camera, make_world, random_pose, render  # noqa: E402

DATA = os.path.join(ROOT, "data", "synthetic")
RESULTS = os.path.join(ROOT, "results")

SPLITS = {
    # name: (world seeds, frames per world)
    "pretrain": (list(range(100, 112)), 25),  # disjoint worlds used only to train the CLIP-like proxy
    "train": (list(range(0, 8)), 12),
    "test": (list(range(50, 55)), 12),
}


def seed_all(s: int = 0):
    np.random.seed(s); torch.manual_seed(s)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def build_split(name: str, force: bool = False) -> dict:
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, f"{name}.npz")
    if os.path.exists(path) and not force:
        d = np.load(path)
        return {k: d[k] for k in d.files}
    seeds, n = SPLITS[name]
    cam = default_camera()
    rgb, lab, dep, pose, wid = [], [], [], [], []
    for s in seeds:
        w = make_world(s)
        rng = np.random.default_rng(10_000 + s)
        for _ in range(n):
            f = render(w, cam, random_pose(w, rng), rng)
            rgb.append(f.rgb); lab.append(f.labels.astype(np.int8)); dep.append(f.depth.astype(np.float16))
            pose.append(f.T_map_cam); wid.append(s)
        log(f"  split {name}: world {s} done")
    d = dict(rgb=np.stack(rgb), labels=np.stack(lab), depth=np.stack(dep), pose=np.stack(pose), world=np.array(wid))
    np.savez_compressed(path, **d)
    return d


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

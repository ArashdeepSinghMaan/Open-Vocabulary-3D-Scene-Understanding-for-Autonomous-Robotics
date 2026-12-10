"""2.5-D semantic-geometric grid map (elevation + class evidence per cell).

Each cell stores
    elevation (mean, variance, min, max) of points falling in the cell,
    class evidence (K,) accumulated with a pluggable temporal-fusion rule,
    optional mean semantic embedding (D,),
    observation count and last-seen frame.
This mirrors the per-cell record in the design spec:
    {position, semantic_embedding, terrain_class, confidence, traversability_score, observation_count}
All updates are vectorised with ``np.add.at``/``bincount`` so a 300k-point frame
integrates in tens of milliseconds on a CPU.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .temporal_fusion import FUSION_RULES, TemporalFusion


@dataclass
class GridSpec:
    x_min: float
    y_min: float
    size_x: float
    size_y: float
    resolution: float

    @property
    def shape(self) -> tuple[int, int]:  # (rows=y, cols=x)
        return int(np.ceil(self.size_y / self.resolution)), int(np.ceil(self.size_x / self.resolution))

    def world_to_cell(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = np.floor((xy[:, 0] - self.x_min) / self.resolution).astype(np.int64)
        r = np.floor((xy[:, 1] - self.y_min) / self.resolution).astype(np.int64)
        h, w = self.shape
        ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        return r, c, ok

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        h, w = self.shape
        xs = self.x_min + (np.arange(w) + 0.5) * self.resolution
        ys = self.y_min + (np.arange(h) + 0.5) * self.resolution
        return np.meshgrid(xs, ys)


class SemanticGridMap:
    def __init__(self, spec: GridSpec, num_classes: int, fusion: str | TemporalFusion = "bayesian",
                 embed_dim: int = 0):
        self.spec, self.K = spec, num_classes
        h, w = spec.shape
        self.count = np.zeros((h, w), np.int32)
        self.z_sum = np.zeros((h, w))
        self.z_sq = np.zeros((h, w))
        self.z_min = np.full((h, w), np.inf)
        self.z_max = np.full((h, w), -np.inf)
        self.fusion = FUSION_RULES[fusion]() if isinstance(fusion, str) else fusion
        self.evidence = self.fusion.init_state((h, w, num_classes))
        self.embed = np.zeros((h, w, embed_dim), np.float32) if embed_dim else None
        self.frames_seen = np.zeros((h, w), np.int32)
        self.last_seen = np.full((h, w), -1, np.int32)
        self.frame = 0

    # --------------------------------------------------------------- update
    def integrate(self, xyz: np.ndarray, probs: np.ndarray | None = None, labels: np.ndarray | None = None,
                  confidence: np.ndarray | None = None, embeddings: np.ndarray | None = None) -> None:
        """Integrate one frame of map-frame points with per-point semantics."""
        r, c, ok = self.spec.world_to_cell(xyz[:, :2])
        r, c, z = r[ok], c[ok], xyz[ok, 2]
        flat = r * self.spec.shape[1] + c
        n = self.count.size
        cnt = np.bincount(flat, minlength=n).reshape(self.count.shape)
        self.count += cnt
        self.z_sum += np.bincount(flat, z, n).reshape(self.count.shape)
        self.z_sq += np.bincount(flat, z * z, n).reshape(self.count.shape)
        np.minimum.at(self.z_min.reshape(-1), flat, z)
        np.maximum.at(self.z_max.reshape(-1), flat, z)

        if probs is None and labels is not None:
            probs = np.eye(self.K, dtype=np.float32)[labels[ok]]
        elif probs is not None:
            probs = probs[ok]
        if probs is not None:
            conf = np.ones(len(flat)) if confidence is None else confidence[ok]
            # average per-cell observation of this frame -> one measurement per cell per frame
            frame_p = np.zeros((n, self.K))
            np.add.at(frame_p, flat, probs * conf[:, None])
            wsum = np.bincount(flat, conf, n)
            seen = wsum > 0
            frame_p[seen] /= wsum[seen, None]
            frame_conf = np.zeros(n)
            frame_conf[seen] = wsum[seen] / np.maximum(1, np.bincount(flat, minlength=n)[seen])
            self.evidence = self.fusion.update(self.evidence.reshape(n, self.K), frame_p, frame_conf, seen,
                                               self.frame).reshape(*self.spec.shape, self.K)
            self.frames_seen.reshape(-1)[seen] += 1
            self.last_seen.reshape(-1)[seen] = self.frame
        if embeddings is not None and self.embed is not None:
            e = self.embed.reshape(n, -1)
            acc = np.zeros_like(e)
            np.add.at(acc, flat, embeddings[ok])
            m = cnt.reshape(-1) > 0
            tot = self.count.reshape(-1)
            w_new = cnt.reshape(-1)[m] / tot[m]
            e[m] = (1 - w_new[:, None]) * e[m] + w_new[:, None] * acc[m] / cnt.reshape(-1)[m, None]
        self.frame += 1

    # --------------------------------------------------------------- queries
    @property
    def observed(self) -> np.ndarray:
        return self.count > 0

    @property
    def elevation(self) -> np.ndarray:
        e = np.full(self.count.shape, np.nan)
        m = self.observed
        e[m] = self.z_sum[m] / self.count[m]
        return e

    @property
    def elevation_var(self) -> np.ndarray:
        v = np.full(self.count.shape, np.nan)
        m = self.observed
        mu = self.z_sum[m] / self.count[m]
        v[m] = np.maximum(0, self.z_sq[m] / self.count[m] - mu ** 2)
        return v

    def class_probs(self) -> np.ndarray:
        return self.fusion.probabilities(self.evidence)

    def labels(self, unknown: int = -1) -> np.ndarray:
        lab = self.class_probs().argmax(-1)
        lab[self.frames_seen == 0] = unknown
        return lab

    def confidence(self) -> np.ndarray:
        p = self.class_probs()
        c = p.max(-1)
        c[self.frames_seen == 0] = 0
        return c

    def cell_records(self, traversability: np.ndarray | None = None, class_names=None, max_cells: int | None = None):
        """Export observed cells as the per-cell dictionaries described in the design document."""
        xs, ys = self.spec.cell_centers()
        lab, conf, elev = self.labels(), self.confidence(), self.elevation
        idx = np.argwhere(self.observed)
        if max_cells:
            idx = idx[:max_cells]
        out = []
        for r, c in idx:
            out.append({
                "position": [float(xs[r, c]), float(ys[r, c]), float(elev[r, c])],
                "semantic_embedding": None if self.embed is None else self.embed[r, c].tolist(),
                "terrain_class": (class_names[lab[r, c]] if class_names is not None and lab[r, c] >= 0 else int(lab[r, c])),
                "confidence": float(conf[r, c]),
                "traversability_score": None if traversability is None else float(traversability[r, c]),
                "observation_count": int(self.frames_seen[r, c]),
            })
        return out

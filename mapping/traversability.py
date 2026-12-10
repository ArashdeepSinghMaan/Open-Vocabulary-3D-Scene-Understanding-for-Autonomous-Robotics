"""Traversability estimation from a semantic-geometric grid map.

cost in [0,1] per cell; 1 = lethal. Three estimators are provided so their
contribution can be ablated:

* geometric  - slope, roughness, step height and negative-obstacle depth
* semantic   - expected class cost  E_k[cost_k] = sum_k p_k cost_k
* combined   - probabilistic OR  1 - (1-c_geo)(1-c_sem)  (default), or max
* semantic_aware - combined, but the geometric cost is first discounted by the expected
                   class *compliance* (deformable vegetation such as tall grass yields under
                   the robot, so its height/roughness is not an obstacle):
                   c_geo' = c_geo * (1 - sum_k p_k compliance_k)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


@dataclass
class TraversabilityConfig:
    max_slope_deg: float = 25.0
    max_step: float = 0.15  # m, within the robot footprint window
    max_roughness: float = 0.06  # m, std of elevation residual
    max_depression: float = 0.12  # m below local ground reference -> negative obstacle
    footprint: float = 0.30  # m, window for step / roughness
    ground_window: float = 1.5  # m, window for the local ground reference (negative obstacles)
    lethal_threshold: float = 0.5
    combine: str = "prob_or"  # or "max"


def _nan_mean_filter(x: np.ndarray, size: int) -> np.ndarray:
    m = np.isfinite(x)
    num = ndi.uniform_filter(np.where(m, x, 0.0), size)
    den = ndi.uniform_filter(m.astype(float), size)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-6, num / den, np.nan)


def fill_nan(x: np.ndarray, size: int = 5, iters: int = 3) -> np.ndarray:
    y = x.copy()
    for _ in range(iters):
        m = ~np.isfinite(y)
        if not m.any():
            break
        y[m] = _nan_mean_filter(y, size)[m]
    return y


def geometric_features(elev: np.ndarray, z_min: np.ndarray, z_max: np.ndarray, res: float,
                       cfg: TraversabilityConfig) -> dict[str, np.ndarray]:
    known = np.isfinite(elev)
    filled = fill_nan(elev, 5, 4)
    filled = np.where(np.isfinite(filled), filled, np.nanmedian(elev) if known.any() else 0.0)
    fp = max(3, int(round(cfg.footprint / res)) | 1)
    smooth = _nan_mean_filter(np.where(known, elev, np.nan), fp)
    smooth = np.where(np.isfinite(smooth), smooth, filled)
    gy, gx = np.gradient(smooth, res)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    resid = np.where(known, elev - smooth, np.nan)
    rough = np.sqrt(np.maximum(_nan_mean_filter(resid ** 2, fp), 0))
    # step height from per-cell *mean* elevation (robust to single noisy returns; raw z_min/z_max
    # extremes are dominated by depth noise at range)
    zmx = np.where(known, elev, -np.inf)
    zmn = np.where(known, elev, np.inf)
    step = ndi.maximum_filter(zmx, fp) - ndi.minimum_filter(zmn, fp)
    step = np.where(np.isfinite(step), step, 0.0)
    gw = max(5, int(round(cfg.ground_window / res)) | 1)
    ground_ref = ndi.median_filter(filled, size=gw)
    depression = np.clip(ground_ref - filled, 0, None)
    return {"slope": slope, "roughness": np.nan_to_num(rough), "step": step,
            "depression": depression, "known": known}


def geometric_cost(feat: dict[str, np.ndarray], cfg: TraversabilityConfig) -> np.ndarray:
    c = np.maximum.reduce([feat["slope"] / cfg.max_slope_deg, feat["step"] / cfg.max_step,
                           feat["roughness"] / cfg.max_roughness, feat["depression"] / cfg.max_depression])
    # soft cost: 0 at flat, 0.5 at the limit, ->1 above
    return np.clip(0.5 * c, 0, 1)


def semantic_cost(class_probs: np.ndarray, class_costs: np.ndarray) -> np.ndarray:
    return np.clip(class_probs @ class_costs, 0, 1)


def combine_costs(geo: np.ndarray, sem: np.ndarray, mode: str = "prob_or") -> np.ndarray:
    if mode == "max":
        return np.maximum(geo, sem)
    return 1 - (1 - geo) * (1 - sem)


class TraversabilityEstimator:
    def __init__(self, class_costs: np.ndarray, cfg: TraversabilityConfig | None = None,
                 compliance: np.ndarray | None = None):
        self.class_costs = np.asarray(class_costs, float)
        self.compliance = np.zeros_like(self.class_costs) if compliance is None else np.asarray(compliance, float)
        self.cfg = cfg or TraversabilityConfig()

    def __call__(self, grid_map, mode: str = "combined") -> dict[str, np.ndarray]:
        cfg = self.cfg
        feat = geometric_features(grid_map.elevation, grid_map.z_min, grid_map.z_max, grid_map.spec.resolution, cfg)
        geo = geometric_cost(feat, cfg)
        sem = semantic_cost(grid_map.class_probs(), self.class_costs)
        seen = grid_map.frames_seen > 0
        sem = np.where(seen, sem, 0.0)
        if mode == "semantic_aware":
            comp = np.where(seen, grid_map.class_probs() @ self.compliance, 0.0)
            geo_eff = geo * (1 - np.clip(comp, 0, 1))
        cost = {"geometric": lambda: geo, "semantic": lambda: sem,
                "combined": lambda: combine_costs(geo, sem, cfg.combine),
                "semantic_aware": lambda: combine_costs(geo_eff, sem, cfg.combine)}[mode]()
        known = feat["known"]
        return {"cost": np.where(known, cost, np.nan), "lethal": known & (cost >= cfg.lethal_threshold),
                "known": known, "geometric": geo, "semantic": sem, **feat}


def to_nav2_occupancy(cost: np.ndarray, lethal_threshold: float = 0.5) -> np.ndarray:
    """nav_msgs/OccupancyGrid data: -1 unknown, 0..99 scaled cost, 100 lethal (row-major, int8)."""
    out = np.full(cost.shape, -1, np.int8)
    k = np.isfinite(cost)
    out[k] = np.clip(np.round(cost[k] / lethal_threshold * 99), 0, 99).astype(np.int8)
    out[k & (cost >= lethal_threshold)] = 100
    return out

"""Procedural off-road terrain world + RGB-D renderer with dense ground truth.

Used as a controlled, fully-labelled benchmark (semantics, metric geometry,
camera poses, traversability) for the fusion, 3-D projection, mapping and
traversability experiments. Classes are designed so that geometry alone and
appearance alone are each insufficient:

  * water / mud are geometrically flat but not traversable   (needs semantics)
  * tall grass is geometrically bumpy but traversable          (needs semantics)
  * gravel vs mud vs rubble share similar colours              (needs texture/context)
  * trenches are negative obstacles, partially self-occluded   (needs geometry)
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np

from geometry.camera_model import PinholeCamera
from geometry.coordinate_transform import camera_pose_in_map

HERE = os.path.dirname(os.path.abspath(__file__))

# name, prompt, semantic cost prior, display colour, traversable (ground truth)
CLASSES = [
    ("gravel_road", "traversable gravel road", 0.05, (170, 160, 140), True),
    ("grass", "short green grass field", 0.10, (90, 150, 60), True),
    ("tall_grass", "tall soft grass", 0.25, (150, 190, 70), True),
    ("rubble", "loose stones and rubble", 0.85, (200, 120, 60), False),
    ("water", "deep water puddle", 1.00, (40, 110, 220), False),
    ("mud", "unstable muddy terrain", 0.90, (120, 70, 30), False),
    ("trench", "negative obstacle or trench", 1.00, (220, 40, 40), False),
    ("bushes", "dense vegetation", 1.00, (20, 80, 30), False),
    ("rock", "a large rock", 1.00, (130, 130, 130), False),
]
NAMES = [c[0] for c in CLASSES]
PROMPTS = [c[1] for c in CLASSES]
COSTS = np.array([c[2] for c in CLASSES])
PALETTE = np.array([c[3] for c in CLASSES], np.uint8)
TRAVERSABLE = np.array([c[4] for c in CLASSES])
K = len(CLASSES)
# a-priori compliance (how much a class yields under a ground robot): only tall grass is deformable
COMPLIANCE = np.array([1.0 if n == "tall_grass" else 0.0 for n in NAMES]) * 0.8

# base albedo (RGB 0-1), texture contrast, texture scale in cells, colour jitter
_APPEAR = {
    "gravel_road": ((0.52, 0.48, 0.42), 0.22, 1.0, 0.04),
    "grass": ((0.30, 0.45, 0.18), 0.18, 2.0, 0.05),
    "tall_grass": ((0.42, 0.50, 0.22), 0.35, 0.7, 0.05),
    "rubble": ((0.50, 0.45, 0.40), 0.40, 3.0, 0.05),
    "water": ((0.40, 0.45, 0.50), 0.05, 12.0, 0.04),
    "mud": ((0.38, 0.30, 0.22), 0.10, 6.0, 0.04),
    "trench": ((0.33, 0.27, 0.21), 0.15, 2.0, 0.04),
    "bushes": ((0.16, 0.30, 0.12), 0.35, 1.5, 0.04),
    "rock": ((0.47, 0.45, 0.43), 0.20, 4.0, 0.04),
}


def _lib():
    so = os.path.join(HERE, "_raycast.so")
    src = os.path.join(HERE, "raycast.c")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.check_call(["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC",
                               src, "-o", so])
    lib = ctypes.CDLL(so)
    f = ctypes.POINTER(ctypes.c_float)
    d = ctypes.POINTER(ctypes.c_double)
    lib.raycast.argtypes = [f, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                            ctypes.c_float, d, d, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, f, f]
    return lib


_LIB = None


def smooth_noise(rng, shape, sigma_cells, amp=1.0):
    n = rng.standard_normal(shape).astype(np.float32)
    if sigma_cells > 0.3:
        n = cv2.GaussianBlur(n, (0, 0), sigma_cells)
    n /= n.std() + 1e-9
    return n * amp


@dataclass
class World:
    height: np.ndarray  # (R,C) float32 metres
    labels: np.ndarray  # (R,C) int
    albedo: np.ndarray  # (R,C,3) float32 0-1 (shaded)
    x0: float
    y0: float
    res: float
    seed: int

    @property
    def size(self):
        return self.height.shape[1] * self.res, self.height.shape[0] * self.res

    def cell(self, x, y):
        c = np.clip(((x - self.x0) / self.res).astype(int), 0, self.height.shape[1] - 1)
        r = np.clip(((y - self.y0) / self.res).astype(int), 0, self.height.shape[0] - 1)
        return r, c

    def height_at(self, x, y):
        r, c = self.cell(np.atleast_1d(x), np.atleast_1d(y))
        return self.height[r, c]

    def gt_traversable(self) -> np.ndarray:
        return TRAVERSABLE[self.labels]


def _blob(rng, shape, center, radius, res, irregularity=0.35):
    """Irregular blob mask (distorted ellipse) in a local window. Returns (mask, signed-distance-ish field)."""
    rr, cc = np.mgrid[0:shape[0], 0:shape[1]]
    ang = rng.uniform(0, np.pi)
    ax = radius * rng.uniform(0.6, 1.4)
    ay = radius * rng.uniform(0.5, 1.0)
    dy, dx = (rr - center[0]) * res, (cc - center[1]) * res
    u = dx * np.cos(ang) + dy * np.sin(ang)
    v = -dx * np.sin(ang) + dy * np.cos(ang)
    rho = np.sqrt((u / ax) ** 2 + (v / ay) ** 2)
    rho = rho + irregularity * smooth_noise(rng, shape, max(2, radius / res / 4), 1.0) * 0.3
    return rho < 1.0, rho


def make_world(seed: int, size_m: float = 24.0, res: float = 0.02) -> World:
    rng = np.random.default_rng(seed)
    n = int(size_m / res)
    shape = (n, n)
    base = smooth_noise(rng, shape, 4.0 / res, 0.25) + smooth_noise(rng, shape, 1.2 / res, 0.05)
    lab = np.full(shape, NAMES.index("grass"), np.int32)
    h = base.copy()
    rr, cc = np.mgrid[0:n, 0:n]

    # winding gravel road through the middle (robot spawn corridor)
    phase, amp, wl = rng.uniform(0, 6.28), rng.uniform(1.0, 3.0), rng.uniform(10, 20)
    road_c = n / 2 + (amp / res) * np.sin(2 * np.pi * rr * res / wl + phase)
    road_w = rng.uniform(1.6, 2.4) / res
    road = np.abs(cc - road_c) < road_w / 2
    lab[road] = NAMES.index("gravel_road")
    h = np.where(road, cv2.GaussianBlur(base, (0, 0), 0.5 / res), h)

    def place(name, count, rmin, rmax, avoid_road=True):
        nonlocal h
        k = NAMES.index(name)
        for _ in range(count):
            for _try in range(20):
                r0, c0 = rng.integers(int(1 / res), n - int(1 / res), 2)
                if not avoid_road or abs(c0 - road_c[r0, 0]) > road_w * 0.5 + rmax / res:
                    break
            rad = rng.uniform(rmin, rmax)
            win = int(rad * 2.2 / res)
            r_lo, r_hi = max(0, r0 - win), min(n, r0 + win)
            c_lo, c_hi = max(0, c0 - win), min(n, c0 + win)
            sub = (slice(r_lo, r_hi), slice(c_lo, c_hi))
            m, rho = _blob(rng, (r_hi - r_lo, c_hi - c_lo), (r0 - r_lo, c0 - c_lo), rad, res)
            ls = lab[sub]
            hs = h[sub]
            if name == "tall_grass":
                bump = 0.18 + 0.12 * np.clip(smooth_noise(rng, m.shape, 1.0, 1), -1.5, 1.5) / 1.5
                hs[m] = hs[m] + np.clip((1 - rho[m]) * 4, 0, 1) * bump[m]
            elif name == "rubble":
                stones = np.clip(smooth_noise(rng, m.shape, 3.0, 1.0), 0, None) * 0.08 + \
                         np.clip(smooth_noise(rng, m.shape, 1.2, 1.0), 0, None) * 0.03
                hs[m] = hs[m] + stones[m]
            elif name in ("water", "mud"):
                lvl = np.percentile(hs[m], 30) if m.any() else 0
                hs[m] = lvl + (0.0 if name == "water" else 0.004 * smooth_noise(rng, m.shape, 2, 1)[m])
            elif name == "trench":
                depth = rng.uniform(0.4, 0.7)
                prof = np.clip((1 - rho) * 3, 0, 1)
                hs[m] = hs[m] - depth * prof[m]
            elif name == "bushes":
                prof = np.clip((1 - rho) * 3, 0, 1) ** 0.5
                hs[m] = hs[m] + (rng.uniform(0.6, 1.0) + 0.15 * smooth_noise(rng, m.shape, 2, 1)[m]) * prof[m]
            elif name == "rock":
                prof = np.sqrt(np.clip(1 - rho ** 2, 0, 1))
                hs[m] = hs[m] + rng.uniform(0.35, 0.8) * prof[m] + 0.02 * smooth_noise(rng, m.shape, 2, 1)[m]
            ls[m] = k
            h[sub], lab[sub] = hs, ls

    place("tall_grass", rng.integers(4, 8), 1.0, 2.5)
    place("mud", rng.integers(3, 6), 0.8, 2.0)
    place("water", rng.integers(3, 6), 0.8, 2.0)
    place("rubble", rng.integers(3, 6), 0.8, 1.8)
    place("trench", rng.integers(2, 4), 0.6, 1.2)
    place("bushes", rng.integers(4, 7), 0.6, 1.4)
    place("rock", rng.integers(5, 9), 0.25, 0.6)
    # some mud / puddles on the road itself (semantic-only hazards on the robot's path)
    for name in ("mud", "water"):
        k = NAMES.index(name)
        for _ in range(rng.integers(1, 3)):
            r0 = rng.integers(int(2 / res), n - int(2 / res))
            c0 = int(road_c[r0, 0])
            m, rho = _blob(rng, shape, (r0, c0), rng.uniform(0.5, 0.9), res)
            m &= road
            lab[m] = k
            if m.any():
                h[m] = np.percentile(h[m], 30)

    albedo = _albedo(rng, lab, h, res)
    return World(h.astype(np.float32), lab, albedo, -size_m / 2, -size_m / 2, res, seed)


def _albedo(rng, lab, h, res):
    shape = lab.shape
    alb = np.zeros((*shape, 3), np.float32)
    for name, (col, contrast, scale, jitter) in _APPEAR.items():
        k = NAMES.index(name)
        m = lab == k
        if not m.any():
            continue
        c = np.array(col) + rng.normal(0, jitter, 3)
        tex = smooth_noise(rng, shape, scale, 1.0)
        tex2 = smooth_noise(rng, shape, scale * 6, 1.0)
        val = 1 + contrast * np.clip(tex, -2.5, 2.5) + 0.08 * tex2
        alb[m] = np.clip(c[None] * val[m, None], 0, 1)
    # Lambertian shading from the height-field normals
    gy, gx = np.gradient(cv2.GaussianBlur(h, (0, 0), 1.0), res)
    nrm = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    sun = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), 1.0]); sun /= np.linalg.norm(sun)
    shade = 0.45 + 0.65 * np.clip(nrm @ sun, 0, 1)
    water = lab == NAMES.index("water")
    shade[water] = 1.0  # flat specular-ish surface
    return np.clip(alb * shade[..., None], 0, 1).astype(np.float32)


@dataclass
class Frame:
    rgb: np.ndarray  # (H,W,3) uint8
    depth: np.ndarray  # (H,W) float32 optical depth, inf = sky
    labels: np.ndarray  # (H,W) int, -1 = sky
    hit: np.ndarray  # (H,W,3) world hit points
    T_map_cam: np.ndarray
    cam: PinholeCamera


def render(world: World, cam: PinholeCamera, T_map_cam: np.ndarray, rng=None, max_range: float = 25.0,
           photometric_jitter: bool = True) -> Frame:
    global _LIB
    if _LIB is None:
        _LIB = _lib()
    H, W = cam.height, cam.width
    depth = np.empty((H, W), np.float32)
    hit = np.empty((H, W, 3), np.float32)
    hf = np.ascontiguousarray(world.height, np.float32)
    R = np.ascontiguousarray(T_map_cam[:3, :3], np.float64)
    t = np.ascontiguousarray(T_map_cam[:3, 3], np.float64)
    fp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    dp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    _LIB.raycast(fp(hf), hf.shape[0], hf.shape[1], world.x0, world.y0, world.res, float(hf.max()) + 0.01,
                 dp(R), dp(t), cam.fx, cam.fy, cam.cx, cam.cy, W, H, 0.05, max_range, fp(depth), fp(hit))
    valid = np.isfinite(depth)
    labels = np.full((H, W), -1, np.int32)
    rgb = np.zeros((H, W, 3), np.float32)
    r, c = world.cell(hit[..., 0][valid], hit[..., 1][valid])
    labels[valid] = world.labels[r, c]
    rgb[valid] = world.albedo[r, c]
    # sky gradient
    vv = np.repeat(np.linspace(0, 1, H)[:, None], W, 1)
    sky = np.stack([0.55 + 0.2 * vv, 0.70 + 0.15 * vv, 0.95 + 0 * vv], -1)
    rgb[~valid] = sky[~valid]
    # water reflects the sky a little
    wm = labels == NAMES.index("water")
    rgb[wm] = 0.6 * rgb[wm] + 0.4 * np.array([0.6, 0.72, 0.9])
    # distance haze
    d = np.where(valid, depth, max_range)
    haze = np.clip(d / (max_range * 2.5), 0, 0.35)[..., None]
    rgb = rgb * (1 - haze) + haze * np.array([0.75, 0.8, 0.88])
    rng = rng or np.random.default_rng()
    if photometric_jitter:
        gain = rng.uniform(0.75, 1.25)
        tint = 1 + rng.normal(0, 0.04, 3)
        gamma = rng.uniform(0.85, 1.15)
        rgb = np.clip(rgb * gain * tint, 0, 1) ** gamma
    img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0.6)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 2.5, img.shape).astype(np.int16), 0, 255).astype(np.uint8)
    return Frame(img, depth, labels, hit, T_map_cam, cam)


def default_camera(width: int = 448, height: int = 336, hfov: float = 90.0) -> PinholeCamera:
    return PinholeCamera.from_fov(width, height, hfov)


def robot_camera_pose(world: World, x: float, y: float, yaw: float, cam_height: float = 0.9,
                      pitch_deg: float = 18.0) -> np.ndarray:
    z = float(world.height_at(x, y)[0])
    return camera_pose_in_map(x, y, yaw, cam_height, np.deg2rad(pitch_deg), ground_z=z)


def random_pose(world: World, rng) -> np.ndarray:
    """Pose on traversable ground (prefers the road), random heading."""
    trav = world.gt_traversable()
    n = world.labels.shape[0]
    for _ in range(200):
        r, c = rng.integers(int(2 / world.res), n - int(2 / world.res), 2)
        if trav[r, c]:
            x = world.x0 + (c + 0.5) * world.res
            y = world.y0 + (r + 0.5) * world.res
            return robot_camera_pose(world, x, y, rng.uniform(-np.pi, np.pi),
                                     pitch_deg=rng.uniform(12, 24))
    raise RuntimeError("no traversable spawn")


def road_trajectory(world: World, n_frames: int, step: float = 0.35, start_frac: float = 0.15,
                    lateral: float = 0.0, pitch_deg: float = 18.0) -> list[np.ndarray]:
    """Camera poses following the road centre line (northwards, +y)."""
    lab = world.labels
    road = NAMES.index("gravel_road")
    n = lab.shape[0]
    rows = np.arange(n)
    # road centre per row from the label map (ignore hazards painted on the road)
    on = (lab == road) | (lab == NAMES.index("mud")) | (lab == NAMES.index("water"))
    centre = np.array([np.median(np.flatnonzero(on[r])) if on[r].any() else n / 2 for r in rows])
    centre = cv2.GaussianBlur(centre.astype(np.float32)[:, None], (1, 0), 25).ravel()
    poses = []
    y = world.y0 + start_frac * world.size[1]
    for _ in range(n_frames):
        r = int((y - world.y0) / world.res)
        r2 = min(n - 1, r + int(1.0 / world.res))
        x = world.x0 + (centre[r] + 0.5) * world.res + lateral
        x2 = world.x0 + (centre[r2] + 0.5) * world.res + lateral
        yaw = np.arctan2(1.0, x2 - x)
        poses.append(robot_camera_pose(world, x, y, yaw, pitch_deg=pitch_deg))
        y += step
    return poses

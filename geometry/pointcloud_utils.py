"""Point-cloud utilities (NumPy; Open3D conversion is optional)."""
from __future__ import annotations

import numpy as np


def voxel_downsample(xyz: np.ndarray, voxel: float, *attrs: np.ndarray):
    """Keep the first point per voxel. Returns (xyz, *attrs) subsets."""
    keys = np.floor(xyz / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    idx.sort()
    return (xyz[idx],) + tuple(a[idx] for a in attrs)


def fit_plane_ransac(xyz: np.ndarray, thresh: float = 0.03, iters: int = 200, seed: int = 0):
    """Returns (normal (3,), d, inlier_mask) for the plane n.x + d = 0 with most inliers."""
    rng = np.random.default_rng(seed)
    best = (None, None, np.zeros(len(xyz), bool))
    for _ in range(iters):
        p = xyz[rng.choice(len(xyz), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        nn_ = np.linalg.norm(n)
        if nn_ < 1e-9:
            continue
        n /= nn_
        d = -n @ p[0]
        inl = np.abs(xyz @ n + d) < thresh
        if inl.sum() > best[2].sum():
            best = (n, d, inl)
    return best


def to_open3d(xyz: np.ndarray, colors: np.ndarray | None = None):
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz.astype(np.float64)))
    if colors is not None:
        pc.colors = o3d.utility.Vector3dVector((colors / 255.0 if colors.max() > 1 else colors).astype(np.float64))
    return pc


def save_ply(path: str, xyz: np.ndarray, rgb: np.ndarray | None = None) -> None:
    """Minimal ASCII PLY writer (no Open3D dependency)."""
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if rgb is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        if rgb is None:
            np.savetxt(f, xyz, fmt="%.4f")
        else:
            np.savetxt(f, np.hstack([xyz, rgb]), fmt="%.4f %.4f %.4f %d %d %d")

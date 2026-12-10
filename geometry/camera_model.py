"""Pinhole camera model (optical frame: x right, y down, z forward)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PinholeCamera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float) -> "PinholeCamera":
        f = 0.5 * width / np.tan(np.deg2rad(hfov_deg) / 2)
        return cls(f, f, (width - 1) / 2, (height - 1) / 2, width, height)

    @classmethod
    def from_camera_info(cls, msg) -> "PinholeCamera":
        """Build from a ROS 2 ``sensor_msgs/CameraInfo`` message (K is row-major 3x3)."""
        k = msg.k
        return cls(k[0], k[4], k[2], k[5], msg.width, msg.height)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)

    def scaled(self, sx: float, sy: float | None = None) -> "PinholeCamera":
        """Intrinsics for an image resized by (sx, sy) (pixel-centre convention)."""
        sy = sx if sy is None else sy
        return PinholeCamera(self.fx * sx, self.fy * sy, (self.cx + 0.5) * sx - 0.5, (self.cy + 0.5) * sy - 0.5,
                             int(round(self.width * sx)), int(round(self.height * sy)))

    def project(self, pts_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N,3) camera-frame points -> (N,2) pixel coords and (N,) depth."""
        z = pts_cam[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.fx * pts_cam[:, 0] / z + self.cx
            v = self.fy * pts_cam[:, 1] / z + self.cy
        return np.stack([u, v], 1), z

    def backproject(self, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """X = (u-cx)Z/fx, Y = (v-cy)Z/fy, Z = Z."""
        x = (uv[:, 0] - self.cx) * depth / self.fx
        y = (uv[:, 1] - self.cy) * depth / self.fy
        return np.stack([x, y, depth], 1)

    def ray_directions(self) -> np.ndarray:
        """(H,W,3) un-normalised ray directions with z=1."""
        u, v = np.meshgrid(np.arange(self.width), np.arange(self.height))
        return np.stack([(u - self.cx) / self.fx, (v - self.cy) / self.fy, np.ones_like(u, float)], -1)

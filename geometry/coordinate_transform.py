"""SE(3) helpers: P_map = T_map_camera @ P_camera."""
from __future__ import annotations

import numpy as np

# camera optical frame (x right, y down, z fwd) -> robot body frame (x fwd, y left, z up)
R_BODY_OPTICAL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)


def make_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(t).reshape(3)
    return T


def invert(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_transform(R.T, -R.T @ t)


def apply(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to (N,3) points."""
    return pts @ T[:3, :3].T + T[:3, 3]


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def quat_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def transform_from_tf(tf_msg) -> np.ndarray:
    """``geometry_msgs/TransformStamped`` (from a TF2 lookup) -> 4x4 matrix."""
    tr, q = tf_msg.transform.translation, tf_msg.transform.rotation
    return make_transform(quat_to_matrix(q.x, q.y, q.z, q.w), [tr.x, tr.y, tr.z])


def camera_pose_in_map(x: float, y: float, yaw: float, cam_height: float, cam_pitch: float,
                       ground_z: float = 0.0) -> np.ndarray:
    """T_map_camera(optical) for a ground robot at (x,y,yaw) with a forward camera pitched down by cam_pitch."""
    R_map_body = rpy_to_matrix(0.0, cam_pitch, yaw)
    return make_transform(R_map_body @ R_BODY_OPTICAL, [x, y, ground_z + cam_height])

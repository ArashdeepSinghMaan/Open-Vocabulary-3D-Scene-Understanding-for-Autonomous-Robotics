import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geometry.camera_model import PinholeCamera
from geometry.coordinate_transform import apply, camera_pose_in_map, invert, make_transform, quat_to_matrix, rpy_to_matrix
from geometry.depth_projection import backproject_depth
from mapping.semantic_mapping import GridSpec, SemanticGridMap
from mapping.temporal_fusion import FUSION_RULES
from mapping.traversability import TraversabilityEstimator, to_nav2_occupancy
from models.fusion import FUSION_REGISTRY, build_fusion, resample_tokens
from models.grounding_dino.detector import cxcywh_norm_to_xyxy, match_phrase, nms


def test_project_backproject_roundtrip():
    cam = PinholeCamera.from_fov(640, 480, 90)
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-2, 2, (100, 2)), rng.uniform(0.5, 10, 100)]
    uv, z = cam.project(pts)
    assert np.allclose(cam.backproject(uv, z), pts)


def test_scaled_intrinsics_consistent():
    cam = PinholeCamera.from_fov(640, 480, 90)
    s = cam.scaled(0.5)
    p = np.array([[0.3, -0.2, 2.0]])
    uv, _ = cam.project(p)
    uv2, _ = s.project(p)
    assert np.allclose((uv + 0.5) * 0.5 - 0.5, uv2)


def test_transforms():
    R = rpy_to_matrix(0.1, -0.2, 0.7)
    assert np.allclose(R @ R.T, np.eye(3))
    T = make_transform(R, [1, 2, 3])
    p = np.random.default_rng(1).normal(size=(10, 3))
    assert np.allclose(apply(invert(T), apply(T, p)), p)
    assert np.allclose(quat_to_matrix(0, 0, np.sin(0.35), np.cos(0.35)), rpy_to_matrix(0, 0, 0.7))


def test_camera_pose_looks_forward_and_down():
    T = camera_pose_in_map(0, 0, 0.0, 1.0, np.deg2rad(20))
    fwd = T[:3, :3] @ np.array([0, 0, 1.0])  # optical z
    assert fwd[0] > 0.9 and fwd[2] < -0.3
    right = T[:3, :3] @ np.array([1.0, 0, 0])
    assert right[1] < -0.99  # optical x points to robot's right (-y)


def test_backproject_flat_ground_lands_on_plane():
    cam = PinholeCamera.from_fov(160, 120, 90)
    T = camera_pose_in_map(0, 0, 0.3, 1.0, np.deg2rad(25))
    # analytic depth of the z=0 plane for each pixel
    rays = cam.ray_directions().reshape(-1, 3) @ T[:3, :3].T
    s = -T[2, 3] / rays[:, 2]
    depth = np.where(s > 0, s, np.inf).reshape(cam.height, cam.width)
    pts = backproject_depth(depth, cam, T, max_depth=100)
    assert len(pts.xyz) > 1000
    assert np.abs(pts.xyz[:, 2]).max() < 1e-6


@pytest.mark.parametrize("rule", list(FUSION_RULES))
def test_temporal_fusion_recovers_majority(rule):
    spec = GridSpec(0, 0, 1, 1, 0.5)
    m = SemanticGridMap(spec, 3, fusion=rule)
    xyz = np.array([[0.2, 0.2, 0.0]])
    seq = [0, 0, 1, 0, 2, 0, 0] if rule != "latest" else [1, 2, 0]
    for k in seq:
        m.integrate(xyz, probs=np.eye(3)[[k]] * 0.8 + 0.2 / 3, confidence=np.ones(1))
    assert m.labels()[0, 0] == 0
    assert m.labels()[1, 1] == -1


def test_grid_elevation_stats():
    spec = GridSpec(0, 0, 2, 2, 1.0)
    m = SemanticGridMap(spec, 2)
    m.integrate(np.array([[0.5, 0.5, 1.0], [0.5, 0.5, 3.0], [1.5, 1.5, 2.0]]), labels=np.array([0, 0, 1]))
    assert m.elevation[0, 0] == pytest.approx(2.0)
    assert m.elevation_var[0, 0] == pytest.approx(1.0)
    assert m.z_max[0, 0] == 3.0 and m.z_min[0, 0] == 1.0
    assert np.isnan(m.elevation[0, 1])


def test_traversability_flags_step_and_semantics():
    res = 0.05
    spec = GridSpec(0, 0, 4, 4, res)
    m = SemanticGridMap(spec, 2)
    xs, ys = np.meshgrid(np.arange(0, 4, res / 2), np.arange(0, 4, res / 2))
    z = np.where(xs > 3.0, 0.5, 0.0)  # 0.5 m wall
    lab = np.where(ys < 1.0, 1, 0)  # class 1 = semantically lethal (e.g. water) but flat
    m.integrate(np.c_[xs.ravel(), ys.ravel(), z.ravel()], labels=lab.ravel())
    est = TraversabilityEstimator(class_costs=np.array([0.0, 1.0]))
    geo, sem, comb = est(m, "geometric"), est(m, "semantic"), est(m, "combined")
    wall_col = int(3.0 / res)
    assert geo["lethal"][40, wall_col - 1:wall_col + 1].all()
    assert not geo["lethal"][5, 10]  # flat water: geometry says ok
    assert sem["lethal"][5, 10]
    assert comb["lethal"][5, 10] and comb["lethal"][40, wall_col]
    assert not comb["lethal"][40, 20]
    occ = to_nav2_occupancy(comb["cost"])
    assert occ.dtype == np.int8 and occ.max() == 100 and occ.min() >= 0


@pytest.mark.parametrize("name", list(FUSION_REGISTRY))
def test_fusion_modules_shapes_and_grad(name):
    torch.manual_seed(0)
    dd, dc, dt, k = 48, 32, 32, 5
    hw_d, hw_c = (12, 16), (3, 4)
    f_d, f_c = torch.randn(2, 12 * 16, dd), torch.randn(2, 12, dc)
    text = torch.nn.functional.normalize(torch.randn(k, dt), dim=-1)
    m = build_fusion(name, dd, dc, dt)
    out = m(f_d, f_c, hw_d, hw_c, text)
    assert out.shape == (2, 12 * 16, k)
    if any(p.requires_grad for p in m.parameters()):
        out.logsumexp(-1).mean().backward()


def test_clip_only_is_zero_shot_identity():
    f_c = torch.nn.functional.normalize(torch.randn(1, 4, 8), dim=-1)
    m = build_fusion("clip_only", 8, 8, 8)
    z = m.embed(None, f_c, (2, 2), (2, 2))
    assert torch.allclose(z, f_c)


def test_resample_tokens():
    f = torch.arange(4.0).reshape(1, 4, 1)
    assert resample_tokens(f, (2, 2), (4, 4)).shape == (1, 16, 1)


def test_detector_utils():
    b = cxcywh_norm_to_xyxy(np.array([[0.5, 0.5, 0.2, 0.4]]), 100, 50)
    assert np.allclose(b, [[40, 15, 60, 35]])
    keep = nms(np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], float), np.array([0.9, 0.8, 0.7]))
    assert list(keep) == [0, 2]
    assert match_phrase("rubble", ["a water puddle", "loose rubble"]) == 1

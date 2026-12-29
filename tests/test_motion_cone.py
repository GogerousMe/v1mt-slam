"""Unit tests for exact projective rotation-aware background motion cone."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

M0_DIR = Path(__file__).resolve().parents[1] / "scripts" / "m0"
if str(M0_DIR) not in sys.path:
    sys.path.insert(0, str(M0_DIR))

from motion_cone import (  # noqa: E402
    compute_background_motion_cone,
    cone_direction_residual,
    spatial_pool_mt,
)


def _rot_y(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _project_static_displacement(
    u: float,
    v: float,
    depth_curr: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    rot: np.ndarray,
    trans: np.ndarray,
) -> tuple[float, float]:
    """Exact backward-negated static displacement x_curr - x_prev."""
    x_curr = np.array([(u - cx) / fx * depth_curr, (v - cy) / fy * depth_curr, depth_curr])
    x_prev = rot @ x_curr + trans
    assert x_prev[2] > 0.0
    u_prev = fx * x_prev[0] / x_prev[2] + cx
    v_prev = fy * x_prev[1] / x_prev[2] + cy
    return u - u_prev, v - v_prev


def test_pure_translation_matches_foe_exactly() -> None:
    y_grid, x_grid = np.indices((51, 80), dtype=np.float64)
    fx, fy, cx, cy = 40.0, 40.0, 40.0, 25.5
    trans = np.array([0.05, -0.02, 0.40], dtype=np.float64)
    rot = np.eye(3, dtype=np.float64)

    mid_x, mid_y, half_ang, valid = compute_background_motion_cone(
        x_grid, y_grid, fx, fy, cx, cy, rot, trans, min_depth_m=2.0
    )
    assert np.all(half_ang[valid] < 1e-6)

    dx = (x_grid - cx) * trans[2] - fx * trans[0]
    dy = (y_grid - cy) * trans[2] - fy * trans[1]
    res = cone_direction_residual(dx, dy, mid_x, mid_y, half_ang, valid)
    assert np.all(res[valid] < 1e-6)


def test_pure_rotation_detects_static_and_imo() -> None:
    y_grid, x_grid = np.indices((51, 80), dtype=np.float64)
    fx, fy, cx, cy = 40.0, 40.0, 40.0, 25.5
    rot = _rot_y(-0.03)  # Camera turning left -> static points move right in image
    trans = np.zeros(3, dtype=np.float64)

    mid_x, mid_y, half_ang, valid = compute_background_motion_cone(
        x_grid, y_grid, fx, fy, cx, cy, rot, trans, min_depth_m=2.0
    )
    assert valid[25, 40]
    assert half_ang[25, 40] < 1e-6
    # Static point at image center moves right (+x)
    du, dv = _project_static_displacement(40.0, 25.0, 10.0, fx, fy, cx, cy, rot, trans)
    assert du > 0.5
    res_static = cone_direction_residual(
        np.full_like(x_grid, du), np.full_like(y_grid, dv), mid_x, mid_y, half_ang, valid
    )
    assert res_static[25, 40] < 1e-5

    # IMO moving left (-x) has residual ~ 2.0
    res_imo = cone_direction_residual(
        np.full_like(x_grid, -du), np.full_like(y_grid, 0.0), mid_x, mid_y, half_ang, valid
    )
    assert res_imo[25, 40] > 1.99


def test_combined_rotation_translation_zero_residual_for_all_valid_depths() -> None:
    fx, fy, cx, cy = 40.0, 40.0, 40.0, 25.5
    rot = _rot_y(-0.025)  # sharp turn: |rot| = 0.025 >> 0.005 rad gate!
    trans = np.array([0.02, 0.0, 0.30], dtype=np.float64)
    z_min = 2.0

    # Test a right-side pixel where rotation (+x) and translation (+x, +y) agree
    u, v = 65.0, 38.0
    gx, gy = np.array([[u]]), np.array([[v]])
    mid_x, mid_y, half_ang, valid = compute_background_motion_cone(
        gx, gy, fx, fy, cx, cy, rot, trans, min_depth_m=z_min, max_cone_span_deg=120.0
    )
    assert valid[0, 0]

    for depth in (2.0, 3.5, 8.0, 25.0, 200.0):
        du, dv = _project_static_displacement(u, v, depth, fx, fy, cx, cy, rot, trans)
        res = cone_direction_residual(
            np.array([[du]]), np.array([[dv]]), mid_x, mid_y, half_ang, valid
        )
        assert res[0, 0] < 1e-5, f"Static point at Z={depth} had residual {res[0, 0]}"

    # A crossing vehicle moving opposite to the cone bisector must get high residual
    res_opp = cone_direction_residual(
        np.array([[-mid_x[0, 0]]]), np.array([[-mid_y[0, 0]]]), mid_x, mid_y, half_ang, valid
    )
    assert res_opp[0, 0] > 1.5


def test_cancellation_zone_is_marked_unknown() -> None:
    fx, fy, cx, cy = 40.0, 40.0, 40.0, 25.5
    rot = _rot_y(-0.02)
    trans = np.array([0.0, 0.0, 0.2], dtype=np.float64)
    # At (u=10, v=25.5), rotation is (+0.8, 0) and translation at Z=2m is (-3.0, 0): opposite!
    gx, gy = np.array([[10.0]]), np.array([[25.5]])
    _, _, _, valid = compute_background_motion_cone(
        gx, gy, fx, fy, cx, cy, rot, trans, min_depth_m=2.0, max_cone_span_deg=120.0
    )
    assert not valid[0, 0]


def test_spatial_pool_mt_sums_3x3() -> None:
    resp = np.zeros((8, 5, 5), dtype=np.float32)
    resp[2, 2, 2] = 3.0
    pooled = spatial_pool_mt(resp, 3)
    assert pooled[2, 1:4, 1:4].sum() == 27.0
    assert pooled[2, 0, 0] == 0.0
    assert np.array_equal(spatial_pool_mt(resp, 1), resp)

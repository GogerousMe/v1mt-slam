#!/usr/bin/env python3
"""Exact projective rotation-aware background motion cone and MT spatial pooling.

Given relative camera motion T_{C_prev <- C_curr} = (R, t) such that
    X_prev = R @ X_curr + t,
a static 3D point observed at current pixel x_c = (u, v) with depth Z_c > 0
projects to the previous frame as
    x_p(lambda) = pi(q + lambda * k_t),   lambda = 1 / Z_c in [0, 1 / Z_min],
where q = K R K^{-1} [u, v, 1]^T and k_t = K t.

Because the previous-frame depth denominator (q_z + lambda * t_z) is strictly
positive for visible static points, the backward-negated displacement vector
    v_bg(lambda) = x_c - x_p(lambda)
is strictly positively proportional to the linear family
    w(lambda) = a + lambda * b,   lambda in [0, lambda_max],
where
    a = q_z * x_c - q_xy   (pure rotation term, Z -> inf),
    b = t_z * x_c - k_t_xy = ((u - cx) * t_z - fx * t_x,
                              (v - cy) * t_z - fy * t_y)  (pure translation term).

As Z varies over [Z_min, inf), w(lambda) sweeps the convex angular cone between
w_0 = a and w_1 = a + lambda_max * b (collapsing to the single FOE ray b when
R = I, or to the single rotation ray a when t = 0). Any observed motion angle
falling outside this feasible static cone has residual 1 - cos(Delta_theta_cone).
"""

from __future__ import annotations

import math
import numpy as np


def spatial_pool_mt(response: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Sum 8-channel MT spike counts in a (kernel_size x kernel_size) neighborhood.

    Args:
        response: Array of shape (8, H, W).
        kernel_size: Odd positive integer (1 = no pooling, 3 = 3x3 neighborhood).
    """
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
    if kernel_size == 1:
        return response
    pad = kernel_size // 2
    padded = np.pad(response, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
    height, width = response.shape[1], response.shape[2]
    pooled = np.zeros_like(response, dtype=np.float32)
    for dy in range(kernel_size):
        for dx in range(kernel_size):
            pooled += padded[:, dy : dy + height, dx : dx + width]
    return pooled


def compute_background_motion_cone(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    rotation: np.ndarray,
    translation: np.ndarray,
    *,
    min_depth_m: float = 2.0,
    max_cone_span_deg: float = 120.0,
    min_translation_m: float = 0.01,
    min_rotation_rad: float = 0.001,
    foe_radius_px: float = 1.5,
    min_rot_flow_px: float = 0.05,
    roi: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact static-background angular cone at every pixel (grid_x, grid_y).

    Returns:
        mid_x: Unit vector x-component of the cone bisector (float32).
        mid_y: Unit vector y-component of the cone bisector (float32).
        half_angle: Cone half-angle psi in [0, pi/2] radians (float32).
        valid: Boolean mask where the cone is geometrically well-defined and
            narrow enough (2 * psi <= max_cone_span_deg) to discriminate IMOs.
    """
    if min_depth_m < 0.0:
        raise ValueError(f"min_depth_m must be non-negative, got {min_depth_m}")
    if not (0.0 <= max_cone_span_deg <= 180.0):
        raise ValueError(f"max_cone_span_deg must be in [0, 180], got {max_cone_span_deg}")

    shape = grid_x.shape
    x = np.asarray(grid_x, dtype=np.float64)
    y = np.asarray(grid_y, dtype=np.float64)
    rot = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    trans = np.asarray(translation, dtype=np.float64).reshape(3)
    tx, ty, tz = float(trans[0]), float(trans[1]), float(trans[2])

    valid = np.ones(shape, dtype=bool) if roi is None else np.asarray(roi, dtype=bool).copy()
    rot_angle = math.acos(max(-1.0, min(1.0, (float(np.trace(rot)) - 1.0) * 0.5)))
    trans_norm = float(np.linalg.norm(trans))

    has_trans = trans_norm >= min_translation_m
    has_rot = rot_angle >= min_rotation_rad
    if not has_trans and not has_rot:
        zeros = np.zeros(shape, dtype=np.float32)
        return zeros, zeros, zeros, np.zeros(shape, dtype=bool)

    # Normalized current camera rays p_c = K^{-1} [x, y, 1]^T
    px = (x - cx) / fx
    py = (y - cy) / fy

    # r_c = R @ p_c, q = K @ r_c
    rx = rot[0, 0] * px + rot[0, 1] * py + rot[0, 2]
    ry = rot[1, 0] * px + rot[1, 1] * py + rot[1, 2]
    rz = rot[2, 0] * px + rot[2, 1] * py + rot[2, 2]

    qx = fx * rx + cx * rz
    qy = fy * ry + cy * rz
    qz = rz

    # Pure rotation term a = q_z * x_c - q_xy (in pixel units when divided by q_z)
    ax = qz * x - qx
    ay = qz * y - qy
    a_norm = np.hypot(ax, ay)
    rot_flow_px = np.divide(a_norm, np.maximum(qz, 1e-12))

    # Pure translation term b = ((x - cx) * tz - fx * tx, (y - cy) * tz - fy * ty)
    bx = (x - cx) * tz - fx * tx
    by = (y - cy) * tz - fy * ty
    b_norm = np.hypot(bx, by)

    valid &= qz > 1e-6

    # Build the two cone boundary vectors w0 and w1.
    # Case A: negligible rotation flow at this pixel -> pure FOE ray b.
    # Case B: negligible translation -> pure rotation ray a.
    # Case C: general motion -> w0 = a (Z=inf), w1 = a + lambda_max * b (Z=Z_min)
    #         (if min_depth_m == 0, Z_min -> 0+ so w1 -> b).
    pure_rot_mask = np.bool_(not has_trans) | (b_norm <= 1e-9)
    pure_trans_mask = np.bool_(not has_rot) | (rot_flow_px < min_rot_flow_px)

    w0_x = np.where(pure_trans_mask, bx, ax)
    w0_y = np.where(pure_trans_mask, by, ay)

    if min_depth_m == 0.0:
        w1_x = np.where(pure_rot_mask, ax, bx)
        w1_y = np.where(pure_rot_mask, ay, by)
        near_visible = np.ones(shape, dtype=bool)
    else:
        lam_max = 1.0 / min_depth_m
        near_qz = qz + lam_max * tz
        near_visible = near_qz > 1e-6
        wx_near = ax + lam_max * bx
        wy_near = ay + lam_max * by
        w1_x = np.where(pure_rot_mask, ax, np.where(pure_trans_mask, bx, wx_near))
        w1_y = np.where(pure_rot_mask, ay, np.where(pure_trans_mask, by, wy_near))

    valid &= np.where(pure_rot_mask | pure_trans_mask, True, near_visible)

    # FOE singularity exclusion only applies when rotation does not lift the pixel off zero flow.
    if has_trans and abs(tz) > 1e-9 and foe_radius_px > 0.0:
        foe_x = cx + fx * tx / tz
        foe_y = cy + fy * ty / tz
        near_foe = np.hypot(x - foe_x, y - foe_y) < foe_radius_px
        valid &= ~(pure_trans_mask & near_foe)

    # Reject pixels where both motion components vanish.
    valid &= ~(pure_rot_mask & pure_trans_mask)

    w0_norm = np.hypot(w0_x, w0_y)
    w1_norm = np.hypot(w1_x, w1_y)
    valid &= (w0_norm > 1e-9) & (w1_norm > 1e-9)

    u0_x = np.divide(w0_x, w0_norm, out=np.zeros_like(w0_x), where=w0_norm > 1e-9)
    u0_y = np.divide(w0_y, w0_norm, out=np.zeros_like(w0_y), where=w0_norm > 1e-9)
    u1_x = np.divide(w1_x, w1_norm, out=np.zeros_like(w1_x), where=w1_norm > 1e-9)
    u1_y = np.divide(w1_y, w1_norm, out=np.zeros_like(w1_y), where=w1_norm > 1e-9)

    dot_01 = np.clip(u0_x * u1_x + u0_y * u1_y, -1.0, 1.0)
    span_rad = np.arccos(dot_01)
    max_span_rad = math.radians(max_cone_span_deg)
    valid &= span_rad <= max_span_rad

    # Bisector unit vector m = normalize(u0 + u1); anti-parallel cases are already gated out.
    mx = u0_x + u1_x
    my = u0_y + u1_y
    m_norm = np.hypot(mx, my)
    valid &= m_norm > 1e-9
    mid_x = np.divide(mx, m_norm, out=np.zeros_like(mx), where=m_norm > 1e-9)
    mid_y = np.divide(my, m_norm, out=np.zeros_like(my), where=m_norm > 1e-9)
    half_angle = 0.5 * span_rad

    return (
        mid_x.astype(np.float32),
        mid_y.astype(np.float32),
        half_angle.astype(np.float32),
        valid,
    )


def cone_direction_residual(
    obs_x: np.ndarray,
    obs_y: np.ndarray,
    mid_x: np.ndarray,
    mid_y: np.ndarray,
    half_angle: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Compute 1 - cos(max(0, angle(obs, mid) - half_angle)) where valid, else NaN."""
    ox = np.asarray(obs_x, dtype=np.float64)
    oy = np.asarray(obs_y, dtype=np.float64)
    onorm = np.hypot(ox, oy)
    ok = np.asarray(valid, dtype=bool) & (onorm > 1e-12)

    residual = np.full(ox.shape, np.nan, dtype=np.float32)
    if not np.any(ok):
        return residual

    ux = ox[ok] / onorm[ok]
    uy = oy[ok] / onorm[ok]
    cos_phi = np.clip(ux * mid_x[ok].astype(np.float64) + uy * mid_y[ok].astype(np.float64), -1.0, 1.0)
    phi = np.arccos(cos_phi)
    delta = np.maximum(0.0, phi - half_angle[ok].astype(np.float64))
    residual[ok] = (1.0 - np.cos(delta)).astype(np.float32)
    return residual

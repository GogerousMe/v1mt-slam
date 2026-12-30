#!/usr/bin/env python3
"""Evaluate CQU SLAM trajectory against RTK WGS84 reference (SE(2) no-scale)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3


def load_ekf(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts, pos, yaw = [], [], []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                ts.append(float(parts[0]))
                pos.append([float(parts[1]), float(parts[2])])
                yaw.append(float(parts[4]) if len(parts) >= 5 else np.nan)
            except ValueError:
                continue
    ts_a = np.asarray(ts, dtype=np.float64)
    pos_a = np.asarray(pos, dtype=np.float64)
    yaw_a = np.asarray(yaw, dtype=np.float64)
    order = np.argsort(ts_a, kind="mergesort")
    ts_a, pos_a, yaw_a = ts_a[order], pos_a[order], yaw_a[order]
    keep = np.ones(len(ts_a), dtype=bool)
    if len(ts_a) > 1:
        keep[1:] = np.diff(ts_a) > 0.0
    return ts_a[keep], pos_a[keep], yaw_a[keep]


def load_rtk_enu(path: Path, max_cov00: float | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    ts, lat, lon, cov = [], [], [], []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            try:
                t = float(row["timestamp"]) * 1e-9
                la = float(row["latitude"])
                lo = float(row["longitude"])
                c0 = float(row.get("covariance_00", "0") or 0.0)
            except (KeyError, ValueError):
                continue
            if not (math.isfinite(t) and math.isfinite(la) and math.isfinite(lo)):
                continue
            if abs(la) < 1e-6 and abs(lo) < 1e-6:
                continue
            if max_cov00 is not None and c0 > max_cov00:
                continue
            ts.append(t)
            lat.append(la)
            lon.append(lo)
            cov.append(c0)
    if len(ts) < 2:
        raise ValueError(f"Too few valid RTK samples in {path}")
    ts_a = np.asarray(ts, dtype=np.float64)
    lat_r = np.radians(np.asarray(lat, dtype=np.float64))
    lon_r = np.radians(np.asarray(lon, dtype=np.float64))
    cov_a = np.asarray(cov, dtype=np.float64)

    order = np.argsort(ts_a, kind="mergesort")
    ts_a, lat_r, lon_r, cov_a = ts_a[order], lat_r[order], lon_r[order], cov_a[order]
    keep = np.ones(len(ts_a), dtype=bool)
    keep[1:] = np.diff(ts_a) > 0.0
    ts_a, lat_r, lon_r, cov_a = ts_a[keep], lat_r[keep], lon_r[keep], cov_a[keep]

    lat0, lon0 = lat_r[0], lon_r[0]
    sin_lat0 = math.sin(lat0)
    rn = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat0 * sin_lat0)
    rm = WGS84_A * (1.0 - WGS84_E2) / ((1.0 - WGS84_E2 * sin_lat0 * sin_lat0) ** 1.5)
    east = (lon_r - lon0) * rn * math.cos(lat0)
    north = (lat_r - lat0) * rm
    pos = np.column_stack([east, north])
    stats = {
        "rtk_samples": int(len(ts_a)),
        "median_cov00": float(np.median(cov_a)),
        "p95_cov00": float(np.percentile(cov_a, 95)),
        "max_cov00": float(np.max(cov_a)),
        "rtk_path_length_m": float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1))),
    }
    return ts_a, pos, stats


def align_se2_no_scale(est_xy: np.ndarray, gt_xy: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    est_c = est_xy.mean(axis=0)
    gt_c = gt_xy.mean(axis=0)
    p = est_xy - est_c
    q = gt_xy - gt_c
    cov = p.T @ q
    u, _, vt = np.linalg.svd(cov)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    trans = gt_c - rot @ est_c
    aligned = (est_xy @ rot.T) + trans
    yaw = math.atan2(rot[1, 0], rot[0, 0])
    return aligned, yaw, trans


def stats_dict(values: np.ndarray) -> dict[str, float | int | None]:
    if values.size == 0:
        return {"count": 0, "rmse": None, "mean": None, "median": None, "max": None}
    return {
        "count": int(values.size),
        "rmse": float(np.sqrt(np.mean(values * values))),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "max": float(np.max(values)),
    }


def compute_translation_rpe(
    ts: np.ndarray,
    aligned_xy: np.ndarray,
    gt_xy: np.ndarray,
    *,
    mode: str,
    delta: float,
    max_gap_s: float = 0.5,
) -> dict[str, float | int | None]:
    # Split into contiguous RTK segments so RPE never bridges a gap.
    n = len(ts)
    if n < 2:
        return stats_dict(np.empty(0))
    dt = np.diff(ts)
    breaks = np.where(dt > max_gap_s)[0] + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [n]])

    errors = []
    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        seg_t = ts[s:e]
        seg_est = aligned_xy[s:e]
        seg_gt = gt_xy[s:e]
        if mode == "time":
            axis = seg_t
            tol = max(0.25, 0.1 * delta)
        else:
            step = np.linalg.norm(np.diff(seg_gt, axis=0), axis=1)
            axis = np.concatenate([[0.0], np.cumsum(step)])
            tol = max(1.0, 0.1 * delta)
        j = 0
        m = len(axis)
        for i in range(m - 1):
            target = axis[i] + delta
            while j < m and axis[j] < target:
                j += 1
            if j >= m:
                break
            if j > i + 1 and abs(axis[j - 1] - target) < abs(axis[j] - target):
                k = j - 1
            else:
                k = j
            if abs(axis[k] - target) <= tol:
                d_est = seg_est[k] - seg_est[i]
                d_gt = seg_gt[k] - seg_gt[i]
                errors.append(float(np.linalg.norm(d_est - d_gt)))
    return stats_dict(np.asarray(errors, dtype=np.float64))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("rtk_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-time-diff-s", type=float, default=0.15)
    parser.add_argument("--max-cov00", type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    est_ts, est_xy, _est_yaw = load_ekf(args.trajectory)
    rtk_ts, rtk_xy, rtk_stats = load_rtk_enu(args.rtk_csv, max_cov00=args.max_cov00)

    in_range = (est_ts >= rtk_ts[0]) & (est_ts <= rtk_ts[-1])
    est_ts_r = est_ts[in_range]
    est_xy_r = est_xy[in_range]
    if len(est_ts_r) < 2:
        raise ValueError("No temporal overlap between trajectory and RTK")

    idx_hi = np.searchsorted(rtk_ts, est_ts_r)
    idx_hi = np.clip(idx_hi, 1, len(rtk_ts) - 1)
    idx_lo = idx_hi - 1
    nearest_dt = np.minimum(np.abs(est_ts_r - rtk_ts[idx_lo]), np.abs(rtk_ts[idx_hi] - est_ts_r))
    ok = nearest_dt <= args.max_time_diff_s
    t_match = est_ts_r[ok]
    est_match = est_xy_r[ok]
    gt_x = np.interp(t_match, rtk_ts, rtk_xy[:, 0])
    gt_y = np.interp(t_match, rtk_ts, rtk_xy[:, 1])
    gt_match = np.column_stack([gt_x, gt_y])
    if len(t_match) < 2:
        raise ValueError("Too few matched RTK points within time tolerance")

    aligned_xy, yaw_rad, trans_xy = align_se2_no_scale(est_match, gt_match)
    pos_err = np.linalg.norm(aligned_xy - gt_match, axis=1)
    adj_err = np.linalg.norm(np.diff(aligned_xy, axis=0) - np.diff(gt_match, axis=0), axis=1)

    metrics = {
        "schema": "cqu_rtk_evaluation_v1",
        "estimated_trajectory": str(args.trajectory.resolve()),
        "rtk_reference": str(args.rtk_csv.resolve()),
        "loaded_estimate_samples": int(len(est_ts)),
        "matched_samples": int(len(t_match)),
        "max_time_diff_s": args.max_time_diff_s,
        "rtk_stats": rtk_stats,
        "alignment": {
            "type": "SE2_no_scale",
            "yaw_rad": yaw_rad,
            "translation_xy_m": [float(trans_xy[0]), float(trans_xy[1])],
        },
        "ate_position_m": stats_dict(pos_err),
        "absolute_yaw_deg": {"count": 0, "rmse": None, "note": "RTK provides position only"},
        "legacy_adjacent_rpe_translation_m": stats_dict(adj_err),
        "se2_rpe": {
            "time": {
                f"{int(d)}s": {
                    "translation_m": compute_translation_rpe(t_match, aligned_xy, gt_match, mode="time", delta=d)
                }
                for d in (1.0, 5.0, 10.0)
            },
            "distance": {
                f"{int(d)}m": {
                    "translation_m": compute_translation_rpe(t_match, aligned_xy, gt_match, mode="distance", delta=d)
                }
                for d in (10.0, 50.0, 100.0)
            },
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[CQU Eval] matched={len(t_match)} path={rtk_stats['rtk_path_length_m']:.1f}m "
        f"ATE={metrics['ate_position_m']['rmse']:.3f}m "
        f"1sRPE={metrics['se2_rpe']['time']['1s']['translation_m']['rmse']} "
        f"10mRPE={metrics['se2_rpe']['distance']['10m']['translation_m']['rmse']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Offline Rotation-Aware Background Motion Cone + 3x3 pooling test on 1644 VIODE runs.

Reuses the existing CARLsim MT responses in:
    experiments/runs/20261229_1644__viode-parking-lot-{0,3}__c0__oracle-468801__r01
and reads exact 3x3 relative camera rotations directly from parking_lot.zip
(no CARLsim rerun required). Compares:
  - baseline: original C0 (0.005 rad rotation gate, no pooling)
  - space3_gated: 3x3 spatial pooling with 0.005 rad rotation gate
  - cone_base_z*: single-pixel C0 + exact rotation-aware motion cone
  - cone_space3_z*: 3x3 spatial pooling + exact rotation-aware motion cone
  - flow_gated: full-res Farneback with 0.005 rad rotation gate
  - flow_cone_z*: full-res Farneback with the SAME rotation-aware motion cone
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import zipfile
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M0_DIR = HERE.parent / "m0"
for p in (HERE, M0_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bag  # noqa: E402
from archive_io import open_bag  # noqa: E402
from motion_cone import (  # noqa: E402
    compute_background_motion_cone,
    cone_direction_residual,
    spatial_pool_mt,
)

RBC = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
Y_GRID, X_GRID = np.indices((80, 80), dtype=np.float64)
THETA = np.radians(np.array([0, -45, -90, -135, 180, 135, 90, 45], np.float32))[:, None, None]
COS_THETA = np.cos(THETA)
SIN_THETA = np.sin(THETA)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def camera_rotation_from_pose(pose: np.ndarray) -> np.ndarray:
    x, y, z, w = pose[3:] / np.linalg.norm(pose[3:])
    r_wb = np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )
    return r_wb @ RBC


def extract_exact_rotations(
    zip_path: Path,
    level: int,
    frames: list[dict[str, str]],
    motion: list[dict[str, str]],
    scratch: Path,
) -> list[np.ndarray]:
    """Read odometry poses for frames['pose_ns'] from parking_lot.zip and verify motion.csv."""
    cache_dir = Path("output/v1mt_submission/.viode_1644_rot_cache")
    cache_file = cache_dir / f"rotations_level{level}.npy"
    if cache_file.is_file():
        cached = np.load(cache_file)
        if cached.shape == (len(frames), 3, 3):
            ok = True
            for i, (rot, m_row) in enumerate(zip(cached, motion)):
                rel_angle = float(np.arccos(np.clip((np.trace(rot) - 1.0) * 0.5, -1.0, 1.0)))
                if abs(rel_angle - float(m_row["rotation_angle_rad"])) > 1e-6:
                    ok = False
                    break
            if ok:
                print(f"[cache] Reusing verified rotations from {cache_file}")
                return [cached[i] for i in range(len(frames))]

    target_pose_ns = {int(row["pose_ns"]) for row in frames}
    max_pose_ns = max(target_pose_ns)
    odom: dict[int, np.ndarray] = {}

    with zipfile.ZipFile(zip_path) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".bag") and "__MACOSX" not in n]
        tag = ("0_none", "1_low", "2_mid", "3_high")[level]
        matches = [n for n in names if tag in n.lower()]
        if len(matches) != 1:
            raise ValueError(f"Expected 1 bag matching {tag} in {zip_path}, got {matches}")
        conn: dict = {}
        level_scratch = scratch / f"level{level}"
        level_scratch.mkdir(parents=True, exist_ok=True)
        with open_bag(archive, matches[0], level_scratch) as stream:
            for topic, ts, val, _fmt in bag.frames(stream, conn):
                if topic == "odometry":
                    if ts in target_pose_ns:
                        odom[ts] = np.asarray(val, dtype=np.float64)
                    if ts >= max_pose_ns and len(odom) == len(target_pose_ns):
                        break

    missing = target_pose_ns - set(odom)
    if missing:
        raise ValueError(f"Missing {len(missing)} odometry timestamps from {matches[0]}")

    rotations: list[np.ndarray] = []
    prev_pose: np.ndarray | None = None
    for i, (f_row, m_row) in enumerate(zip(frames, motion)):
        pose = odom[int(f_row["pose_ns"])]
        if prev_pose is None:
            prev_pose = pose
        r_prev = camera_rotation_from_pose(prev_pose)
        r_curr = camera_rotation_from_pose(pose)
        rel_rot = r_prev.T @ r_curr
        rel_trans = r_prev.T @ (pose[:3] - prev_pose[:3])
        rel_angle = float(np.arccos(np.clip((np.trace(rel_rot) - 1.0) * 0.5, -1.0, 1.0)))
        saved_trans = np.array(
            [float(m_row["camera_tx_m"]), float(m_row["camera_ty_m"]), float(m_row["camera_tz_m"])],
            dtype=np.float64,
        )
        saved_angle = float(m_row["rotation_angle_rad"])
        if np.linalg.norm(rel_trans - saved_trans) > 1e-6 or abs(rel_angle - saved_angle) > 1e-6:
            raise ValueError(
                f"Pose verification mismatch at frame {i}: "
                f"trans_err={np.linalg.norm(rel_trans - saved_trans):.3e}, "
                f"angle_err={abs(rel_angle - saved_angle):.3e}"
            )
        rotations.append(rel_rot)
        prev_pose = pose
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_file, np.stack(rotations))
    return rotations


def mt_foe_score(response: np.ndarray, m_row: dict[str, str]) -> np.ndarray:
    tx, ty, tz = [float(m_row["camera_t" + k + "_m"]) for k in "xyz"]
    fx, fy = 376.0 * 80.0 / 752.0, 376.0 * 51.0 / 480.0
    cx, cy = 40.0, 39.5
    dx = (X_GRID - cx) * tz - fx * tx
    dy = (Y_GRID - cy) * tz - fy * ty
    valid = np.hypot(dx, dy) > 1e-9
    if abs(tz) > 1e-9:
        valid &= np.hypot(X_GRID - (cx + fx * tx / tz), Y_GRID - (cy + fy * ty / tz)) >= 1.5
    strength = response.sum(axis=0)
    ux = (response * COS_THETA).sum(axis=0)
    uy = (response * SIN_THETA).sum(axis=0)
    conf = np.divide(np.hypot(ux, uy), strength, out=np.zeros_like(strength), where=strength > 0)
    valid &= (strength >= 1.0) & (conf >= 0.6)
    err = 1.0 - np.cos(np.arctan2(uy, ux) - np.arctan2(dy, dx).astype(np.float32))
    return np.where(valid, err, -1.0)[14:65]


def mt_cone_residual_grid(
    ux: np.ndarray,
    uy: np.ndarray,
    reliable: np.ndarray,
    rot: np.ndarray,
    m_row: dict[str, str],
    min_depth_m: float,
    max_cone_span_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (residual_51x80_with_nan, valid_51x80) for a single motion interval."""
    if m_row.get("valid", "0") != "1":
        return np.full((51, 80), np.nan, dtype=np.float32), np.zeros((51, 80), dtype=bool)
    trans = np.array(
        [float(m_row["camera_tx_m"]), float(m_row["camera_ty_m"]), float(m_row["camera_tz_m"])],
        dtype=np.float64,
    )
    fx, fy = 376.0 * 80.0 / 752.0, 376.0 * 51.0 / 480.0
    cx, cy = 40.0, 39.5
    roi = np.zeros((80, 80), dtype=bool)
    roi[14:65, :] = True

    mid_x, mid_y, half_ang, geom_valid = compute_background_motion_cone(
        X_GRID,
        Y_GRID,
        fx,
        fy,
        cx,
        cy,
        rot,
        trans,
        min_depth_m=min_depth_m,
        max_cone_span_deg=max_cone_span_deg,
        min_translation_m=0.01,
        min_rotation_rad=0.001,
        foe_radius_px=1.5,
        min_rot_flow_px=0.05,
        roi=roi,
    )
    valid = geom_valid & reliable
    res = cone_direction_residual(ux, uy, mid_x, mid_y, half_ang, valid)
    res_roi = res[14:65]
    return res_roi, np.isfinite(res_roi)


def mt_cone_lag_score(
    response: np.ndarray,
    motion_history: list[tuple[np.ndarray, dict[str, str]]],
    min_depth_m: float,
    max_cone_span_deg: float,
    max_rot_rad: float | None = None,
) -> np.ndarray:
    """Minimum cone residual over a short temporal window matching V1-MT lag."""
    cur_rot, cur_m = motion_history[-1]
    if cur_m.get("valid", "0") != "1":
        return np.full((51, 80), -1.0, dtype=np.float32)
    if max_rot_rad is not None and float(cur_m["rotation_angle_rad"]) > max_rot_rad:
        return np.full((51, 80), -1.0, dtype=np.float32)

    strength = response.sum(axis=0)
    ux = (response * COS_THETA).sum(axis=0)
    uy = (response * SIN_THETA).sum(axis=0)
    conf = np.divide(np.hypot(ux, uy), strength, out=np.zeros_like(strength), where=strength > 0)
    reliable = (strength >= 1.0) & (conf >= 0.6)

    best = np.full((51, 80), np.inf, dtype=np.float32)
    any_valid = np.zeros((51, 80), dtype=bool)
    for rot, m_row in motion_history:
        res, ok = mt_cone_residual_grid(ux, uy, reliable, rot, m_row, min_depth_m, max_cone_span_deg)
        improve = ok & (res < best)
        best[improve] = res[improve]
        any_valid |= ok
    return np.where(any_valid, best, -1.0).astype(np.float32)


def flow_foe_score(flow_pts: np.ndarray, ind: tuple[np.ndarray, np.ndarray], m_row: dict[str, str]) -> np.ndarray:
    tx, ty, tz = [float(m_row["camera_t" + k + "_m"]) for k in "xyz"]
    dx = (ind[1].astype(np.float64) - 376.0) * tz - 376.0 * tx
    dy = (ind[0].astype(np.float64) - 240.0) * tz - 376.0 * ty
    mag = np.hypot(flow_pts[:, 0], flow_pts[:, 1])
    norm = np.hypot(dx, dy)
    valid = (mag >= 0.5) & (norm > 1e-9)
    if abs(tz) > 1e-9:
        valid &= norm / abs(tz) >= 1.5 * 752.0 / 80.0
    dot = dx * flow_pts[:, 0] + dy * flow_pts[:, 1]
    return np.where(valid, 1.0 - dot / np.maximum(norm * mag, 1e-20), -1.0)


def flow_cone_score(
    flow_pts: np.ndarray,
    ind: tuple[np.ndarray, np.ndarray],
    rot: np.ndarray,
    m_row: dict[str, str],
    min_depth_m: float,
    max_cone_span_deg: float,
) -> np.ndarray:
    if m_row.get("valid", "0") != "1":
        return np.full(len(flow_pts), -1.0, dtype=np.float64)
    trans = np.array(
        [float(m_row["camera_tx_m"]), float(m_row["camera_ty_m"]), float(m_row["camera_tz_m"])],
        dtype=np.float64,
    )
    mid_x, mid_y, half_ang, geom_valid = compute_background_motion_cone(
        ind[1].astype(np.float64),
        ind[0].astype(np.float64),
        376.0,
        376.0,
        376.0,
        240.0,
        rot,
        trans,
        min_depth_m=min_depth_m,
        max_cone_span_deg=max_cone_span_deg,
        min_translation_m=0.01,
        min_rotation_rad=0.001,
        foe_radius_px=1.5 * 752.0 / 80.0,
        min_rot_flow_px=0.5,
    )
    mag = np.hypot(flow_pts[:, 0], flow_pts[:, 1])
    valid = geom_valid & (mag >= 0.5)
    res = cone_direction_residual(flow_pts[:, 0], flow_pts[:, 1], mid_x, mid_y, half_ang, valid)
    return np.where(np.isfinite(res), res, -1.0).astype(np.float64)


def counts(truth: np.ndarray, score: np.ndarray, threshold: float) -> list[int]:
    pred = score.astype(float) >= threshold
    return [
        int(np.sum((truth == label) & flag))
        for label, flag in [(2, pred), (1, pred), (2, ~pred), (1, ~pred)]
    ]


def calibrate(static_scores: np.ndarray, limit: int) -> float:
    valid = np.sort(static_scores[static_scores >= 0].astype(float))
    if len(valid) <= limit:
        return 0.0
    return float(np.nextafter(valid[-limit - 1], np.inf))


def collect_run(
    run_dir: Path,
    zip_path: Path,
    level: int,
    z_mins: tuple[float, ...],
    max_span_deg: float,
    scratch: Path,
) -> tuple[list[str], dict[str, np.ndarray]]:
    import cv2

    tables = [
        read_csv(run_dir / name)
        for name in ("frames.csv", "motion.csv", "idx/mt_index.csv", "mask/frames.csv", "per_frame.csv")
    ]
    if any(len(t) != 400 for t in tables):
        raise ValueError(f"Expected 400 frames in {run_dir}")
    frames, motion, idx, masks, orig = tables
    rotations = extract_exact_rotations(zip_path, level, frames, motion, scratch)

    # Compare gated baseline vs rotation-cap + temporal-lag-compensated cones on space3.
    cone_configs: list[tuple[str, float, int, float | None]] = []
    for z_min in z_mins:
        z_tag = f"z{z_min:g}"
        cone_configs.extend(
            [
                (f"cone_s3_{z_tag}_r005_l1", z_min, 1, 0.005),
                (f"cone_s3_{z_tag}_r015_l1", z_min, 1, 0.015),
                (f"cone_s3_{z_tag}_r015_l3", z_min, 3, 0.015),
                (f"cone_s3_{z_tag}_r025_l3", z_min, 3, 0.025),
                (f"cone_s3_{z_tag}_all_l3", z_min, 3, None),
                (f"cone_s3_{z_tag}_all_l5", z_min, 5, None),
            ]
        )

    method_names = ["baseline", "space3_gated"] + [cfg[0] for cfg in cone_configs] + ["flow_gated"]
    for z_min in z_mins:
        method_names.append(f"flow_cone_z{z_min:g}")

    chunks = []
    prev_gray = None
    motion_buf: deque[tuple[np.ndarray, dict[str, str]]] = deque(maxlen=5)
    with (run_dir / "mt/kaist/response.txt").open("rb") as stream:
        for i, (f, m, x, b, d, rot) in enumerate(zip(frames, motion, idx, masks, orig, rotations)):
            if not (
                int(f["frame_index"]) == int(x["frame_index"]) == int(m["frame_index"]) == int(b["frame_index"]) == int(d["frame"]) == i
                and f["camera_timestamp_ns"] == x["camera_timestamp_ns"] == b["camera_timestamp_ns"]
            ):
                raise ValueError(f"Frame alignment mismatch at {i}")
            motion_buf.append((rot, m))
            gray = cv2.imread(str(run_dir / f["gray"]), 0)
            if i < 10:
                prev_gray = gray
                continue
            stream.seek(int(x["byte_offset"]))
            resp = np.fromstring(stream.read(int(x["byte_length"])), sep=" ", dtype=np.float32).reshape(8, 80, 80)
            resp[:, :14] = 0.0
            resp[:, 65:] = 0.0
            resp_s3 = spatial_pool_mt(resp, 3)
            resp_s3[:, :14] = 0.0
            resp_s3[:, 65:] = 0.0

            pts = cv2.goodFeaturesToTrack(gray, 200, 0.01, 20)
            xy = np.round(pts.reshape(-1, 2)).astype(int) if pts is not None else np.empty((0, 2), int)
            ind = (xy[:, 1], xy[:, 0])
            truth = cv2.imread(str(run_dir / f["gt"]), 0)[ind]
            flow_pts = -cv2.calcOpticalFlowFarneback(gray, prev_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)[ind]

            eligible = b["status"] == "ok"
            row_scores: list[np.ndarray] = []
            if eligible:
                base_s = cv2.resize(mt_foe_score(resp, m), (752, 480), interpolation=cv2.INTER_NEAREST)[ind]
                s3_s = cv2.resize(mt_foe_score(resp_s3, m), (752, 480), interpolation=cv2.INTER_NEAREST)[ind]
                fl_g = flow_foe_score(flow_pts, ind, m)
            else:
                base_s = np.full(len(truth), -1.0)
                s3_s = np.full(len(truth), -1.0)
                fl_g = np.full(len(truth), -1.0)

            # Verify 100% reproduction of original 1644 counts.
            if counts(truth, base_s, 0.5) != [int(d["mt_corner_" + k]) for k in ("tp", "fp", "fn", "tn")]:
                raise ValueError(f"Original MT mismatch at frame {i} in {run_dir.name}")
            if counts(truth, fl_g, 0.5) != [int(d["flow_corner_" + k]) for k in ("tp", "fp", "fn", "tn")]:
                raise ValueError(f"Original Flow mismatch at frame {i} in {run_dir.name}")

            row_scores.extend([base_s, s3_s])
            hist_list = list(motion_buf)
            for _name, z_min, lag_win, max_rot in cone_configs:
                grid_s = mt_cone_lag_score(
                    resp_s3, hist_list[-lag_win:], z_min, max_span_deg, max_rot_rad=max_rot
                )
                row_scores.append(cv2.resize(grid_s, (752, 480), interpolation=cv2.INTER_NEAREST)[ind])
            row_scores.append(fl_g)
            for z_min in z_mins:
                row_scores.append(flow_cone_score(flow_pts, ind, rot, m, z_min, max_span_deg))

            chunks.append(np.column_stack([np.full(len(truth), i), np.full(len(truth), int(eligible)), truth] + row_scores))
            prev_gray = gray

    stacked = np.concatenate(chunks).T
    cols = ["frame", "orig_eligible", "truth"] + method_names
    return method_names, dict(zip(cols, stacked))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline rotation-cone + 3x3 pooling VIODE test.")
    parser.add_argument(
        "--viode-zip",
        type=Path,
        default=Path("/data/workspace/WYQ/datasets/VIODE/parking_lot.zip"),
        help="Path to parking_lot.zip (used only to read odometry rotations).",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("experiments/runs"),
    )
    parser.add_argument(
        "--z-mins",
        type=float,
        nargs="+",
        default=[2.5],
        help="Minimum static background depths (m) to test for the motion cone.",
    )
    parser.add_argument(
        "--max-span-deg",
        type=float,
        default=120.0,
        help="Maximum cone angular span (deg) allowed before marking pixel UNKNOWN.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runs = [
        args.runs_root / f"20261229_1644__viode-parking-lot-{level}__c0__oracle-468801__r01"
        for level in (0, 3)
    ]
    for r in runs:
        if not (r / "mt/kaist/response.txt").is_file():
            raise FileNotFoundError(f"Missing MT response in {r}")
    if not args.viode_zip.is_file():
        raise FileNotFoundError(f"Missing VIODE zip: {args.viode_zip}")

    out_base = Path("output/v1mt_submission")
    out_base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="viode-cone-", dir=str(out_base)))
    z_mins = tuple(args.z_mins)

    with tempfile.TemporaryDirectory(prefix="viode-cone-bag-") as tmp:
        scratch = Path(tmp)
        names, data0 = collect_run(runs[0], args.viode_zip, 0, z_mins, args.max_span_deg, scratch)
        _, data3 = collect_run(runs[1], args.viode_zip, 3, z_mins, args.max_span_deg, scratch)

    if np.any(data0["truth"] == 2) or int(np.sum(data0["truth"] == 1)) != 49606:
        raise ValueError("Unexpected 0_none truth corner counts")
    if int(np.sum(data3["truth"] == 2)) != 4367 or int(np.sum(data3["truth"] == 1)) != 47440:
        raise ValueError("Unexpected 3_high truth corner counts")

    rows = []
    for name in names:
        static0 = data0[name][data0["truth"] == 1]
        for budget in (865, 1521, 2642, "original"):
            thresh = 0.5 if budget == "original" else calibrate(static0, int(budget))
            fp0 = int(np.sum(static0 >= thresh))
            for scope, mask in [
                ("all", data3["truth"] > 0),
                ("orig_gated_frames", (data3["truth"] > 0) & (data3["orig_eligible"] == 0)),
                ("orig_eligible_frames", (data3["truth"] > 0) & (data3["orig_eligible"] == 1)),
            ]:
                y = data3["truth"][mask]
                s = data3[name][mask]
                tp, fp, fn, tn = counts(y, s, thresh)
                prec = tp / (tp + fp) if (tp + fp) else 0.0
                rec = tp / (tp + fn) if (tp + fn) else 0.0
                f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
                fpr = fp / (fp + tn) if (fp + tn) else 0.0
                dyn_scored = int(np.sum((y == 2) & (s >= 0)))
                rows.append(
                    dict(
                        method=name,
                        budget_fp=budget,
                        scope=scope,
                        threshold=thresh,
                        none_fp=fp0,
                        none_fpr=fp0 / 49606.0,
                        tp=tp,
                        fp=fp,
                        fn=fn,
                        tn=tn,
                        precision=prec,
                        recall=rec,
                        f1=f1,
                        high_fpr=fpr,
                        dynamic_scored=dyn_scored,
                    )
                )

    with (out / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    meta = dict(
        parents=[str(r) for r in runs],
        viode_zip=str(args.viode_zip),
        z_mins=list(z_mins),
        max_span_deg=args.max_span_deg,
        methods=names,
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Print concise summary for scope=all at strict 865 budget and original 0.5 threshold.
    print("=== Summary (scope=all, budget=865 & original=0.5) ===")
    for row in rows:
        if row["scope"] == "all" and row["budget_fp"] in (865, "original"):
            print(
                f"{row['method']:24s} budget={str(row['budget_fp']):8s} "
                f"P={row['precision']*100:5.2f}% R={row['recall']*100:5.2f}% "
                f"F1={row['f1']*100:5.2f}% FPR={row['high_fpr']*100:4.2f}% "
                f"scored_dyn={row['dynamic_scored']}"
            )

    with zipfile.ZipFile(out / "cone.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(out / "results.csv", "results.csv")
        zf.write(out / "metadata.json", "metadata.json")
        zf.write(Path(__file__), "cone_1644.py")
        zf.write(M0_DIR / "motion_cone.py", "motion_cone.py")
    print("DONE - RETURN", (out / "cone.zip").resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

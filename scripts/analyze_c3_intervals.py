#!/usr/bin/env python3
"""Rank C0/C3.2 gain and regression windows using aligned diagnostics.

The tool is dependency-free.  It joins frontend diagnostics, per-sample
absolute trajectory errors, selected RPE pairs, and C3.2 Mask-filter records.
Windows are expressed in trajectory/frontend row order.  For the current
KAIST runner, two source images initialize synchronization, so trajectory
index zero corresponds to Mask/source frame two by default.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(row: dict[str, str], key: str, default: float | None = None) -> float | None:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def series_summary(values) -> dict[str, float | int | None]:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "mean": None, "rmse": None, "max": None}
    return {
        "count": len(clean),
        "mean": statistics.fmean(clean),
        "rmse": math.sqrt(statistics.fmean(value * value for value in clean)),
        "max": max(abs(value) for value in clean),
    }


def percentage_change(baseline: float | None, candidate: float | None) -> float | None:
    if baseline is None or candidate is None or baseline == 0.0:
        return None
    return 100.0 * (candidate - baseline) / baseline


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def keyed(rows: list[dict[str, str]], field: str, label: str) -> dict[int, dict[str, str]]:
    result: dict[int, dict[str, str]] = {}
    for row in rows:
        try:
            key = int(row[field])
        except (KeyError, ValueError) as error:
            raise ValueError(f"{label}缺少有效{field}") from error
        if key in result:
            raise ValueError(f"{label}存在重复{field}={key}")
        result[key] = row
    return result


def validate_frontend_alignment(
    baseline: list[dict[str, str]], candidate: list[dict[str, str]]
) -> None:
    if len(baseline) != len(candidate):
        raise ValueError(f"前端帧数不一致: {len(baseline)} vs {len(candidate)}")
    for index, (left, right) in enumerate(zip(baseline, candidate)):
        if left.get("frame_index") != right.get("frame_index"):
            raise ValueError(
                f"前端帧号未对齐: row={index} "
                f"{left.get('frame_index')} vs {right.get('frame_index')}"
            )
        expected = index + 1
        if int(left.get("frame_index", "-1")) != expected:
            raise ValueError(
                f"前端frame_index不是连续1基编号: row={index} "
                f"value={left.get('frame_index')} expected={expected}"
            )


def rows_in_trajectory_window(
    rows_by_trajectory: dict[int, dict[str, str]], start: int, end: int
) -> list[dict[str, str]]:
    return [rows_by_trajectory[index] for index in range(start, end) if index in rows_by_trajectory]


def rpe_rows_in_window(
    rows: list[dict[str, str]],
    absolute_rows: list[dict[str, str]],
    start: int,
    end: int,
    mode: str,
    delta: float,
) -> list[dict[str, str]]:
    sample_to_trajectory = {
        int(row["sample_index"]): int(row["trajectory_index"]) for row in absolute_rows
    }
    selected = []
    for row in rows:
        if row.get("mode") != mode:
            continue
        requested = number(row, "requested_delta")
        if requested is None or not math.isclose(requested, delta, rel_tol=0.0, abs_tol=1e-9):
            continue
        sample = int(row["start_index"])
        trajectory = sample_to_trajectory.get(sample)
        if trajectory is not None and start <= trajectory < end:
            selected.append(row)
    return selected


def rpe_comparison(
    baseline_rows: list[dict[str, str]], candidate_rows: list[dict[str, str]]
) -> dict[str, object]:
    baseline_translation = series_summary(number(row, "translation_error_m") for row in baseline_rows)
    candidate_translation = series_summary(number(row, "translation_error_m") for row in candidate_rows)
    baseline_yaw = series_summary(number(row, "yaw_error_deg") for row in baseline_rows)
    candidate_yaw = series_summary(number(row, "yaw_error_deg") for row in candidate_rows)
    return {
        "pairs_baseline": baseline_translation["count"],
        "pairs_candidate": candidate_translation["count"],
        "translation_rmse_baseline_m": baseline_translation["rmse"],
        "translation_rmse_candidate_m": candidate_translation["rmse"],
        "translation_change_pct": percentage_change(
            baseline_translation["rmse"], candidate_translation["rmse"]
        ),
        "yaw_rmse_baseline_deg": baseline_yaw["rmse"],
        "yaw_rmse_candidate_deg": candidate_yaw["rmse"],
        "yaw_change_pct": percentage_change(baseline_yaw["rmse"], candidate_yaw["rmse"]),
    }


def frontend_window(rows: list[dict[str, str]]) -> dict[str, object]:
    feature_after = series_summary(number(row, "features_after") for row in rows)
    grid = series_summary(number(row, "occupied_grid_count") for row in rows)
    corrections = series_summary(
        math.hypot(number(row, "correction_dx", 0.0) or 0.0,
                   number(row, "correction_dy", 0.0) or 0.0)
        for row in rows
    )
    return {
        "features_after_mean": feature_after["mean"],
        "occupied_grid_mean": grid["mean"],
        "ekf_updates": sum(int(number(row, "ekf_updated", 0.0) or 0.0) for row in rows),
        "dynamic_discard_sum": sum(
            int(number(row, "dynamic_new", 0.0) or 0.0)
            + int(number(row, "dynamic_history", 0.0) or 0.0)
            for row in rows
        ),
        "visual_correction_rmse_m": corrections["rmse"],
    }


def absolute_window(rows: list[dict[str, str]]) -> dict[str, object]:
    position = series_summary(number(row, "position_error_m") for row in rows)
    yaw = series_summary(number(row, "yaw_error_deg") for row in rows)
    adjacent = series_summary(number(row, "adjacent_rpe_m") for row in rows)
    return {
        "matched_samples": position["count"],
        "ate_rmse_m": position["rmse"],
        "yaw_rmse_deg": yaw["rmse"],
        "yaw_mean_deg": yaw["mean"],
        "adjacent_rpe_rmse_m": adjacent["rmse"],
    }


def non_overlapping_ranked(
    rows: list[dict[str, object]], top_k: int, reverse: bool
) -> list[dict[str, object]]:
    eligible = [row for row in rows if row["combined_translation_change_pct"] is not None]
    eligible.sort(key=lambda row: float(row["combined_translation_change_pct"]), reverse=reverse)
    selected: list[dict[str, object]] = []
    for row in eligible:
        score = float(row["combined_translation_change_pct"])
        if (reverse and score <= 0.0) or (not reverse and score >= 0.0):
            continue
        start, end = int(row["trajectory_start"]), int(row["trajectory_end_inclusive"])
        overlaps = any(
            not (end < int(other["trajectory_start"]) or
                 start > int(other["trajectory_end_inclusive"]))
            for other in selected
        )
        if not overlaps:
            selected.append(row)
        if len(selected) >= top_k:
            break
    return selected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-frontend", type=Path, required=True)
    parser.add_argument("--candidate-frontend", type=Path, required=True)
    parser.add_argument("--baseline-absolute", type=Path, required=True)
    parser.add_argument("--candidate-absolute", type=Path, required=True)
    parser.add_argument("--baseline-rpe", type=Path, required=True)
    parser.add_argument("--candidate-rpe", type=Path, required=True)
    parser.add_argument("--candidate-mask-frames", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window-size", type=int, default=200)
    parser.add_argument("--step", type=int, default=100)
    parser.add_argument("--time-delta", type=float, default=10.0)
    parser.add_argument("--distance-delta", type=float, default=100.0)
    parser.add_argument("--source-frame-offset", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.window_size <= 0 or args.step <= 0 or args.top_k <= 0:
        print("[错误] window-size、step和top-k必须为正数", file=sys.stderr)
        return 2
    if args.time_delta <= 0.0 or args.distance_delta <= 0.0:
        print("[错误] RPE间隔必须为正数", file=sys.stderr)
        return 2
    try:
        baseline_frontend = read_csv(args.baseline_frontend)
        candidate_frontend = read_csv(args.candidate_frontend)
        validate_frontend_alignment(baseline_frontend, candidate_frontend)
        baseline_absolute = read_csv(args.baseline_absolute)
        candidate_absolute = read_csv(args.candidate_absolute)
        baseline_absolute_by_trajectory = keyed(
            baseline_absolute, "trajectory_index", "baseline absolute_errors"
        )
        candidate_absolute_by_trajectory = keyed(
            candidate_absolute, "trajectory_index", "candidate absolute_errors"
        )
        if set(baseline_absolute_by_trajectory) != set(candidate_absolute_by_trajectory):
            raise ValueError("两组absolute_errors的trajectory_index集合不一致")
        baseline_rpe = read_csv(args.baseline_rpe)
        candidate_rpe = read_csv(args.candidate_rpe)
        mask_by_frame = keyed(read_csv(args.candidate_mask_frames), "frame_index", "Mask frames")
        expected_mask_frames = range(
            args.source_frame_offset,
            args.source_frame_offset + len(baseline_frontend),
        )
        missing_mask_frames = [frame for frame in expected_mask_frames if frame not in mask_by_frame]
        if missing_mask_frames:
            raise ValueError(f"Mask frames缺少映射帧: {missing_mask_frames[:20]}")
    except (OSError, ValueError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    output_dir = args.output_dir.resolve()
    outputs = [
        output_dir / "windows.csv",
        output_dir / "positive_windows.csv",
        output_dir / "negative_windows.csv",
        output_dir / "selected_frames.csv",
        output_dir / "summary.json",
    ]
    if not args.overwrite and any(path.exists() for path in outputs):
        print("[错误] 输出已存在；请使用--overwrite或新目录", file=sys.stderr)
        return 2
    output_dir.mkdir(parents=True, exist_ok=True)

    windows: list[dict[str, object]] = []
    total = len(baseline_frontend)
    for start in range(0, total, args.step):
        end = min(start + args.window_size, total)
        if end - start < min(args.window_size, max(20, args.window_size // 2)):
            continue
        baseline_front = frontend_window(baseline_frontend[start:end])
        candidate_front = frontend_window(candidate_frontend[start:end])
        baseline_abs = absolute_window(rows_in_trajectory_window(
            baseline_absolute_by_trajectory, start, end
        ))
        candidate_abs = absolute_window(rows_in_trajectory_window(
            candidate_absolute_by_trajectory, start, end
        ))
        time_baseline_rows = rpe_rows_in_window(
            baseline_rpe, baseline_absolute, start, end, "time_s", args.time_delta
        )
        time_candidate_rows = rpe_rows_in_window(
            candidate_rpe, candidate_absolute, start, end, "time_s", args.time_delta
        )
        distance_baseline_rows = rpe_rows_in_window(
            baseline_rpe, baseline_absolute, start, end, "distance_m", args.distance_delta
        )
        distance_candidate_rows = rpe_rows_in_window(
            candidate_rpe, candidate_absolute, start, end, "distance_m", args.distance_delta
        )
        time_comparison = rpe_comparison(time_baseline_rows, time_candidate_rows)
        distance_comparison = rpe_comparison(distance_baseline_rows, distance_candidate_rows)
        changes = [
            time_comparison["translation_change_pct"],
            distance_comparison["translation_change_pct"],
        ]
        valid_changes = [float(value) for value in changes if value is not None]
        combined_change = statistics.fmean(valid_changes) if valid_changes else None

        source_start = start + args.source_frame_offset
        source_end = end - 1 + args.source_frame_offset
        mask_rows = [
            mask_by_frame[frame] for frame in range(source_start, source_end + 1)
            if frame in mask_by_frame
        ]
        kept_added = sum(int(number(row, "kept_added_pixels", 0.0) or 0.0) for row in mask_rows)
        raw_added = sum(int(number(row, "raw_added_pixels", 0.0) or 0.0) for row in mask_rows)
        policy_rejected = sum(
            int(number(row, "policy_rejected_pixels", 0.0) or 0.0) for row in mask_rows
        )
        representative_source = source_start
        if mask_rows:
            representative_source = int(max(
                mask_rows,
                key=lambda row: int(number(row, "kept_added_pixels", 0.0) or 0.0),
            )["frame_index"])

        windows.append({
            "window_id": len(windows),
            "trajectory_start": start,
            "trajectory_end_inclusive": end - 1,
            "source_frame_start": source_start,
            "source_frame_end_inclusive": source_end,
            "representative_source_frame": representative_source,
            "frames": end - start,
            "matched_samples": candidate_abs["matched_samples"],
            "kept_added_pixels": kept_added,
            "raw_added_pixels": raw_added,
            "policy_rejected_pixels": policy_rejected,
            "dynamic_discard_baseline": baseline_front["dynamic_discard_sum"],
            "dynamic_discard_candidate": candidate_front["dynamic_discard_sum"],
            "dynamic_discard_delta": (
                int(candidate_front["dynamic_discard_sum"])
                - int(baseline_front["dynamic_discard_sum"])
            ),
            "features_after_baseline_mean": baseline_front["features_after_mean"],
            "features_after_candidate_mean": candidate_front["features_after_mean"],
            "features_after_change_pct": percentage_change(
                baseline_front["features_after_mean"], candidate_front["features_after_mean"]
            ),
            "ekf_updates_baseline": baseline_front["ekf_updates"],
            "ekf_updates_candidate": candidate_front["ekf_updates"],
            "visual_correction_baseline_rmse_m": baseline_front["visual_correction_rmse_m"],
            "visual_correction_candidate_rmse_m": candidate_front["visual_correction_rmse_m"],
            "ate_baseline_rmse_m": baseline_abs["ate_rmse_m"],
            "ate_candidate_rmse_m": candidate_abs["ate_rmse_m"],
            "ate_change_pct": percentage_change(
                baseline_abs["ate_rmse_m"], candidate_abs["ate_rmse_m"]
            ),
            "absolute_yaw_baseline_rmse_deg": baseline_abs["yaw_rmse_deg"],
            "absolute_yaw_candidate_rmse_deg": candidate_abs["yaw_rmse_deg"],
            "absolute_yaw_change_pct": percentage_change(
                baseline_abs["yaw_rmse_deg"], candidate_abs["yaw_rmse_deg"]
            ),
            "absolute_yaw_baseline_mean_deg": baseline_abs["yaw_mean_deg"],
            "absolute_yaw_candidate_mean_deg": candidate_abs["yaw_mean_deg"],
            "adjacent_rpe_baseline_rmse_m": baseline_abs["adjacent_rpe_rmse_m"],
            "adjacent_rpe_candidate_rmse_m": candidate_abs["adjacent_rpe_rmse_m"],
            "time_rpe_pairs": time_comparison["pairs_candidate"],
            "time_translation_baseline_rmse_m": time_comparison["translation_rmse_baseline_m"],
            "time_translation_candidate_rmse_m": time_comparison["translation_rmse_candidate_m"],
            "time_translation_change_pct": time_comparison["translation_change_pct"],
            "time_yaw_baseline_rmse_deg": time_comparison["yaw_rmse_baseline_deg"],
            "time_yaw_candidate_rmse_deg": time_comparison["yaw_rmse_candidate_deg"],
            "time_yaw_change_pct": time_comparison["yaw_change_pct"],
            "distance_rpe_pairs": distance_comparison["pairs_candidate"],
            "distance_translation_baseline_rmse_m": distance_comparison["translation_rmse_baseline_m"],
            "distance_translation_candidate_rmse_m": distance_comparison["translation_rmse_candidate_m"],
            "distance_translation_change_pct": distance_comparison["translation_change_pct"],
            "distance_yaw_baseline_rmse_deg": distance_comparison["yaw_rmse_baseline_deg"],
            "distance_yaw_candidate_rmse_deg": distance_comparison["yaw_rmse_candidate_deg"],
            "distance_yaw_change_pct": distance_comparison["yaw_change_pct"],
            "combined_translation_change_pct": combined_change,
        })

    positive = non_overlapping_ranked(windows, args.top_k, reverse=False)
    negative = non_overlapping_ranked(windows, args.top_k, reverse=True)
    positive_rows = [{"rank": rank, **row} for rank, row in enumerate(positive, 1)]
    negative_rows = [{"rank": rank, **row} for rank, row in enumerate(negative, 1)]
    selected_frames = []
    for label, rows in (("positive", positive_rows), ("negative", negative_rows)):
        for row in rows:
            selected_frames.append({
                "class": label,
                "rank": row["rank"],
                "source_frame": row["representative_source_frame"],
                "trajectory_index": int(row["representative_source_frame"])
                - args.source_frame_offset,
                "window_start": row["trajectory_start"],
                "window_end_inclusive": row["trajectory_end_inclusive"],
                "combined_translation_change_pct": row["combined_translation_change_pct"],
                "kept_added_pixels": row["kept_added_pixels"],
                "dynamic_discard_delta": row["dynamic_discard_delta"],
            })

    write_csv(output_dir / "windows.csv", windows)
    write_csv(output_dir / "positive_windows.csv", positive_rows)
    write_csv(output_dir / "negative_windows.csv", negative_rows)
    write_csv(output_dir / "selected_frames.csv", selected_frames)
    summary = {
        "schema": "c3_interval_diagnostics_v1",
        "baseline_frontend": str(args.baseline_frontend.resolve()),
        "candidate_frontend": str(args.candidate_frontend.resolve()),
        "baseline_absolute": str(args.baseline_absolute.resolve()),
        "candidate_absolute": str(args.candidate_absolute.resolve()),
        "baseline_rpe": str(args.baseline_rpe.resolve()),
        "candidate_rpe": str(args.candidate_rpe.resolve()),
        "candidate_mask_frames": str(args.candidate_mask_frames.resolve()),
        "window_size": args.window_size,
        "step": args.step,
        "time_delta_s": args.time_delta,
        "distance_delta_m": args.distance_delta,
        "source_frame_offset": args.source_frame_offset,
        "window_count": len(windows),
        "positive_window_count": len(positive_rows),
        "negative_window_count": len(negative_rows),
        "ranking": (
            "mean percentage change of translation RMSE for the selected "
            "fixed-time and fixed-distance RPE; lower is better"
        ),
        "index_contract": (
            "trajectory_index 0 == frontend CSV row 0 == source/mask frame "
            f"{args.source_frame_offset}"
        ),
        "limitations": [
            "ATE and absolute yaw use each full trajectory's global SE(2) alignment.",
            "RPE pairs are assigned to a window by their start trajectory index.",
            "Mask additions have no pixel-level dynamic ground truth in KAIST urban31.",
        ],
        "positive_windows": positive_rows,
        "negative_windows": negative_rows,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[完成] 窗口={len(windows)} 正向={len(positive_rows)} "
        f"负向={len(negative_rows)} 输出={output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

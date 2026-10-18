#!/usr/bin/env python3
"""Compare two aligned frontend diagnostic CSV files from short SLAM runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_csv", type=Path)
    parser.add_argument("candidate_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--segment-size", type=int, default=100)
    parser.add_argument(
        "--allow-common-prefix",
        action="store_true",
        help="Compare the strictly aligned common prefix when CSV lengths differ.",
    )
    parser.add_argument("--timestamp-tolerance-s", type=float, default=1e-6)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"前端CSV为空: {path}")
    required = {
        "timestamp", "frame_index", "mask_status", "features_before",
        "features_after", "dynamic_new", "dynamic_history", "map_points",
        "ekf_updated", "correction_dx", "correction_dy", "correction_dyaw",
        "occupied_grid_count",
    }
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"{path}缺少字段: {sorted(missing)}")
    return rows


def number(row: dict[str, str], key: str) -> float:
    return float(row.get(key, "0") or 0)


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    ratio = position - lower
    return ordered[lower] * (1.0 - ratio) + ordered[upper] * ratio


def series_summary(values) -> dict[str, float | int | None]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {"count": 0, "mean": None, "rmse": None, "p95": None, "max_abs": None}
    return {
        "count": len(finite),
        "mean": statistics.fmean(finite),
        "rmse": math.sqrt(statistics.fmean(value * value for value in finite)),
        "p95": percentile([abs(value) for value in finite], 0.95),
        "max_abs": max(abs(value) for value in finite),
    }


def run_summary(rows: list[dict[str, str]]) -> dict[str, object]:
    corrections_m = [math.hypot(number(row, "correction_dx"), number(row, "correction_dy")) for row in rows]
    corrections_yaw = [math.degrees(number(row, "correction_dyaw")) for row in rows]
    statuses: dict[str, int] = {}
    for row in rows:
        status = row["mask_status"]
        statuses[status] = statuses.get(status, 0) + 1
    updates = sum(int(number(row, "ekf_updated")) for row in rows)
    return {
        "frames": len(rows),
        "mask_status_counts": statuses,
        "ekf_updates": updates,
        "ekf_update_rate": updates / len(rows),
        "features_before": series_summary(number(row, "features_before") for row in rows),
        "features_after": series_summary(number(row, "features_after") for row in rows),
        "occupied_grid_count": series_summary(number(row, "occupied_grid_count") for row in rows),
        "map_points": series_summary(number(row, "map_points") for row in rows),
        "dynamic_new_sum": int(sum(number(row, "dynamic_new") for row in rows)),
        "dynamic_history_sum": int(sum(number(row, "dynamic_history") for row in rows)),
        "visual_correction_m": series_summary(corrections_m),
        "visual_correction_yaw_deg": series_summary(corrections_yaw),
    }


def percent_change(baseline: float | None, candidate: float | None) -> float | None:
    if baseline is None or candidate is None or baseline == 0:
        return None
    return 100.0 * (candidate - baseline) / baseline


def aligned_rows(
    baseline,
    candidate,
    allow_common_prefix=False,
    timestamp_tolerance_s=1e-6,
):
    if len(baseline) != len(candidate) and not allow_common_prefix:
        raise ValueError(f"CSV帧数不同: {len(baseline)} vs {len(candidate)}")
    for index, (left, right) in enumerate(zip(baseline, candidate)):
        if left["frame_index"] != right["frame_index"]:
            raise ValueError(
                f"第{index}行帧号不一致: "
                f"{left['frame_index']} vs {right['frame_index']}"
            )
        try:
            timestamp_delta = abs(float(left["timestamp"]) - float(right["timestamp"]))
        except ValueError as error:
            raise ValueError(f"第{index}行时间戳无法解析") from error
        if timestamp_delta > timestamp_tolerance_s:
            raise ValueError(
                f"第{index}行时间戳不一致: {left['timestamp']} vs "
                f"{right['timestamp']} (差{timestamp_delta:.9g}s)"
            )
        yield left, right


def comparison_metrics(baseline_summary, candidate_summary) -> dict[str, object]:
    paths = {
        "ekf_update_rate": ("ekf_update_rate", None),
        "features_after_mean": ("features_after", "mean"),
        "occupied_grid_mean": ("occupied_grid_count", "mean"),
        "map_points_mean": ("map_points", "mean"),
        "correction_m_rmse": ("visual_correction_m", "rmse"),
        "correction_m_max": ("visual_correction_m", "max_abs"),
        "correction_yaw_rmse_deg": ("visual_correction_yaw_deg", "rmse"),
        "correction_yaw_max_deg": ("visual_correction_yaw_deg", "max_abs"),
    }
    result = {}
    for label, (first, second) in paths.items():
        baseline = baseline_summary[first] if second is None else baseline_summary[first][second]
        candidate = candidate_summary[first] if second is None else candidate_summary[first][second]
        result[label] = {
            "baseline": baseline,
            "candidate": candidate,
            "change_pct": percent_change(baseline, candidate),
        }
    return result


def frame_record(left, right) -> dict[str, object]:
    left_correction = math.hypot(number(left, "correction_dx"), number(left, "correction_dy"))
    right_correction = math.hypot(number(right, "correction_dx"), number(right, "correction_dy"))
    return {
        "frame_index": left["frame_index"],
        "timestamp": left["timestamp"],
        "baseline_mask_status": left["mask_status"],
        "candidate_mask_status": right["mask_status"],
        "baseline_features_after": int(number(left, "features_after")),
        "candidate_features_after": int(number(right, "features_after")),
        "features_after_delta": int(number(right, "features_after") - number(left, "features_after")),
        "baseline_dynamic": int(number(left, "dynamic_new") + number(left, "dynamic_history")),
        "candidate_dynamic": int(number(right, "dynamic_new") + number(right, "dynamic_history")),
        "dynamic_delta": int(number(right, "dynamic_new") + number(right, "dynamic_history") - number(left, "dynamic_new") - number(left, "dynamic_history")),
        "baseline_ekf_updated": int(number(left, "ekf_updated")),
        "candidate_ekf_updated": int(number(right, "ekf_updated")),
        "baseline_correction_m": left_correction,
        "candidate_correction_m": right_correction,
        "correction_m_delta": right_correction - left_correction,
        "baseline_correction_yaw_deg": math.degrees(number(left, "correction_dyaw")),
        "candidate_correction_yaw_deg": math.degrees(number(right, "correction_dyaw")),
    }


def segment_records(frame_rows: list[dict[str, object]], segment_size: int):
    result = []
    for start in range(0, len(frame_rows), segment_size):
        rows = frame_rows[start : start + segment_size]
        result.append({
            "segment": f"{rows[0]['frame_index']}-{rows[-1]['frame_index']}",
            "frames": len(rows),
            "dynamic_delta_sum": sum(int(row["dynamic_delta"]) for row in rows),
            "features_after_delta_mean": statistics.fmean(float(row["features_after_delta"]) for row in rows),
            "candidate_fewer_features_frames": sum(int(row["features_after_delta"]) < 0 for row in rows),
            "ekf_result_changed_frames": sum(row["baseline_ekf_updated"] != row["candidate_ekf_updated"] for row in rows),
            "correction_m_delta_mean": statistics.fmean(float(row["correction_m_delta"]) for row in rows),
        })
    return result


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    if args.segment_size <= 0:
        print("[错误] segment-size必须大于0", file=sys.stderr)
        return 2
    if args.timestamp_tolerance_s < 0:
        print("[错误] timestamp-tolerance-s不能为负数", file=sys.stderr)
        return 2
    output_dir = args.output_dir.resolve()
    summary_path = output_dir / "comparison_summary.json"
    frame_path = output_dir / "frame_comparison.csv"
    segment_path = output_dir / "segment_comparison.csv"
    if not args.overwrite and any(path.exists() for path in (summary_path, frame_path, segment_path)):
        print("[错误] 输出已存在；请使用--overwrite或新目录", file=sys.stderr)
        return 2
    try:
        baseline_rows = read_rows(args.baseline_csv.resolve())
        candidate_rows = read_rows(args.candidate_csv.resolve())
        pairs = list(aligned_rows(
            baseline_rows,
            candidate_rows,
            allow_common_prefix=args.allow_common_prefix,
            timestamp_tolerance_s=args.timestamp_tolerance_s,
        ))
    except (OSError, ValueError, KeyError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2
    compared_baseline_rows = [left for left, _ in pairs]
    compared_candidate_rows = [right for _, right in pairs]
    baseline_summary = run_summary(compared_baseline_rows)
    candidate_summary = run_summary(compared_candidate_rows)
    frames = [frame_record(left, right) for left, right in pairs]
    segments = segment_records(frames, args.segment_size)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(frame_path, frames)
    write_csv(segment_path, segments)
    summary = {
        "schema": "frontend_short_run_comparison_v2",
        "baseline_csv": str(args.baseline_csv.resolve()),
        "candidate_csv": str(args.candidate_csv.resolve()),
        "frame_alignment_verified": True,
        "alignment": {
            "mode": "strict_common_prefix" if args.allow_common_prefix else "strict_equal_length",
            "timestamp_tolerance_s": args.timestamp_tolerance_s,
            "baseline_total_rows": len(baseline_rows),
            "candidate_total_rows": len(candidate_rows),
            "compared_rows": len(pairs),
            "baseline_uncompared_tail_rows": len(baseline_rows) - len(pairs),
            "candidate_uncompared_tail_rows": len(candidate_rows) - len(pairs),
        },
        "baseline": baseline_summary,
        "candidate": candidate_summary,
        "comparison": comparison_metrics(baseline_summary, candidate_summary),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[完成] 对齐帧={len(frames)} 输出={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

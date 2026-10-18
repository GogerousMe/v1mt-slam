#!/usr/bin/env python3
"""Summarize real KLT feature decisions from the optional frontend trace CSV."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


REQUIRED_COLUMNS = {
    "timestamp", "frame_index", "feature_id", "x", "y", "is_new",
    "filter_mask_class", "reference_mask_class", "decision", "relation",
}


def read_windows(path: Path, label: str) -> list[dict[str, object]]:
    windows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            windows.append({
                "class": label,
                "rank": int(row["rank"]),
                "trajectory_start": int(row["trajectory_start"]),
                "trajectory_end_inclusive": int(row["trajectory_end_inclusive"]),
                "source_frame_start": int(row["source_frame_start"]),
                "source_frame_end_inclusive": int(row["source_frame_end_inclusive"]),
                "combined_translation_change_pct": float(
                    row["combined_translation_change_pct"]
                ),
            })
    return windows


def empty_stats() -> dict[str, object]:
    return {
        "tracked": 0,
        "discarded": 0,
        "baseline_dynamic": 0,
        "added_from_unknown": 0,
        "added_from_static": 0,
        "reference_unavailable": 0,
        "discarded_new": 0,
        "discarded_history": 0,
        "added_new": 0,
        "added_history": 0,
        "added_age_sum": 0,
        "added_age_max": 0,
        "added_history_age_sum": 0,
        "added_history_age_max": 0,
        "left": 0,
        "center": 0,
        "right": 0,
        "top": 0,
        "middle": 0,
        "bottom": 0,
        "added_left": 0,
        "added_center": 0,
        "added_right": 0,
        "added_top": 0,
        "added_middle": 0,
        "added_bottom": 0,
        "discard_grids": set(),
        "added_grids": set(),
    }


def update_stats(
    stats: dict[str, object], row: dict[str, str], width: int, height: int,
    grid_cols: int, grid_rows: int, track_age_frames: int = 1,
) -> None:
    stats["tracked"] = int(stats["tracked"]) + 1
    if row["decision"] != "discard_dynamic":
        return
    stats["discarded"] = int(stats["discarded"]) + 1
    relation = row["relation"]
    if relation in stats:
        stats[relation] = int(stats[relation]) + 1
    is_new = int(row["is_new"]) != 0
    stats["discarded_new" if is_new else "discarded_history"] = (
        int(stats["discarded_new" if is_new else "discarded_history"]) + 1
    )
    if relation == "added_from_unknown":
        stats["added_new" if is_new else "added_history"] = (
            int(stats["added_new" if is_new else "added_history"]) + 1
        )
        stats["added_age_sum"] = int(stats["added_age_sum"]) + track_age_frames
        stats["added_age_max"] = max(int(stats["added_age_max"]), track_age_frames)
        if not is_new:
            stats["added_history_age_sum"] = (
                int(stats["added_history_age_sum"]) + track_age_frames
            )
            stats["added_history_age_max"] = max(
                int(stats["added_history_age_max"]), track_age_frames
            )
    x, y = float(row["x"]), float(row["y"])
    horizontal = "left" if x < width / 3 else ("center" if x < 2 * width / 3 else "right")
    vertical = "top" if y < height / 3 else ("middle" if y < 2 * height / 3 else "bottom")
    stats[horizontal] = int(stats[horizontal]) + 1
    stats[vertical] = int(stats[vertical]) + 1
    grid_x = min(max(int(x * grid_cols / width), 0), grid_cols - 1)
    grid_y = min(max(int(y * grid_rows / height), 0), grid_rows - 1)
    grid = grid_y * grid_cols + grid_x
    stats["discard_grids"].add(grid)
    if relation == "added_from_unknown":
        stats[f"added_{horizontal}"] = int(stats[f"added_{horizontal}"]) + 1
        stats[f"added_{vertical}"] = int(stats[f"added_{vertical}"]) + 1
        stats["added_grids"].add(grid)


def finalize_stats(stats: dict[str, object]) -> dict[str, object]:
    result = dict(stats)
    result["discard_grid_count"] = len(result.pop("discard_grids"))
    result["added_grid_count"] = len(result.pop("added_grids"))
    discarded = int(result["discarded"])
    added = int(result["added_from_unknown"])
    result["discard_ratio"] = discarded / int(result["tracked"]) if result["tracked"] else 0.0
    result["added_ratio_of_discarded"] = added / discarded if discarded else 0.0
    result["added_history_ratio"] = int(result["added_history"]) / added if added else 0.0
    result["added_age_mean_frames"] = (
        int(result["added_age_sum"]) / added if added else 0.0
    )
    result["added_history_age_mean_frames"] = (
        int(result["added_history_age_sum"]) / int(result["added_history"])
        if result["added_history"] else 0.0
    )
    return result


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feature_trace_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--positive-windows", type=Path, required=True)
    parser.add_argument("--negative-windows", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=560)
    parser.add_argument("--grid-cols", type=int, default=8)
    parser.add_argument("--grid-rows", type=int, default=4)
    parser.add_argument(
        "--frontend-to-trajectory-offset", type=int, default=-1,
        help="trajectory_index = frontend frame_index + offset (urban31 default: -1)",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if min(args.width, args.height, args.grid_cols, args.grid_rows) <= 0:
        print("[错误] 图像和网格尺寸必须为正数", file=sys.stderr)
        return 2
    try:
        windows = read_windows(args.positive_windows, "positive")
        windows += read_windows(args.negative_windows, "negative")
    except (OSError, KeyError, ValueError) as error:
        print(f"[错误] 无法读取窗口: {error}", file=sys.stderr)
        return 2

    outputs = [args.output_dir / name for name in (
        "frames.csv", "intervals.csv", "selected_added_features.csv", "summary.json"
    )]
    if not args.overwrite and any(path.exists() for path in outputs):
        print("[错误] 输出已存在；请使用--overwrite或新目录", file=sys.stderr)
        return 2
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frame_stats: dict[int, dict[str, object]] = defaultdict(empty_stats)
    interval_stats = [empty_stats() for _ in windows]
    totals = empty_stats()
    decisions: Counter[str] = Counter()
    relations: Counter[str] = Counter()
    selected_added: list[dict[str, object]] = []
    first_seen_frame: dict[int, int] = {}
    first_frame = None
    last_frame = None
    try:
        with args.feature_trace_csv.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            missing = REQUIRED_COLUMNS.difference(reader.fieldnames or [])
            if missing:
                raise ValueError("feature trace缺少列: " + ",".join(sorted(missing)))
            for row in reader:
                frame = int(row["frame_index"])
                feature_id = int(row["feature_id"])
                first_seen_frame.setdefault(feature_id, frame)
                track_age_frames = frame - first_seen_frame[feature_id] + 1
                trajectory = frame + args.frontend_to_trajectory_offset
                first_frame = frame if first_frame is None else min(first_frame, frame)
                last_frame = frame if last_frame is None else max(last_frame, frame)
                decisions[row["decision"]] += 1
                relations[row["relation"]] += 1
                update_stats(
                    totals, row, args.width, args.height, args.grid_cols, args.grid_rows,
                    track_age_frames,
                )
                update_stats(
                    frame_stats[frame], row, args.width, args.height,
                    args.grid_cols, args.grid_rows, track_age_frames,
                )
                for index, window in enumerate(windows):
                    if (int(window["trajectory_start"]) <= trajectory <=
                            int(window["trajectory_end_inclusive"])):
                        update_stats(
                            interval_stats[index], row, args.width, args.height,
                            args.grid_cols, args.grid_rows, track_age_frames,
                        )
                        if (row["decision"] == "discard_dynamic" and
                                row["relation"] == "added_from_unknown"):
                            selected_added.append({
                                "class": window["class"],
                                "rank": window["rank"],
                                "trajectory_index": trajectory,
                                "frame_index": frame,
                                "timestamp": row["timestamp"],
                                "feature_id": row["feature_id"],
                                "x": row["x"],
                                "y": row["y"],
                                "is_new": row["is_new"],
                                "track_age_frames": track_age_frames,
                            })
    except (OSError, KeyError, ValueError) as error:
        print(f"[错误] 无法分析feature trace: {error}", file=sys.stderr)
        return 2

    frame_rows = []
    for frame in sorted(frame_stats):
        frame_rows.append({"frame_index": frame, **finalize_stats(frame_stats[frame])})
    interval_rows = []
    for window, stats in zip(windows, interval_stats):
        interval_rows.append({**window, **finalize_stats(stats)})
    write_csv(args.output_dir / "frames.csv", frame_rows)
    write_csv(args.output_dir / "intervals.csv", interval_rows)
    write_csv(args.output_dir / "selected_added_features.csv", selected_added)

    final_totals = finalize_stats(totals)
    summary = {
        "schema": "klt_feature_trace_analysis_v2",
        "feature_trace_csv": str(args.feature_trace_csv.resolve()),
        "frame_range": [first_frame, last_frame],
        "frontend_to_trajectory_offset": args.frontend_to_trajectory_offset,
        "image_shape_y_x": [args.height, args.width],
        "grid_shape_y_x": [args.grid_rows, args.grid_cols],
        "window_count": len(windows),
        "totals": final_totals,
        "decision_counts": dict(decisions),
        "relation_counts": dict(relations),
        "invariants": {
            "no_added_from_static_discard": final_totals["added_from_static"] == 0,
            "reference_available_for_all_discards": (
                final_totals["reference_unavailable"] == 0
            ),
        },
        "limitations": [
            "The trace records features after KLT tracking and before Mask filtering.",
            "Window labels describe trajectory gain/regression and are not dynamic ground truth.",
            "The reference Mask is read-only and does not affect SLAM state.",
        ],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[完成] 帧={len(frame_rows)} 跟踪点={final_totals['tracked']} "
        f"删除={final_totals['discarded']} C3新增删除={final_totals['added_from_unknown']} "
        f"输出={args.output_dir.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

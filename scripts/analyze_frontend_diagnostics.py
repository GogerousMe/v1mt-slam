#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare group B and group C frontend diagnostics without third-party packages."""

import argparse
import csv
import json
import math
import os
import statistics


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def number(row, key, default=0.0):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return default


def summary(values):
    values = [float(value) for value in values if math.isfinite(float(value))]
    if not values:
        return {"count": 0, "mean": None, "rmse": None, "max": None}
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "rmse": math.sqrt(statistics.fmean(value * value for value in values)),
        "max": max(abs(value) for value in values),
    }


def frontend_summary(rows):
    corrections = [math.hypot(number(row, "correction_dx"),
                              number(row, "correction_dy")) for row in rows]
    mask_ratios = [number(row, "mask_dynamic_pixel_ratio") for row in rows
                   if number(row, "mask_dynamic_pixel_ratio", -1.0) >= 0.0]
    return {
        "frames": len(rows),
        "ekf_updates": sum(int(number(row, "ekf_updated")) for row in rows),
        "update_rate": (sum(int(number(row, "ekf_updated")) for row in rows) /
                        len(rows) if rows else None),
        "features_before_mean": summary(number(row, "features_before") for row in rows)["mean"],
        "features_after_mean": summary(number(row, "features_after") for row in rows)["mean"],
        "lost_mean": summary(number(row, "lost_count") for row in rows)["mean"],
        "map_points_mean": summary(number(row, "map_points") for row in rows)["mean"],
        "occupied_grid_mean": summary(number(row, "occupied_grid_count") for row in rows)["mean"],
        "dynamic_new_sum": int(sum(number(row, "dynamic_new") for row in rows)),
        "dynamic_history_sum": int(sum(number(row, "dynamic_history") for row in rows)),
        "unknown_kept_sum": int(sum(number(row, "unknown_kept") for row in rows)),
        "mask_dynamic_ratio_mean": summary(mask_ratios)["mean"],
        "visual_correction_m": summary(corrections),
        "visual_correction_yaw_deg": summary(
            math.degrees(number(row, "correction_dyaw")) for row in rows),
    }


def percentage_change(baseline, candidate):
    if baseline is None or candidate is None or baseline == 0:
        return None
    return 100.0 * (candidate - baseline) / baseline


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def group_frontend(rows, segment_size):
    groups = {}
    for row in rows:
        frame = int(number(row, "frame_index", 1)) - 1
        segment = frame // segment_size
        groups.setdefault(segment, []).append(row)
    return groups


def segment_frontend_rows(b_rows, c_rows, segment_size):
    b_groups, c_groups = group_frontend(b_rows, segment_size), group_frontend(c_rows, segment_size)
    result = []
    for segment in sorted(set(b_groups) | set(c_groups)):
        start = segment * segment_size
        end = max(
            [int(number(row, "frame_index")) - 1
             for row in b_groups.get(segment, []) + c_groups.get(segment, [])]
        )
        b = frontend_summary(b_groups.get(segment, []))
        c = frontend_summary(c_groups.get(segment, []))
        result.append({
            "segment": "{}-{}".format(start, end),
            "b_updates": b["ekf_updates"],
            "c_updates": c["ekf_updates"],
            "b_features_after_mean": b["features_after_mean"],
            "c_features_after_mean": c["features_after_mean"],
            "features_after_change_pct": percentage_change(
                b["features_after_mean"], c["features_after_mean"]),
            "b_grid_mean": b["occupied_grid_mean"],
            "c_grid_mean": c["occupied_grid_mean"],
            "grid_change_pct": percentage_change(b["occupied_grid_mean"], c["occupied_grid_mean"]),
            "c_mask_dynamic_ratio_mean": c["mask_dynamic_ratio_mean"],
            "c_dynamic_new": c["dynamic_new_sum"],
            "c_dynamic_history": c["dynamic_history_sum"],
            "b_visual_correction_mean_m": b["visual_correction_m"]["mean"],
            "c_visual_correction_mean_m": c["visual_correction_m"]["mean"],
            "visual_correction_change_pct": percentage_change(
                b["visual_correction_m"]["mean"], c["visual_correction_m"]["mean"]),
        })
    return result


def group_rpe_pairs(rows, segment_size):
    groups = {}
    for row in rows:
        segment = int(number(row, "start_index")) // segment_size
        key = (segment, row["mode"], float(row["requested_delta"]))
        groups.setdefault(key, []).append(row)
    return groups


def segment_rpe_rows(b_rows, c_rows, segment_size):
    b_groups, c_groups = group_rpe_pairs(b_rows, segment_size), group_rpe_pairs(c_rows, segment_size)
    result = []
    for key in sorted(set(b_groups) | set(c_groups)):
        segment, mode, delta = key
        b = b_groups.get(key, [])
        c = c_groups.get(key, [])
        b_trans = summary(number(row, "translation_error_m") for row in b)
        c_trans = summary(number(row, "translation_error_m") for row in c)
        b_yaw = summary(number(row, "yaw_error_deg") for row in b)
        c_yaw = summary(number(row, "yaw_error_deg") for row in c)
        result.append({
            "segment": "{}-{}".format(segment * segment_size,
                                        (segment + 1) * segment_size - 1),
            "mode": mode,
            "delta": delta,
            "b_pairs": b_trans["count"],
            "c_pairs": c_trans["count"],
            "b_translation_rmse_m": b_trans["rmse"],
            "c_translation_rmse_m": c_trans["rmse"],
            "translation_change_pct": percentage_change(b_trans["rmse"], c_trans["rmse"]),
            "b_yaw_rmse_deg": b_yaw["rmse"],
            "c_yaw_rmse_deg": c_yaw["rmse"],
            "yaw_change_pct": percentage_change(b_yaw["rmse"], c_yaw["rmse"]),
        })
    return result


def trajectory_comparison(b_metrics, c_metrics):
    comparisons = {}
    paths = {
        "ate_rmse_m": ("ate_position_m", "rmse"),
        "absolute_yaw_rmse_deg": ("absolute_yaw_deg", "rmse"),
        "adjacent_rpe_rmse_m": ("legacy_adjacent_rpe_translation_m", "rmse"),
    }
    for label, path in paths.items():
        b = b_metrics[path[0]][path[1]]
        c = c_metrics[path[0]][path[1]]
        comparisons[label] = {"b": b, "c": c, "change_pct": percentage_change(b, c)}
    for mode in ("time", "distance"):
        for delta, b_values in b_metrics["se2_rpe"][mode].items():
            c_values = c_metrics["se2_rpe"][mode][delta]
            for metric, unit in (("translation_m", "translation_rmse"), ("yaw_deg", "yaw_rmse")):
                b = b_values[metric]["rmse"]
                c = c_values[metric]["rmse"]
                label = "{}_{}_{}".format(mode, delta, unit)
                comparisons[label] = {"b": b, "c": c, "change_pct": percentage_change(b, c)}
    return comparisons


def build_parser():
    parser = argparse.ArgumentParser(description="对比B/C逐帧前端诊断与分段RPE")
    parser.add_argument("--b-frontend", required=True)
    parser.add_argument("--c-frontend", required=True)
    parser.add_argument("--b-metrics", required=True)
    parser.add_argument("--c-metrics", required=True)
    parser.add_argument("--b-rpe-pairs", required=True)
    parser.add_argument("--c-rpe-pairs", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--segment-size", type=int, default=1000)
    return parser


def main():
    args = build_parser().parse_args()
    if args.segment_size <= 0:
        raise SystemExit("--segment-size必须大于0")
    b_frontend, c_frontend = read_csv(args.b_frontend), read_csv(args.c_frontend)
    if len(b_frontend) != len(c_frontend):
        raise SystemExit("B/C前端CSV帧数不同：{} vs {}".format(
            len(b_frontend), len(c_frontend)))
    b_metrics, c_metrics = read_json(args.b_metrics), read_json(args.c_metrics)
    b_pairs, c_pairs = read_csv(args.b_rpe_pairs), read_csv(args.c_rpe_pairs)

    output = os.path.abspath(args.output_dir)
    os.makedirs(output, exist_ok=True)
    overall = {
        "schema": "frontend_diagnostic_comparison_v1",
        "segment_size": args.segment_size,
        "trajectory": trajectory_comparison(b_metrics, c_metrics),
        "frontend": {"b": frontend_summary(b_frontend),
                     "c": frontend_summary(c_frontend)},
    }
    with open(os.path.join(output, "comparison_summary.json"), "w", encoding="utf-8") as stream:
        json.dump(overall, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    write_csv(os.path.join(output, "segment_frontend_comparison.csv"),
              segment_frontend_rows(b_frontend, c_frontend, args.segment_size))
    write_csv(os.path.join(output, "segment_rpe_comparison.csv"),
              segment_rpe_rows(b_pairs, c_pairs, args.segment_size))
    print("[完成] B/C诊断对比输出：{}".format(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

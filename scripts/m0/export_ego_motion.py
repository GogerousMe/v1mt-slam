#!/usr/bin/env python3
"""Export wheel/IMU self-motion over every consecutive M0 camera interval."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from m0_common import (
    cumulative_trapezoid,
    ensure_output_files_available,
    interpolate_scalar,
    read_manifest,
    read_numeric_csv,
    read_opencv_scalar,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interpolate KAIST wheel counters and integrate IMU wz at camera boundaries."
    )
    parser.add_argument("dataset", type=Path, help="KAIST sequence root")
    parser.add_argument("manifest", type=Path, help="frame_manifest.csv")
    parser.add_argument("output", type=Path, help="odom_delta.csv")
    parser.add_argument("--config", type=Path, default=Path("config/KAIST.yaml"))
    parser.add_argument(
        "--dataset-format",
        choices=["kaist", "cqu"],
        default="kaist",
        help="kaist reads sensor_data/encoder.csv & xsens_imu.csv (col 10); cqu reads encoder.csv & imu_data.csv (col 3)",
    )
    parser.add_argument("--max-frame-gap-s", type=float, default=0.25)
    parser.add_argument(
        "--project-imu-scale",
        type=float,
        default=1.04,
        help="Scale matching the current 0.52*(w0+w1)*dt project convention",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset = args.dataset.resolve()
    manifest_path = args.manifest.resolve()
    output_path = args.output.resolve()
    summary_path = output_path.with_suffix(".summary.json")
    if args.dataset_format == "cqu":
        encoder_path = dataset / "encoder.csv"
        imu_path = dataset / "imu_data.csv"
        imu_wz_col = 3
        imu_min_cols = 4
    else:
        encoder_path = dataset / "sensor_data" / "encoder.csv"
        imu_path = dataset / "sensor_data" / "xsens_imu.csv"
        imu_wz_col = 10
        imu_min_cols = 11

    try:
        ensure_output_files_available([output_path, summary_path], args.overwrite)
        manifest = read_manifest(manifest_path)
        kl = read_opencv_scalar(args.config, "Wheel.kl")
        kr = read_opencv_scalar(args.config, "Wheel.kr")
        wheel_base = read_opencv_scalar(args.config, "Wheel.b")
        encoder_ts, encoder_columns, encoder_skipped = read_numeric_csv(
            encoder_path, [1, 2], 3
        )
        imu_ts, imu_columns, imu_skipped = read_numeric_csv(
            imu_path, [imu_wz_col], imu_min_cols
        )
    except (OSError, ValueError, FileExistsError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    left_counts, right_counts = encoder_columns
    imu_wz = imu_columns[0]
    imu_integral = cumulative_trapezoid(imu_ts, imu_wz)
    frame_ts = [int(row["camera_timestamp_ns"]) for row in manifest]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "frame_index",
        "prev_frame_index",
        "t_prev_ns",
        "t_curr_ns",
        "dt_s",
        "delta_left_m",
        "delta_right_m",
        "delta_s_m",
        "delta_yaw_wheel_rad",
        "delta_yaw_imu_raw_rad",
        "delta_yaw_imu_project_rad",
        "valid",
        "status",
    ]
    valid_count = 0
    invalid_count = 0
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(1, len(frame_ts)):
            t_prev = frame_ts[index - 1]
            t_curr = frame_ts[index]
            dt_s = (t_curr - t_prev) * 1e-9
            statuses: list[str] = []
            if dt_s <= 0:
                statuses.append("non_positive_dt")
            elif dt_s > args.max_frame_gap_s:
                statuses.append("frame_gap")

            left_prev = interpolate_scalar(encoder_ts, left_counts, t_prev)
            left_curr = interpolate_scalar(encoder_ts, left_counts, t_curr)
            right_prev = interpolate_scalar(encoder_ts, right_counts, t_prev)
            right_curr = interpolate_scalar(encoder_ts, right_counts, t_curr)
            if None in (left_prev, left_curr, right_prev, right_curr):
                statuses.append("wheel_out_of_range")

            imu_prev = interpolate_scalar(imu_ts, imu_integral, t_prev)
            imu_curr = interpolate_scalar(imu_ts, imu_integral, t_curr)
            if imu_prev is None or imu_curr is None:
                statuses.append("imu_out_of_range")

            delta_left = None
            delta_right = None
            delta_s = None
            delta_yaw_wheel = None
            if "wheel_out_of_range" not in statuses:
                delta_left = (left_curr - left_prev) * kl
                delta_right = (right_curr - right_prev) * kr
                delta_s = 0.5 * (delta_left + delta_right)
                delta_yaw_wheel = (delta_right - delta_left) / wheel_base

            delta_yaw_imu_raw = None
            delta_yaw_imu_project = None
            if "imu_out_of_range" not in statuses:
                delta_yaw_imu_raw = imu_curr - imu_prev
                delta_yaw_imu_project = delta_yaw_imu_raw * args.project_imu_scale

            valid = not statuses
            valid_count += int(valid)
            invalid_count += int(not valid)

            def value_or_blank(value):
                return "" if value is None else f"{value:.12g}"

            writer.writerow(
                {
                    "frame_index": manifest[index]["frame_index"],
                    "prev_frame_index": manifest[index - 1]["frame_index"],
                    "t_prev_ns": t_prev,
                    "t_curr_ns": t_curr,
                    "dt_s": f"{dt_s:.12g}",
                    "delta_left_m": value_or_blank(delta_left),
                    "delta_right_m": value_or_blank(delta_right),
                    "delta_s_m": value_or_blank(delta_s),
                    "delta_yaw_wheel_rad": value_or_blank(delta_yaw_wheel),
                    "delta_yaw_imu_raw_rad": value_or_blank(delta_yaw_imu_raw),
                    "delta_yaw_imu_project_rad": value_or_blank(delta_yaw_imu_project),
                    "valid": int(valid),
                    "status": "ok" if valid else ";".join(statuses),
                }
            )

    summary = {
        "schema": "m0_ego_motion_v1",
        "dataset": str(dataset),
        "manifest": str(manifest_path),
        "config": str(args.config.resolve()),
        "frame_count": len(frame_ts),
        "interval_count": max(0, len(frame_ts) - 1),
        "valid_intervals": valid_count,
        "invalid_intervals": invalid_count,
        "max_frame_gap_s": args.max_frame_gap_s,
        "wheel": {"kl": kl, "kr": kr, "base_m": wheel_base},
        "imu": {
            "column": imu_wz_col,
            "dataset_format": args.dataset_format,
            "raw_integral": "trapezoidal integral of wz",
            "project_scale": args.project_imu_scale,
        },
        "encoder_records": len(encoder_ts),
        "imu_records": len(imu_ts),
        "encoder_skipped_rows": encoder_skipped,
        "imu_skipped_rows": imu_skipped,
    }
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
        stream.write("\n")

    print(
        f"[完成] 区间={len(frame_ts) - 1} 有效={valid_count} 无效={invalid_count} 输出={output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

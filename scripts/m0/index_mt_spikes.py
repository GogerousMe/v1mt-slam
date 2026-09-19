#!/usr/bin/env python3
"""Stream, validate and byte-index a dense 80x80x8 V1-MT spike-count TXT."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from m0_common import ensure_output_files_available, read_manifest


DIRECTION_NAMES = [
    "right",
    "up_right",
    "up",
    "up_left",
    "left",
    "down_left",
    "down",
    "down_right",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build random-access row offsets and per-frame statistics for V1-MT TXT."
    )
    parser.add_argument("spike_txt", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--width", type=int, default=80)
    parser.add_argument("--height", type=int, default=80)
    parser.add_argument("--directions", type=int, default=8)
    parser.add_argument("--frame-duration-ms", type=int, default=50)
    parser.add_argument("--active-threshold", type=float, default=0.0)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import numpy as np
    except ImportError:
        print("[错误] 需要 NumPy：无法 import numpy", file=sys.stderr)
        return 2

    spike_path = args.spike_txt.resolve()
    manifest_path = args.manifest.resolve()
    output_dir = args.output_dir.resolve()
    index_path = output_dir / "mt_index.csv"
    frame_summary_path = output_dir / "mt_frame_summary.csv"
    metadata_path = output_dir / "mt_index_summary.json"
    try:
        manifest = read_manifest(manifest_path)
        ensure_output_files_available(
            [index_path, frame_summary_path, metadata_path], args.overwrite
        )
    except (OSError, ValueError, FileExistsError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2
    if not spike_path.is_file():
        print(f"[错误] 脉冲TXT不存在：{spike_path}", file=sys.stderr)
        return 2

    expected_values = args.width * args.height * args.directions
    if args.directions != len(DIRECTION_NAMES):
        print("[错误] 当前方向定义要求 --directions=8", file=sys.stderr)
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    index_fields = [
        "frame_index",
        "camera_timestamp_ns",
        "byte_offset",
        "byte_length",
        "value_count",
        "valid",
        "error",
    ]
    summary_fields = [
        "frame_index",
        "camera_timestamp_ns",
        "total_spikes",
        "active_pixel_ratio",
        "mean_strength_active",
        "mean_direction_confidence_active",
        "dominant_direction",
        "dominant_direction_name",
    ]

    angles = np.radians(np.asarray([0, -45, -90, -135, 180, 135, 90, 45]))
    cosines = np.cos(angles)[:, None, None]
    sines = np.sin(angles)[:, None, None]
    response_rows = 0
    valid_rows = 0
    invalid_rows = 0

    with spike_path.open("rb") as spike_stream, index_path.open(
        "w", encoding="utf-8", newline=""
    ) as index_stream, frame_summary_path.open(
        "w", encoding="utf-8", newline=""
    ) as summary_stream:
        index_writer = csv.DictWriter(index_stream, fieldnames=index_fields)
        summary_writer = csv.DictWriter(summary_stream, fieldnames=summary_fields)
        index_writer.writeheader()
        summary_writer.writeheader()

        while True:
            byte_offset = spike_stream.tell()
            raw_line = spike_stream.readline()
            if not raw_line:
                break
            byte_length = len(raw_line)
            frame_index = response_rows
            response_rows += 1
            timestamp_ns = (
                manifest[frame_index]["camera_timestamp_ns"]
                if frame_index < len(manifest)
                else ""
            )
            error = ""
            try:
                text_line = raw_line.decode("ascii").strip().replace(",", " ")
                values = np.fromstring(text_line, dtype=np.float32, sep=" ")
                if values.size != expected_values:
                    error = f"expected_{expected_values}_values_got_{values.size}"
                elif not np.all(np.isfinite(values)):
                    error = "non_finite_value"
                elif np.any(values < 0):
                    error = "negative_value"
            except UnicodeDecodeError:
                values = np.empty(0, dtype=np.float32)
                error = "non_ascii_line"

            valid = not error
            index_writer.writerow(
                {
                    "frame_index": frame_index,
                    "camera_timestamp_ns": timestamp_ns,
                    "byte_offset": byte_offset,
                    "byte_length": byte_length,
                    "value_count": int(values.size),
                    "valid": int(valid),
                    "error": error,
                }
            )

            if valid:
                response = values.reshape(args.directions, args.height, args.width)
                direction_totals = response.sum(axis=(1, 2), dtype=np.float64)
                strength = response.sum(axis=0, dtype=np.float64)
                vx = (response * cosines).sum(axis=0, dtype=np.float64)
                vy = (response * sines).sum(axis=0, dtype=np.float64)
                active = strength > args.active_threshold
                active_count = int(active.sum())
                if active_count:
                    confidence = np.hypot(vx[active], vy[active]) / strength[active]
                    mean_strength = float(strength[active].mean())
                    mean_confidence = float(confidence.mean())
                else:
                    mean_strength = 0.0
                    mean_confidence = 0.0
                dominant_direction = int(direction_totals.argmax())
                summary_writer.writerow(
                    {
                        "frame_index": frame_index,
                        "camera_timestamp_ns": timestamp_ns,
                        "total_spikes": f"{float(direction_totals.sum()):.12g}",
                        "active_pixel_ratio": f"{active_count / (args.width * args.height):.12g}",
                        "mean_strength_active": f"{mean_strength:.12g}",
                        "mean_direction_confidence_active": f"{mean_confidence:.12g}",
                        "dominant_direction": dominant_direction,
                        "dominant_direction_name": DIRECTION_NAMES[dominant_direction],
                    }
                )
                valid_rows += 1
            else:
                invalid_rows += 1

            if args.progress_every > 0 and response_rows % args.progress_every == 0:
                print(
                    f"[进度] 已索引 {response_rows} 行，有效 {valid_rows}，无效 {invalid_rows}"
                )

    frame_count_match = response_rows == len(manifest)
    metadata = {
        "schema": "m0_mt_text_index_v1",
        "spike_txt": str(spike_path),
        "spike_txt_bytes": spike_path.stat().st_size,
        "manifest": str(manifest_path),
        "manifest_frames": len(manifest),
        "response_rows": response_rows,
        "frame_count_match": frame_count_match,
        "valid_rows": valid_rows,
        "invalid_rows": invalid_rows,
        "shape_y_x_direction": [args.height, args.width, args.directions],
        "flat_layout": "direction_y_x",
        "flat_index": "direction*height*width + y*width + x",
        "values_per_row": expected_values,
        "frame_duration_ms": args.frame_duration_ms,
        "direction_names": DIRECTION_NAMES,
        "direction_angles_image_deg": [0, -45, -90, -135, 180, 135, 90, 45],
        "frequency_scale_hz_per_count": 1000.0 / args.frame_duration_ms,
    }
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)
        stream.write("\n")

    print(
        f"[完成] TXT行={response_rows} manifest帧={len(manifest)} "
        f"有效={valid_rows} 无效={invalid_rows}"
    )
    print(f"[完成] 随机访问索引：{index_path}")
    if invalid_rows or not frame_count_match:
        print("[失败] TXT格式或帧数不满足M0接口约定", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

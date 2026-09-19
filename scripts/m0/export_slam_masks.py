#!/usr/bin/env python3
"""Export M0 three-state masks to a timestamped PNG contract for C++ SLAM."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from m0_common import ensure_output_files_available, read_manifest, read_opencv_scalar

CLASS_UNKNOWN = 0
CLASS_STATIC = 1
CLASS_DYNAMIC = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export full-resolution uint8 three-state masks and a timestamp manifest."
    )
    parser.add_argument("motion_residual", type=Path)
    parser.add_argument("frame_manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/KAIST.yaml"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        print(f"[错误] 缺少NumPy或OpenCV: {error}", file=sys.stderr)
        return 2

    residual_path = args.motion_residual.resolve()
    frame_manifest_path = args.frame_manifest.resolve()
    output_dir = args.output_dir.resolve()
    mask_dir = output_dir / "masks"
    output_manifest = output_dir / "mask_manifest.csv"
    metadata_path = output_dir / "metadata.json"
    try:
        ensure_output_files_available([output_manifest, metadata_path], args.overwrite)
        manifest = {
            int(row["frame_index"]): row for row in read_manifest(frame_manifest_path)
        }
        output_width = int(round(read_opencv_scalar(args.config, "Camera.width")))
        output_height = int(round(read_opencv_scalar(args.config, "Camera.height")))
        with np.load(residual_path) as archive:
            frame_indices = archive["frame_index"]
            timestamps = archive["camera_timestamp_ns"]
            class_masks = archive["class_mask"]
    except (OSError, ValueError, FileExistsError, KeyError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    if frame_indices.size == 0:
        print("[错误] motion_residual中没有帧", file=sys.stderr)
        return 2
    if frame_indices.size != timestamps.size or frame_indices.size != class_masks.shape[0]:
        print("[错误] frame_index、时间戳和Mask数量不一致", file=sys.stderr)
        return 2
    if class_masks.ndim != 3:
        print(f"[错误] class_mask应为[N,H,W]，实际为{class_masks.shape}", file=sys.stderr)
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    records = []
    class_totals = {CLASS_UNKNOWN: 0, CLASS_STATIC: 0, CLASS_DYNAMIC: 0}

    for local_index, frame_value in enumerate(frame_indices.tolist()):
        frame_index = int(frame_value)
        source_row = manifest.get(frame_index)
        if source_row is None:
            print(f"[错误] frame manifest缺少frame_index={frame_index}", file=sys.stderr)
            return 2
        timestamp_ns = int(timestamps[local_index])
        manifest_timestamp_ns = int(source_row["camera_timestamp_ns"])
        if timestamp_ns != manifest_timestamp_ns:
            print(
                f"[错误] frame={frame_index}时间戳不一致: "
                f"{timestamp_ns} vs {manifest_timestamp_ns}",
                file=sys.stderr,
            )
            return 2

        mask = class_masks[local_index].astype(np.uint8)
        values = set(int(value) for value in np.unique(mask).tolist())
        if not values.issubset({CLASS_UNKNOWN, CLASS_STATIC, CLASS_DYNAMIC}):
            print(f"[错误] frame={frame_index}存在非法类别值: {sorted(values)}", file=sys.stderr)
            return 2
        x0 = int(source_row.get("valid_x0", 0))
        y0 = int(source_row.get("valid_y0", 0))
        width = int(source_row.get("valid_width", mask.shape[1]))
        height = int(source_row.get("valid_height", mask.shape[0]))
        if x0 < 0 or y0 < 0 or x0 + width > mask.shape[1] or y0 + height > mask.shape[0]:
            print(f"[错误] frame={frame_index}有效ROI超出Mask范围", file=sys.stderr)
            return 2
        valid_mask = mask[y0 : y0 + height, x0 : x0 + width]
        full_resolution = cv2.resize(
            valid_mask, (output_width, output_height), interpolation=cv2.INTER_NEAREST
        )
        file_name = f"mask_{frame_index:05d}.png"
        relative_path = f"masks/{file_name}"
        if not cv2.imwrite(str(mask_dir / file_name), full_resolution):
            print(f"[错误] 无法写入Mask: {mask_dir / file_name}", file=sys.stderr)
            return 2

        counts = np.bincount(full_resolution.reshape(-1), minlength=3)
        for class_value in class_totals:
            class_totals[class_value] += int(counts[class_value])
        records.append(
            {
                "frame_index": frame_index,
                "camera_timestamp_ns": timestamp_ns,
                "mask_file": relative_path,
                "valid": 1,
                "unknown_pixels": int(counts[CLASS_UNKNOWN]),
                "static_pixels": int(counts[CLASS_STATIC]),
                "dynamic_pixels": int(counts[CLASS_DYNAMIC]),
                "dynamic_ratio": f"{int(counts[CLASS_DYNAMIC]) / full_resolution.size:.12g}",
            }
        )

    with output_manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    total_pixels = sum(class_totals.values())
    metadata = {
        "schema": "slam_dynamic_mask_v1",
        "source": str(residual_path),
        "frame_manifest": str(frame_manifest_path),
        "frame_count": len(records),
        "output_shape_y_x": [output_height, output_width],
        "class_encoding": {
            "UNKNOWN": CLASS_UNKNOWN,
            "STATIC": CLASS_STATIC,
            "DYNAMIC": CLASS_DYNAMIC,
        },
        "resize": "crop_valid_roi_then_nearest_neighbor",
        "statistics": {
            "unknown_pixels": class_totals[CLASS_UNKNOWN],
            "static_pixels": class_totals[CLASS_STATIC],
            "dynamic_pixels": class_totals[CLASS_DYNAMIC],
            "dynamic_ratio": class_totals[CLASS_DYNAMIC] / max(total_pixels, 1),
        },
    }
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(
        f"[完成] SLAM Mask={len(records)} 尺寸={output_width}x{output_height} "
        f"动态比例={metadata['statistics']['dynamic_ratio']:.4%} 输出={output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

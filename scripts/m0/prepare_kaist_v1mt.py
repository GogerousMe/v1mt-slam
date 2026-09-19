#!/usr/bin/env python3
"""Prepare letterboxed KAIST stereo-left frames for the 80x80 V1-MT input."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from m0_common import ensure_output_files_available


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert KAIST stereo-left Bayer frames to timestamped 80x80 V1-MT inputs."
    )
    parser.add_argument("dataset", type=Path, help="KAIST sequence root")
    parser.add_argument("output", type=Path, help="M0 preparation output directory")
    parser.add_argument("--start-ns", type=int, default=None)
    parser.add_argument("--end-ns", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--size", type=int, default=80)
    parser.add_argument("--jpeg-quality", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def to_gray_u8(raw, cv2):
    if raw.dtype.name != "uint8":
        raw = cv2.normalize(raw, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
    if raw.ndim == 2:
        color = cv2.cvtColor(raw, cv2.COLOR_BayerRG2RGB)
        return cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)
    if raw.ndim == 3 and raw.shape[2] == 3:
        return cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    if raw.ndim == 3 and raw.shape[2] == 4:
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape: {raw.shape}")


def letterbox_square(gray, target_size: int, cv2):
    source_height, source_width = gray.shape[:2]
    scale = min(target_size / source_width, target_size / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(
        gray, (resized_width, resized_height), interpolation=cv2.INTER_AREA
    )
    pad_x = target_size - resized_width
    pad_y = target_size - resized_height
    pad_left = pad_x // 2
    pad_right = pad_x - pad_left
    pad_top = pad_y // 2
    pad_bottom = pad_y - pad_top
    output = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=0,
    )
    return output, scale, pad_left, pad_top, resized_width, resized_height


def iter_stereo_timestamps(path: Path):
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as stream:
        for row in csv.reader(stream):
            if len(row) < 2 or row[1].strip() != "stereo":
                continue
            timestamp_text = row[0].strip()
            try:
                timestamp_ns = int(timestamp_text)
            except ValueError:
                continue
            yield timestamp_ns, timestamp_text


def main() -> int:
    args = parse_args()
    try:
        import cv2
    except ImportError:
        print("[错误] 需要 Python OpenCV：无法 import cv2", file=sys.stderr)
        return 2

    dataset = args.dataset.resolve()
    output = args.output.resolve()
    data_stamp = dataset / "sensor_data" / "data_stamp.csv"
    image_dir = dataset / "image" / "stereo_left"
    manifest_path = output / "frame_manifest.csv"
    metadata_path = output / "metadata.yaml"
    input_dir = output / "v1mt_input"

    if not data_stamp.is_file() or not image_dir.is_dir():
        print(f"[错误] KAIST目录不完整：{dataset}", file=sys.stderr)
        return 2
    try:
        ensure_output_files_available([manifest_path, metadata_path], args.overwrite)
    except FileExistsError as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    input_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    stereo_events = 0
    missing_images = 0
    first_geometry = None

    for timestamp_ns, timestamp_text in iter_stereo_timestamps(data_stamp):
        if args.start_ns is not None and timestamp_ns < args.start_ns:
            continue
        if args.end_ns is not None and timestamp_ns > args.end_ns:
            continue
        stereo_events += 1
        source_path = image_dir / f"{timestamp_text}.png"
        if not source_path.is_file():
            missing_images += 1
            continue
        raw = cv2.imread(str(source_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            missing_images += 1
            continue
        try:
            gray = to_gray_u8(raw, cv2)
            prepared, scale, pad_left, pad_top, valid_width, valid_height = (
                letterbox_square(gray, args.size, cv2)
            )
        except (ValueError, cv2.error) as error:
            print(f"[警告] 跳过无法转换的图像 {source_path}: {error}", file=sys.stderr)
            missing_images += 1
            continue

        ordinal = len(rows) + 1
        output_name = f"in{ordinal:05d}.jpg"
        output_path = input_dir / output_name
        ok = cv2.imwrite(
            str(output_path), prepared, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality]
        )
        if not ok:
            print(f"[错误] 无法写入图像：{output_path}", file=sys.stderr)
            return 2

        geometry = (
            int(gray.shape[1]),
            int(gray.shape[0]),
            float(scale),
            int(pad_left),
            int(pad_top),
            int(valid_width),
            int(valid_height),
        )
        if first_geometry is None:
            first_geometry = geometry
        elif geometry != first_geometry:
            print(f"[错误] 图像尺寸在序列中发生变化：{source_path}", file=sys.stderr)
            return 2

        rows.append(
            {
                "frame_index": ordinal - 1,
                "input_ordinal": ordinal,
                "input_file": f"v1mt_input/{output_name}",
                "camera_timestamp_ns": timestamp_ns,
                "source_image": f"image/stereo_left/{timestamp_text}.png",
                "valid_x0": pad_left,
                "valid_y0": pad_top,
                "valid_width": valid_width,
                "valid_height": valid_height,
            }
        )
        if args.max_frames is not None and len(rows) >= args.max_frames:
            break

        if len(rows) % 500 == 0:
            print(f"[进度] 已准备 {len(rows)} 帧")

    if not rows or first_geometry is None:
        print("[错误] 没有生成任何V1-MT输入帧", file=sys.stderr)
        return 2

    fieldnames = list(rows[0].keys())
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    source_width, source_height, scale, pad_left, pad_top, valid_width, valid_height = (
        first_geometry
    )
    metadata = {
        "schema": "m0_kaist_v1mt_input_v1",
        "dataset": str(dataset),
        "source_width": source_width,
        "source_height": source_height,
        "target_width": args.size,
        "target_height": args.size,
        "scale": scale,
        "padding": {
            "left": pad_left,
            "right": args.size - valid_width - pad_left,
            "top": pad_top,
            "bottom": args.size - valid_height - pad_top,
        },
        "valid_roi_xywh": [pad_left, pad_top, valid_width, valid_height],
        "stereo_events_considered": stereo_events,
        "prepared_frames": len(rows),
        "missing_or_unreadable_images": missing_images,
        "filename_pattern": "in%05d.jpg",
        "first_timestamp_ns": int(rows[0]["camera_timestamp_ns"]),
        "last_timestamp_ns": int(rows[-1]["camera_timestamp_ns"]),
    }
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)
        stream.write("\n")

    print(f"[完成] stereo事件={stereo_events} 生成={len(rows)} 缺失/失败={missing_images}")
    print(f"[完成] V1-MT输入：{input_dir}")
    print(f"[完成] 帧清单：{manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

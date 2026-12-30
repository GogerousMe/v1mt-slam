#!/usr/bin/env python3
"""Prepare letterboxed CQU campus RGB JPEG frames for the 80x80 V1-MT input."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from m0_common import ensure_output_files_available

CQU_IMAGE_TOPIC = "/ascamera_hp60c_ln_1/rgb/image0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert CQU RGB JPEG frames to timestamped 80x80 V1-MT inputs."
    )
    parser.add_argument("dataset", type=Path, help="CQU sequence root (containing data_stamp.csv & imagesave/)")
    parser.add_argument("output", type=Path, help="M0 preparation output directory")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--size", type=int, default=80)
    parser.add_argument("--jpeg-quality", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def letterbox_square(gray, target_size: int, cv2):
    source_height, source_width = gray.shape[:2]
    scale = min(target_size / source_width, target_size / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(gray, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    pad_x = target_size - resized_width
    pad_y = target_size - resized_height
    pad_left = pad_x // 2
    pad_right = pad_x - pad_left
    pad_top = pad_y // 2
    pad_bottom = pad_y - pad_top
    output = cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0
    )
    return output, scale, pad_left, pad_top, resized_width, resized_height


def iter_cqu_image_timestamps(path: Path):
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as stream:
        for row in csv.reader(stream):
            if len(row) < 2 or row[1].strip() != CQU_IMAGE_TOPIC:
                continue
            ts_text = row[0].strip()
            try:
                ts_ns = int(ts_text)
            except ValueError:
                continue
            yield ts_ns, ts_text


def main() -> int:
    args = parse_args()
    import cv2

    dataset = args.dataset.resolve()
    output = args.output.resolve()
    data_stamp = dataset / "data_stamp.csv"
    image_dir = dataset / "imagesave"
    manifest_path = output / "frame_manifest.csv"
    metadata_path = output / "metadata.yaml"
    input_dir = output / "v1mt_input"

    if not data_stamp.is_file() or not image_dir.is_dir():
        print(f"[错误] CQU 目录不完整: {dataset}", file=sys.stderr)
        return 2
    ensure_output_files_available([manifest_path, metadata_path], args.overwrite)
    input_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    image_events = 0
    missing_images = 0
    first_geometry = None

    for ts_ns, ts_text in iter_cqu_image_timestamps(data_stamp):
        image_events += 1
        source_path = image_dir / f"{ts_text}.jpg"
        if not source_path.is_file():
            missing_images += 1
            continue
        gray = cv2.imread(str(source_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            missing_images += 1
            continue
        h, w = gray.shape[:2]
        boxed, scale, x0, y0, vw, vh = letterbox_square(gray, args.size, cv2)
        if first_geometry is None:
            first_geometry = (w, h, x0, y0, vw, vh)
        frame_index = len(rows)
        rel_in = f"v1mt_input/in{frame_index + 1:05d}.jpg"
        if not cv2.imwrite(
            str(output / rel_in), boxed, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality]
        ):
            raise OSError(f"Failed to write {output / rel_in}")
        rows.append(
            {
                "frame_index": frame_index,
                "v1mt_file_index": frame_index + 1,
                "camera_timestamp_ns": ts_ns,
                "camera_timestamp_s": f"{ts_ns * 1e-9:.9f}",
                "source_image": f"imagesave/{ts_text}.jpg",
                "input_file": rel_in,
                "source_width": w,
                "source_height": h,
                "scale": f"{scale:.12g}",
                "valid_x0": x0,
                "valid_y0": y0,
                "valid_width": vw,
                "valid_height": vh,
            }
        )
        if len(rows) % 500 == 0:
            print(f"[进度] 已准备 {len(rows)} 帧", flush=True)
        if args.max_frames is not None and len(rows) >= args.max_frames:
            break

    if not rows:
        print("[错误] 未生成任何有效 CQU 图像帧", file=sys.stderr)
        return 2

    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    meta = {
        "schema": "m0_cqu_v1mt_input_v1",
        "dataset": str(dataset),
        "image_events": image_events,
        "generated_frames": len(rows),
        "missing_images": missing_images,
        "target_size": args.size,
        "first_geometry": first_geometry,
    }
    metadata_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[完成] CQU图像事件={image_events} 生成={len(rows)} 缺失={missing_images}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

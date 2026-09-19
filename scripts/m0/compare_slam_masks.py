#!/usr/bin/env python3
"""Compare two timestamped SLAM mask exports frame by frame."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two mask manifests and PNG sets.")
    parser.add_argument("reference_manifest", type=Path)
    parser.add_argument("candidate_manifest", type=Path)
    parser.add_argument("--max-different-pixels", type=int, default=0)
    return parser.parse_args()


def load_manifest(path: Path) -> dict[int, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Mask manifest为空: {path}")
    required = {"frame_index", "camera_timestamp_ns", "mask_file", "valid"}
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"Mask manifest缺少字段{sorted(missing)}: {path}")
    result: dict[int, dict[str, str]] = {}
    for row in rows:
        frame = int(row["frame_index"])
        if frame in result:
            raise ValueError(f"重复frame_index={frame}: {path}")
        result[frame] = row
    return result


def main() -> int:
    args = parse_args()
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        print(f"[错误] 缺少NumPy或OpenCV: {error}", file=sys.stderr)
        return 2
    if args.max_different_pixels < 0:
        print("[错误] max-different-pixels不能为负数", file=sys.stderr)
        return 2
    try:
        reference_path = args.reference_manifest.resolve()
        candidate_path = args.candidate_manifest.resolve()
        reference = load_manifest(reference_path)
        candidate = load_manifest(candidate_path)
    except (OSError, ValueError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2
    if set(reference) != set(candidate):
        only_reference = sorted(set(reference).difference(candidate))
        only_candidate = sorted(set(candidate).difference(reference))
        print(
            f"[失败] 帧集合不一致 reference_only={only_reference[:10]} "
            f"candidate_only={only_candidate[:10]}", file=sys.stderr
        )
        return 2

    different_frames = 0
    different_pixels = 0
    maximum_frame_difference = 0
    for frame in sorted(reference):
        first = reference[frame]
        second = candidate[frame]
        if int(first["camera_timestamp_ns"]) != int(second["camera_timestamp_ns"]):
            print(f"[失败] frame={frame}时间戳不一致", file=sys.stderr)
            return 2
        first_image = cv2.imread(str(reference_path.parent / first["mask_file"]), cv2.IMREAD_GRAYSCALE)
        second_image = cv2.imread(str(candidate_path.parent / second["mask_file"]), cv2.IMREAD_GRAYSCALE)
        if first_image is None or second_image is None:
            print(f"[失败] frame={frame}无法读取Mask", file=sys.stderr)
            return 2
        if first_image.shape != second_image.shape:
            print(f"[失败] frame={frame}尺寸不一致: {first_image.shape} vs {second_image.shape}", file=sys.stderr)
            return 2
        count = int(np.count_nonzero(first_image != second_image))
        if count:
            different_frames += 1
            different_pixels += count
            maximum_frame_difference = max(maximum_frame_difference, count)

    print(
        f"[完成] 帧={len(reference)} 差异帧={different_frames} "
        f"差异像素={different_pixels} 单帧最大差异={maximum_frame_difference}"
    )
    return 0 if different_pixels <= args.max_different_pixels else 1


if __name__ == "__main__":
    raise SystemExit(main())

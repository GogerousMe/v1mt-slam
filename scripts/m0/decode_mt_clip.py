#!/usr/bin/env python3
"""Random-access and visualize a short V1-MT response clip."""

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
DIRECTION_ANGLES_IMAGE_DEG = [0, -45, -90, -135, 180, 135, 90, 45]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decode selected indexed V1-MT rows to response arrays and diagnostic images."
    )
    parser.add_argument("spike_txt", type=Path)
    parser.add_argument("index_csv", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--end-frame", type=int, required=True, help="Inclusive")
    parser.add_argument("--render-step", type=int, default=1)
    parser.add_argument("--max-clip-frames", type=int, default=500)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_index(path: Path) -> dict[int, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return {int(row["frame_index"]): row for row in csv.DictReader(stream)}


def normalize_map(values, valid_mask, np):
    active = values[valid_mask]
    if active.size == 0:
        return np.zeros(values.shape, dtype=np.uint8)
    upper = float(np.percentile(active, 99.0))
    if upper <= 0:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.clip(values / upper * 255.0, 0, 255).astype(np.uint8)


def main() -> int:
    args = parse_args()
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        print(f"[错误] 缺少NumPy或OpenCV：{error}", file=sys.stderr)
        return 2
    if args.start_frame < 0 or args.end_frame < args.start_frame:
        print("[错误] 帧范围无效", file=sys.stderr)
        return 2
    frame_count = args.end_frame - args.start_frame + 1
    if frame_count > args.max_clip_frames:
        print(
            f"[错误] 片段包含{frame_count}帧，超过限制{args.max_clip_frames}",
            file=sys.stderr,
        )
        return 2

    spike_path = args.spike_txt.resolve()
    index_path = args.index_csv.resolve()
    manifest_path = args.manifest.resolve()
    output_dir = args.output_dir.resolve()
    archive_path = output_dir / "mt_decoded.npz"
    metadata_path = output_dir / "metadata.json"
    frames_csv_path = output_dir / "frames.csv"
    try:
        ensure_output_files_available(
            [archive_path, metadata_path, frames_csv_path], args.overwrite
        )
        manifest_rows = read_manifest(manifest_path)
        manifest = {int(row["frame_index"]): row for row in manifest_rows}
        index = read_index(index_path)
    except (OSError, ValueError, FileExistsError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    requested = list(range(args.start_frame, args.end_frame + 1))
    missing = [frame for frame in requested if frame not in manifest or frame not in index]
    if missing:
        print(f"[错误] manifest或索引缺少帧：{missing[:10]}", file=sys.stderr)
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    direction_dir = output_dir / "direction"
    strength_dir = output_dir / "strength"
    confidence_dir = output_dir / "confidence"
    overlay_dir = output_dir / "overlay"
    for directory in [direction_dir, strength_dir, confidence_dir, overlay_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    angles = np.radians(np.asarray(DIRECTION_ANGLES_IMAGE_DEG, dtype=np.float32))
    cosines = np.cos(angles)[:, None, None]
    sines = np.sin(angles)[:, None, None]
    responses = []
    strengths = []
    confidences = []
    angle_maps = []
    argmax_maps = []
    timestamps = []
    frame_records = []
    clip_total_spikes = []
    clip_active_ratios = []
    clip_mean_confidences = []

    with spike_path.open("rb") as spike_stream:
        for local_index, frame_index in enumerate(requested):
            index_row = index[frame_index]
            if index_row.get("valid", "0") != "1":
                print(f"[错误] MT索引中的帧{frame_index}无效", file=sys.stderr)
                return 2
            spike_stream.seek(int(index_row["byte_offset"]))
            raw_line = spike_stream.read(int(index_row["byte_length"]))
            values = np.fromstring(
                raw_line.decode("ascii").strip().replace(",", " "),
                dtype=np.float32,
                sep=" ",
            )
            if values.size != 80 * 80 * 8:
                print(f"[错误] 帧{frame_index}响应数量={values.size}", file=sys.stderr)
                return 2
            response = values.reshape(8, 80, 80)
            strength = response.sum(axis=0)
            vx = (response * cosines).sum(axis=0)
            vy = (response * sines).sum(axis=0)
            confidence = np.zeros((80, 80), dtype=np.float32)
            active = strength > 0
            confidence[active] = np.hypot(vx[active], vy[active]) / strength[active]
            angle_map = np.arctan2(vy, vx).astype(np.float32)
            argmax_map = response.argmax(axis=0).astype(np.uint8)

            manifest_row = manifest[frame_index]
            valid_mask = np.zeros((80, 80), dtype=bool)
            x0 = int(manifest_row.get("valid_x0", 0))
            y0 = int(manifest_row.get("valid_y0", 0))
            width = int(manifest_row.get("valid_width", 80))
            height = int(manifest_row.get("valid_height", 80))
            valid_mask[y0 : y0 + height, x0 : x0 + width] = True
            timestamp_ns = int(manifest_row["camera_timestamp_ns"])
            active_valid = active & valid_mask
            active_valid_count = int(active_valid.sum())
            valid_pixel_count = int(valid_mask.sum())
            direction_totals = response[:, valid_mask].sum(axis=1, dtype=np.float64)
            dominant_direction = int(direction_totals.argmax())
            total_spikes = float(direction_totals.sum())
            mean_strength_active = (
                float(strength[active_valid].mean()) if active_valid_count else 0.0
            )
            mean_confidence_active = (
                float(confidence[active_valid].mean()) if active_valid_count else 0.0
            )
            active_ratio = active_valid_count / valid_pixel_count if valid_pixel_count else 0.0

            responses.append(response)
            strengths.append(strength.astype(np.float32))
            confidences.append(confidence)
            angle_maps.append(angle_map)
            argmax_maps.append(argmax_map)
            timestamps.append(timestamp_ns)
            frame_records.append(
                {
                    "local_index": local_index,
                    "frame_index": frame_index,
                    "camera_timestamp_ns": timestamp_ns,
                    "input_file": manifest_row["input_file"],
                    "total_spikes_valid_roi": f"{total_spikes:.12g}",
                    "active_pixel_ratio_valid_roi": f"{active_ratio:.12g}",
                    "mean_strength_active_valid_roi": f"{mean_strength_active:.12g}",
                    "mean_direction_confidence_active_valid_roi": f"{mean_confidence_active:.12g}",
                    "dominant_direction": dominant_direction,
                    "dominant_direction_name": DIRECTION_NAMES[dominant_direction],
                }
            )
            clip_total_spikes.append(total_spikes)
            clip_active_ratios.append(active_ratio)
            clip_mean_confidences.append(mean_confidence_active)

            if args.render_step > 0 and local_index % args.render_step == 0:
                strength_u8 = normalize_map(strength, valid_mask, np)
                confidence_u8 = np.clip(confidence * 255.0, 0, 255).astype(np.uint8)
                hue = np.mod((angle_map + np.pi) / (2.0 * np.pi) * 179.0, 180).astype(
                    np.uint8
                )
                hsv = np.zeros((80, 80, 3), dtype=np.uint8)
                hsv[..., 0] = hue
                hsv[..., 1] = confidence_u8
                hsv[..., 2] = strength_u8
                direction_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                direction_bgr[~valid_mask] = 0
                strength_color = cv2.applyColorMap(strength_u8, cv2.COLORMAP_TURBO)
                confidence_color = cv2.applyColorMap(confidence_u8, cv2.COLORMAP_VIRIDIS)
                strength_color[~valid_mask] = 0
                confidence_color[~valid_mask] = 0

                image_path = manifest_path.parent / manifest_row["input_file"]
                source = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
                if source is None:
                    source = np.zeros((80, 80), dtype=np.uint8)
                source_bgr = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
                overlay = cv2.addWeighted(source_bgr, 0.55, direction_bgr, 0.45, 0)
                label = f"frame={frame_index} t={timestamp_ns}"
                rendered = []
                for image in [direction_bgr, strength_color, confidence_color, overlay]:
                    enlarged = cv2.resize(image, (640, 640), interpolation=cv2.INTER_NEAREST)
                    cv2.putText(
                        enlarged,
                        label,
                        (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    rendered.append(enlarged)
                name = f"frame_{frame_index:05d}.png"
                cv2.imwrite(str(direction_dir / name), rendered[0])
                cv2.imwrite(str(strength_dir / name), rendered[1])
                cv2.imwrite(str(confidence_dir / name), rendered[2])
                cv2.imwrite(str(overlay_dir / name), rendered[3])

    np.savez_compressed(
        archive_path,
        frame_index=np.asarray(requested, dtype=np.int32),
        camera_timestamp_ns=np.asarray(timestamps, dtype=np.int64),
        response=np.stack(responses),
        strength=np.stack(strengths),
        confidence=np.stack(confidences),
        angle_image_rad=np.stack(angle_maps),
        argmax_direction=np.stack(argmax_maps),
    )
    with frames_csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(frame_records[0].keys()))
        writer.writeheader()
        writer.writerows(frame_records)
    metadata = {
        "schema": "m0_mt_decoded_clip_v1",
        "start_frame": args.start_frame,
        "end_frame_inclusive": args.end_frame,
        "frame_count": frame_count,
        "response_shape": [frame_count, 8, 80, 80],
        "direction_names": DIRECTION_NAMES,
        "direction_angles_image_deg": DIRECTION_ANGLES_IMAGE_DEG,
        "valid_roi_source": "frame_manifest.csv",
        "render_step": args.render_step,
        "statistics": {
            "mean_total_spikes_valid_roi": float(np.mean(clip_total_spikes)),
            "min_total_spikes_valid_roi": float(np.min(clip_total_spikes)),
            "max_total_spikes_valid_roi": float(np.max(clip_total_spikes)),
            "mean_active_pixel_ratio_valid_roi": float(np.mean(clip_active_ratios)),
            "mean_direction_confidence_active_valid_roi": float(
                np.mean(clip_mean_confidences)
            ),
        },
    }
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(
        f"[完成] 解码帧={frame_count} 范围={args.start_frame}..{args.end_frame} 输出={output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

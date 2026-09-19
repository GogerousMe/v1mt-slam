#!/usr/bin/env python3
"""Compare decoded V1-MT motion with the predicted static-background direction."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from m0_common import ensure_output_files_available, read_manifest


DIRECTION_ANGLES_IMAGE_DEG = [0, -45, -90, -135, 180, 135, 90, 45]
CLASS_UNKNOWN = 0
CLASS_STATIC = 1
CLASS_DYNAMIC = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create direction/distribution residuals and an initial three-state mask."
    )
    parser.add_argument("mt_decoded", type=Path)
    parser.add_argument("background_motion", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--min-strength", type=float, default=1.0)
    parser.add_argument("--min-confidence", type=float, default=0.60)
    parser.add_argument("--max-abs-yaw-rad", type=float, default=0.005)
    parser.add_argument("--dynamic-threshold", type=float, default=0.50)
    parser.add_argument(
        "--mask-residual",
        choices=["direction", "distribution", "mean", "max"],
        default="direction",
    )
    parser.add_argument("--distribution-kappa", type=float, default=4.0)
    parser.add_argument(
        "--motion-frame-offset",
        type=int,
        default=0,
        help="Use background frame = MT frame + offset; default assumes response k is interval k-1->k.",
    )
    parser.add_argument("--render-step", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def scalar_direction_residual(observed: float, expected: float) -> float:
    """Circular direction residual in [0, 2]."""
    return 1.0 - math.cos(observed - expected)


def index_array(frame_indices, name: str) -> dict[int, int]:
    result: dict[int, int] = {}
    for local_index, value in enumerate(frame_indices.tolist()):
        frame_index = int(value)
        if frame_index in result:
            raise ValueError(f"{name} contains duplicate frame_index={frame_index}")
        result[frame_index] = local_index
    return result


def main() -> int:
    args = parse_args()
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        print(f"[错误] 缺少NumPy或OpenCV: {error}", file=sys.stderr)
        return 2
    if args.warmup_frames < 0 or args.min_strength < 0:
        print("[错误] warmup和强度阈值不能为负数", file=sys.stderr)
        return 2
    if not 0 <= args.min_confidence <= 1:
        print("[错误] min-confidence必须位于[0,1]", file=sys.stderr)
        return 2
    if not 0 <= args.dynamic_threshold <= 2:
        print("[错误] dynamic-threshold必须位于[0,2]", file=sys.stderr)
        return 2
    if args.max_abs_yaw_rad < 0 or args.distribution_kappa <= 0:
        print("[错误] yaw阈值必须非负且kappa必须为正", file=sys.stderr)
        return 2

    mt_path = args.mt_decoded.resolve()
    background_path = args.background_motion.resolve()
    manifest_path = args.manifest.resolve()
    output_dir = args.output_dir.resolve()
    archive_path = output_dir / "motion_residual.npz"
    frames_path = output_dir / "frames.csv"
    metadata_path = output_dir / "metadata.json"
    try:
        ensure_output_files_available(
            [archive_path, frames_path, metadata_path], args.overwrite
        )
        with np.load(mt_path) as mt:
            mt_frame_array = mt["frame_index"]
            mt_timestamp_array = mt["camera_timestamp_ns"]
            mt_response_array = mt["response"]
            mt_strength_array = mt["strength"]
            mt_confidence_array = mt["confidence"]
            mt_angle_array = mt["angle_image_rad"]
        with np.load(background_path) as background:
            background_frame_array = background["frame_index"]
            background_angle_array = background["expected_direction_rad"]
            background_geometric_array = background["geometric_valid"]
            background_roi_array = background["valid_roi"]
            background_yaw_array = background["delta_yaw_rad"]
        manifest = {
            int(row["frame_index"]): row for row in read_manifest(manifest_path)
        }
        mt_lookup = index_array(mt_frame_array, "MT archive")
        background_lookup = index_array(
            background_frame_array, "background archive"
        )
    except (OSError, ValueError, FileExistsError, KeyError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    mt_frames = [int(value) for value in mt_frame_array.tolist()]
    if not mt_frames:
        print("[错误] MT归档为空", file=sys.stderr)
        return 2
    height, width = mt_strength_array.shape[1:]
    output_dir.mkdir(parents=True, exist_ok=True)
    residual_dir = output_dir / "direction_residual"
    distribution_dir = output_dir / "distribution_residual"
    mask_dir = output_dir / "mask"
    overlay_dir = output_dir / "overlay"
    for directory in (residual_dir, distribution_dir, mask_dir, overlay_dir):
        directory.mkdir(parents=True, exist_ok=True)

    direction_angles = np.radians(
        np.asarray(DIRECTION_ANGLES_IMAGE_DEG, dtype=np.float32)
    )
    direction_residuals = []
    distribution_residuals = []
    selected_residuals = []
    analysis_masks = []
    class_masks = []
    output_frames = []
    output_timestamps = []
    frame_records = []
    first_frame = min(mt_frames)

    for output_local_index, mt_frame_index in enumerate(mt_frames):
        mt_local_index = mt_lookup[mt_frame_index]
        motion_frame_index = mt_frame_index + args.motion_frame_offset
        background_local_index = background_lookup.get(motion_frame_index)
        observed_angle = mt_angle_array[mt_local_index].astype(np.float32)
        strength = mt_strength_array[mt_local_index].astype(np.float32)
        confidence = mt_confidence_array[mt_local_index].astype(np.float32)
        response = mt_response_array[mt_local_index].astype(np.float32)
        direction_residual = np.full((height, width), np.nan, dtype=np.float32)
        distribution_residual = np.full((height, width), np.nan, dtype=np.float32)
        selected_residual = np.full((height, width), np.nan, dtype=np.float32)
        analysis_valid = np.zeros((height, width), dtype=bool)
        class_mask = np.full((height, width), CLASS_UNKNOWN, dtype=np.uint8)
        yaw = math.nan
        frame_status = "ok"

        if background_local_index is None:
            frame_status = "missing_background_frame"
            roi = np.zeros((height, width), dtype=bool)
        else:
            expected_angle = background_angle_array[background_local_index]
            geometric_valid = background_geometric_array[background_local_index].astype(bool)
            roi = background_roi_array[background_local_index].astype(bool)
            yaw = float(background_yaw_array[background_local_index])
            if expected_angle.shape != (height, width):
                print(
                    f"[错误] MT与背景图尺寸不一致: {(height, width)} vs {expected_angle.shape}",
                    file=sys.stderr,
                )
                return 2
            warmed_up = mt_frame_index >= first_frame + args.warmup_frames
            small_rotation = math.isfinite(yaw) and abs(yaw) <= args.max_abs_yaw_rad
            reliable_mt = (strength >= args.min_strength) & (
                confidence >= args.min_confidence
            )
            analysis_valid = geometric_valid & reliable_mt & warmed_up & small_rotation
            if not warmed_up:
                frame_status = "warmup"
            elif not math.isfinite(yaw):
                frame_status = "invalid_motion"
            elif not small_rotation:
                frame_status = "rotation_gate"
            elif not geometric_valid.any():
                frame_status = "invalid_geometry"

            direction_residual[analysis_valid] = 1.0 - np.cos(
                observed_angle[analysis_valid] - expected_angle[analysis_valid]
            )

            expected_template = np.exp(
                args.distribution_kappa
                * np.cos(direction_angles[:, None, None] - expected_angle[None, :, :])
            ).astype(np.float32)
            expected_norm = np.linalg.norm(expected_template, axis=0)
            observed_norm = np.linalg.norm(response, axis=0)
            distribution_valid = analysis_valid & (observed_norm > 0) & (expected_norm > 0)
            cosine_similarity = np.zeros((height, width), dtype=np.float32)
            numerator = (response * expected_template).sum(axis=0)
            cosine_similarity[distribution_valid] = numerator[distribution_valid] / (
                observed_norm[distribution_valid] * expected_norm[distribution_valid]
            )
            distribution_residual[distribution_valid] = 1.0 - np.clip(
                cosine_similarity[distribution_valid], 0.0, 1.0
            )

            if args.mask_residual == "direction":
                selected_residual = direction_residual.copy()
            elif args.mask_residual == "distribution":
                selected_residual = distribution_residual.copy()
            elif args.mask_residual == "mean":
                selected_residual = 0.5 * (
                    direction_residual + distribution_residual
                )
            else:
                selected_residual = np.maximum(
                    direction_residual, distribution_residual
                )
            final_valid = analysis_valid & np.isfinite(selected_residual)
            class_mask[final_valid & (selected_residual < args.dynamic_threshold)] = (
                CLASS_STATIC
            )
            class_mask[final_valid & (selected_residual >= args.dynamic_threshold)] = (
                CLASS_DYNAMIC
            )
            analysis_valid = final_valid

        valid_count = int(analysis_valid.sum())
        static_count = int((class_mask == CLASS_STATIC).sum())
        dynamic_count = int((class_mask == CLASS_DYNAMIC).sum())
        roi_count = int(roi.sum())
        unknown_count_roi = roi_count - static_count - dynamic_count
        finite_direction = direction_residual[analysis_valid]
        finite_distribution = distribution_residual[analysis_valid]
        finite_selected = selected_residual[analysis_valid]
        timestamp_ns = int(mt_timestamp_array[mt_local_index])
        output_frames.append(mt_frame_index)
        output_timestamps.append(timestamp_ns)
        direction_residuals.append(direction_residual)
        distribution_residuals.append(distribution_residual)
        selected_residuals.append(selected_residual)
        analysis_masks.append(analysis_valid)
        class_masks.append(class_mask)
        frame_records.append(
            {
                "local_index": output_local_index,
                "mt_frame_index": mt_frame_index,
                "motion_frame_index": motion_frame_index,
                "camera_timestamp_ns": timestamp_ns,
                "status": frame_status,
                "delta_yaw_rad": f"{yaw:.12g}",
                "roi_pixels": roi_count,
                "analysis_valid_pixels": valid_count,
                "analysis_valid_ratio_roi": f"{valid_count / max(roi_count, 1):.12g}",
                "static_pixels": static_count,
                "dynamic_pixels": dynamic_count,
                "unknown_pixels_roi": unknown_count_roi,
                "dynamic_ratio_classified": f"{dynamic_count / max(valid_count, 1):.12g}",
                "mean_direction_residual": f"{float(np.mean(finite_direction)) if valid_count else math.nan:.12g}",
                "median_direction_residual": f"{float(np.median(finite_direction)) if valid_count else math.nan:.12g}",
                "mean_distribution_residual": f"{float(np.mean(finite_distribution)) if valid_count else math.nan:.12g}",
                "median_distribution_residual": f"{float(np.median(finite_distribution)) if valid_count else math.nan:.12g}",
                "mean_selected_residual": f"{float(np.mean(finite_selected)) if valid_count else math.nan:.12g}",
            }
        )

        if args.render_step > 0 and output_local_index % args.render_step == 0:
            def residual_color(values):
                normalized = np.nan_to_num(values, nan=0.0)
                image = np.clip(normalized / 2.0 * 255.0, 0, 255).astype(np.uint8)
                colored = cv2.applyColorMap(image, cv2.COLORMAP_TURBO)
                colored[~analysis_valid] = 0
                return colored

            direction_bgr = residual_color(direction_residual)
            distribution_bgr = residual_color(distribution_residual)
            mask_bgr = np.zeros((height, width, 3), dtype=np.uint8)
            mask_bgr[class_mask == CLASS_STATIC] = (0, 180, 0)
            mask_bgr[class_mask == CLASS_DYNAMIC] = (0, 0, 255)
            mask_bgr[(class_mask == CLASS_UNKNOWN) & roi] = (90, 90, 90)
            manifest_row = manifest.get(mt_frame_index)
            image_path = (
                manifest_path.parent / manifest_row["input_file"]
                if manifest_row is not None
                else Path("__missing_m0_input__")
            )
            source = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if source is None:
                source = np.zeros((height, width), dtype=np.uint8)
            source_bgr = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
            overlay = cv2.addWeighted(source_bgr, 0.60, mask_bgr, 0.40, 0)
            label = f"frame={mt_frame_index} status={frame_status}"
            rendered = []
            for image in (direction_bgr, distribution_bgr, mask_bgr, overlay):
                enlarged = cv2.resize(image, (640, 640), interpolation=cv2.INTER_NEAREST)
                cv2.putText(
                    enlarged,
                    label,
                    (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                rendered.append(enlarged)
            name = f"frame_{mt_frame_index:05d}.png"
            cv2.imwrite(str(residual_dir / name), rendered[0])
            cv2.imwrite(str(distribution_dir / name), rendered[1])
            cv2.imwrite(str(mask_dir / name), rendered[2])
            cv2.imwrite(str(overlay_dir / name), rendered[3])

    np.savez_compressed(
        archive_path,
        frame_index=np.asarray(output_frames, dtype=np.int32),
        camera_timestamp_ns=np.asarray(output_timestamps, dtype=np.int64),
        direction_residual=np.stack(direction_residuals),
        distribution_residual=np.stack(distribution_residuals),
        selected_residual=np.stack(selected_residuals),
        analysis_valid=np.stack(analysis_masks),
        class_mask=np.stack(class_masks),
    )
    with frames_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(frame_records[0].keys()))
        writer.writeheader()
        writer.writerows(frame_records)

    valid_pixels = sum(int(row["analysis_valid_pixels"]) for row in frame_records)
    static_pixels = sum(int(row["static_pixels"]) for row in frame_records)
    dynamic_pixels = sum(int(row["dynamic_pixels"]) for row in frame_records)
    unknown_pixels = sum(int(row["unknown_pixels_roi"]) for row in frame_records)
    status_counts: dict[str, int] = {}
    for row in frame_records:
        status = str(row["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
    metadata = {
        "schema": "m0_motion_residual_v1",
        "frame_count": len(frame_records),
        "frame_range": [min(mt_frames), max(mt_frames)],
        "motion_frame_offset": args.motion_frame_offset,
        "warmup_frames": args.warmup_frames,
        "min_strength": args.min_strength,
        "min_confidence": args.min_confidence,
        "max_abs_yaw_rad": args.max_abs_yaw_rad,
        "dynamic_threshold": args.dynamic_threshold,
        "mask_residual": args.mask_residual,
        "distribution_kappa": args.distribution_kappa,
        "class_encoding": {"UNKNOWN": 0, "STATIC": 1, "DYNAMIC": 2},
        "rotation_compensation": "none_small_rotation_frames_only",
        "limitations": [
            "MT spike magnitude is not calibrated to pixel displacement.",
            "Rotation flow is therefore not subtracted from the MT vector.",
            "No ground-truth mask is used; this output is not an M0 pass/fail result.",
        ],
        "statistics": {
            "analysis_valid_pixels": valid_pixels,
            "static_pixels": static_pixels,
            "dynamic_pixels": dynamic_pixels,
            "unknown_pixels_roi": unknown_pixels,
            "dynamic_ratio_classified": dynamic_pixels / max(valid_pixels, 1),
            "status_counts": status_counts,
        },
    }
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(
        f"[完成] 残差帧={len(frame_records)} 有效像素={valid_pixels} "
        f"动态候选={dynamic_pixels} 输出={output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Predict the depth-independent static-background direction for an M0 clip.

The output contains two separate geometric products:

* translation direction (FOE/epipolar direction), which is depth independent;
* rotation-only pixel flow, which is expressed in pixels and is diagnostic only.

The rotation flow is deliberately not subtracted from the V1-MT population vector:
spike counts and pixels are different units.  The first M0 residual implementation
therefore uses only frames passing a configurable small-rotation gate.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from m0_common import ensure_output_files_available, read_manifest, read_opencv_scalar


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict 80x80 FOE translation directions and rotation flow."
    )
    parser.add_argument("camera_motion", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/KAIST.yaml"))
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--end-frame", type=int, required=True, help="Inclusive")
    parser.add_argument("--render-step", type=int, default=5)
    parser.add_argument("--max-clip-frames", type=int, default=2000)
    parser.add_argument(
        "--min-translation-m",
        type=float,
        default=0.01,
        help="Intervals below this translation are geometrically UNKNOWN.",
    )
    parser.add_argument(
        "--foe-radius-px",
        type=float,
        default=1.5,
        help="Pixels this close to the finite FOE are geometrically UNKNOWN.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def scaled_intrinsics(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    source_width: int,
    source_height: int,
    valid_x0: int,
    valid_y0: int,
    valid_width: int,
    valid_height: int,
) -> tuple[float, float, float, float]:
    """Transform pinhole intrinsics through proportional resize plus padding."""
    scale_x = valid_width / source_width
    scale_y = valid_height / source_height
    if not math.isclose(scale_x, scale_y, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"Manifest resize is anisotropic: scale_x={scale_x}, scale_y={scale_y}"
        )
    return (
        fx * scale_x,
        fy * scale_y,
        cx * scale_x + valid_x0,
        cy * scale_y + valid_y0,
    )


def read_camera_motion(path: Path) -> dict[int, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return {int(row["frame_index"]): row for row in csv.DictReader(stream)}


def motion_matrix(row: dict[str, str], np):
    rotation = np.asarray(
        [[float(row[f"camera_r{r}{c}"]) for c in range(3)] for r in range(3)],
        dtype=np.float64,
    )
    translation = np.asarray(
        [float(row["camera_tx_m"]), float(row["camera_ty_m"]), float(row["camera_tz_m"])],
        dtype=np.float64,
    )
    return rotation, translation


def main() -> int:
    args = parse_args()
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        print(f"[错误] 缺少NumPy或OpenCV: {error}", file=sys.stderr)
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
    if args.min_translation_m < 0 or args.foe_radius_px < 0:
        print("[错误] 距离阈值不能为负数", file=sys.stderr)
        return 2

    camera_motion_path = args.camera_motion.resolve()
    manifest_path = args.manifest.resolve()
    output_dir = args.output_dir.resolve()
    archive_path = output_dir / "background_motion.npz"
    frames_path = output_dir / "frames.csv"
    metadata_path = output_dir / "metadata.json"
    try:
        ensure_output_files_available(
            [archive_path, frames_path, metadata_path], args.overwrite
        )
        manifest_rows = read_manifest(manifest_path)
        manifest = {int(row["frame_index"]): row for row in manifest_rows}
        motions = read_camera_motion(camera_motion_path)
        fx = read_opencv_scalar(args.config, "Camera.fx")
        fy = read_opencv_scalar(args.config, "Camera.fy")
        cx = read_opencv_scalar(args.config, "Camera.cx")
        cy = read_opencv_scalar(args.config, "Camera.cy")
        source_width = int(round(read_opencv_scalar(args.config, "Camera.width")))
        source_height = int(round(read_opencv_scalar(args.config, "Camera.height")))
    except (OSError, ValueError, FileExistsError, KeyError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    requested = list(range(args.start_frame, args.end_frame + 1))
    missing_manifest = [index for index in requested if index not in manifest]
    if missing_manifest:
        print(f"[错误] manifest缺少帧: {missing_manifest[:10]}", file=sys.stderr)
        return 2

    geometry_row = manifest[requested[0]]
    x0 = int(geometry_row.get("valid_x0", 0))
    y0 = int(geometry_row.get("valid_y0", 0))
    valid_width = int(geometry_row.get("valid_width", 80))
    valid_height = int(geometry_row.get("valid_height", 80))
    target_width = max(
        int(row.get("valid_x0", 0)) + int(row.get("valid_width", 80))
        for row in manifest_rows
    )
    # Current M0 contract is an 80x80 square.  The lower padding is not encoded
    # in the manifest, so preserve the explicit target contract here.
    target_width = max(80, target_width)
    target_height = 80
    try:
        fx_s, fy_s, cx_s, cy_s = scaled_intrinsics(
            fx,
            fy,
            cx,
            cy,
            source_width,
            source_height,
            x0,
            y0,
            valid_width,
            valid_height,
        )
    except ValueError as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    direction_dir = output_dir / "expected_direction"
    rotation_dir = output_dir / "rotation_flow"
    overlay_dir = output_dir / "overlay"
    for directory in (direction_dir, rotation_dir, overlay_dir):
        directory.mkdir(parents=True, exist_ok=True)

    grid_x, grid_y = np.meshgrid(
        np.arange(target_width, dtype=np.float64),
        np.arange(target_height, dtype=np.float64),
    )
    homogeneous = np.stack(
        [grid_x.reshape(-1), grid_y.reshape(-1), np.ones(grid_x.size)], axis=0
    )
    intrinsic = np.asarray(
        [[fx_s, 0.0, cx_s], [0.0, fy_s, cy_s], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    inverse_intrinsic = np.linalg.inv(intrinsic)

    frame_indices = []
    timestamps = []
    expected_angles = []
    expected_unit_x = []
    expected_unit_y = []
    rotation_flow_x = []
    rotation_flow_y = []
    geometric_masks = []
    roi_masks = []
    translations = []
    yaws = []
    foe_points = []
    frame_records = []

    for local_index, frame_index in enumerate(requested):
        manifest_row = manifest[frame_index]
        row_x0 = int(manifest_row.get("valid_x0", x0))
        row_y0 = int(manifest_row.get("valid_y0", y0))
        row_width = int(manifest_row.get("valid_width", valid_width))
        row_height = int(manifest_row.get("valid_height", valid_height))
        if (row_x0, row_y0, row_width, row_height) != (
            x0,
            y0,
            valid_width,
            valid_height,
        ):
            print(f"[错误] 帧{frame_index}的有效ROI发生变化", file=sys.stderr)
            return 2
        roi = np.zeros((target_height, target_width), dtype=bool)
        roi[y0 : y0 + valid_height, x0 : x0 + valid_width] = True

        angle = np.full((target_height, target_width), np.nan, dtype=np.float32)
        unit_x = np.zeros((target_height, target_width), dtype=np.float32)
        unit_y = np.zeros((target_height, target_width), dtype=np.float32)
        rot_x = np.full((target_height, target_width), np.nan, dtype=np.float32)
        rot_y = np.full((target_height, target_width), np.nan, dtype=np.float32)
        geometric = np.zeros((target_height, target_width), dtype=bool)
        translation = np.full(3, np.nan, dtype=np.float64)
        yaw = math.nan
        foe_x = math.nan
        foe_y = math.nan
        status = "missing_camera_motion"
        interval_valid = False

        motion_row = motions.get(frame_index)
        if motion_row is not None:
            status = motion_row.get("status", "")
            interval_valid = motion_row.get("valid", "0") == "1"
        if interval_valid:
            try:
                rotation, translation = motion_matrix(motion_row, np)
                yaw = float(motion_row["delta_yaw_rad"])
            except (KeyError, ValueError) as error:
                print(f"[错误] 帧{frame_index}相机运动无效: {error}", file=sys.stderr)
                return 2

            # For a static point X_curr = R^T X_prev under rotation only.
            homography = intrinsic @ rotation.T @ inverse_intrinsic
            projected = homography @ homogeneous
            depth = projected[2]
            finite = np.abs(depth) > 1e-12
            projected_x = np.full(grid_x.size, np.nan, dtype=np.float64)
            projected_y = np.full(grid_y.size, np.nan, dtype=np.float64)
            projected_x[finite] = projected[0, finite] / depth[finite]
            projected_y[finite] = projected[1, finite] / depth[finite]
            rot_x = (projected_x.reshape(grid_x.shape) - grid_x).astype(np.float32)
            rot_y = (projected_y.reshape(grid_y.shape) - grid_y).astype(np.float32)

            # Translation-only optical flow is proportional to this vector.
            # The unknown positive inverse depth changes magnitude but not direction.
            tx, ty, tz = translation
            raw_x = (grid_x - cx_s) * tz - fx_s * tx
            raw_y = (grid_y - cy_s) * tz - fy_s * ty
            raw_norm = np.hypot(raw_x, raw_y)
            translation_norm = float(np.linalg.norm(translation))
            geometric = roi & (raw_norm > 1e-9) & (
                translation_norm >= args.min_translation_m
            )
            if abs(tz) > 1e-9:
                foe_x = float(cx_s + fx_s * tx / tz)
                foe_y = float(cy_s + fy_s * ty / tz)
                foe_distance = np.hypot(grid_x - foe_x, grid_y - foe_y)
                geometric &= foe_distance >= args.foe_radius_px
            unit_x[geometric] = (raw_x[geometric] / raw_norm[geometric]).astype(
                np.float32
            )
            unit_y[geometric] = (raw_y[geometric] / raw_norm[geometric]).astype(
                np.float32
            )
            angle[geometric] = np.arctan2(
                unit_y[geometric], unit_x[geometric]
            ).astype(np.float32)

        valid_rotation = roi & np.isfinite(rot_x) & np.isfinite(rot_y)
        rotation_magnitude = np.hypot(rot_x, rot_y)
        median_rotation = (
            float(np.median(rotation_magnitude[valid_rotation]))
            if valid_rotation.any()
            else math.nan
        )
        max_rotation = (
            float(np.max(rotation_magnitude[valid_rotation]))
            if valid_rotation.any()
            else math.nan
        )
        timestamp_ns = int(manifest_row["camera_timestamp_ns"])
        frame_indices.append(frame_index)
        timestamps.append(timestamp_ns)
        expected_angles.append(angle)
        expected_unit_x.append(unit_x)
        expected_unit_y.append(unit_y)
        rotation_flow_x.append(rot_x)
        rotation_flow_y.append(rot_y)
        geometric_masks.append(geometric)
        roi_masks.append(roi)
        translations.append(translation)
        yaws.append(yaw)
        foe_points.append([foe_x, foe_y])
        frame_records.append(
            {
                "local_index": local_index,
                "frame_index": frame_index,
                "camera_timestamp_ns": timestamp_ns,
                "interval_valid": int(interval_valid),
                "status": status,
                "camera_tx_m": f"{translation[0]:.12g}",
                "camera_ty_m": f"{translation[1]:.12g}",
                "camera_tz_m": f"{translation[2]:.12g}",
                "translation_norm_m": f"{float(np.linalg.norm(translation)):.12g}",
                "delta_yaw_rad": f"{yaw:.12g}",
                "foe_x": f"{foe_x:.12g}",
                "foe_y": f"{foe_y:.12g}",
                "geometric_valid_ratio_roi": f"{float(geometric.sum()) / max(int(roi.sum()), 1):.12g}",
                "median_rotation_flow_px_roi": f"{median_rotation:.12g}",
                "max_rotation_flow_px_roi": f"{max_rotation:.12g}",
            }
        )

        if args.render_step > 0 and local_index % args.render_step == 0:
            hue = np.mod((np.nan_to_num(angle) + np.pi) / (2.0 * np.pi) * 179.0, 180)
            hsv = np.zeros((target_height, target_width, 3), dtype=np.uint8)
            hsv[..., 0] = hue.astype(np.uint8)
            hsv[..., 1] = np.where(geometric, 255, 0).astype(np.uint8)
            hsv[..., 2] = np.where(geometric, 255, 0).astype(np.uint8)
            direction_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            direction_bgr[~roi] = 0
            rotation_u8 = np.zeros(grid_x.shape, dtype=np.uint8)
            if valid_rotation.any():
                upper = float(np.percentile(rotation_magnitude[valid_rotation], 99.0))
                if upper > 0:
                    rotation_u8 = np.clip(rotation_magnitude / upper * 255, 0, 255).astype(
                        np.uint8
                    )
            rotation_bgr = cv2.applyColorMap(rotation_u8, cv2.COLORMAP_TURBO)
            rotation_bgr[~roi] = 0
            image_path = manifest_path.parent / manifest_row["input_file"]
            source = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if source is None:
                source = np.zeros((target_height, target_width), dtype=np.uint8)
            source_bgr = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
            overlay = cv2.addWeighted(source_bgr, 0.55, direction_bgr, 0.45, 0)
            if math.isfinite(foe_x) and math.isfinite(foe_y):
                cv2.circle(overlay, (int(round(foe_x)), int(round(foe_y))), 2, (0, 255, 255), -1)
            label = f"frame={frame_index} yaw={yaw:.4g}"
            rendered = []
            for image in (direction_bgr, rotation_bgr, overlay):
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
            cv2.imwrite(str(rotation_dir / name), rendered[1])
            cv2.imwrite(str(overlay_dir / name), rendered[2])

    np.savez_compressed(
        archive_path,
        frame_index=np.asarray(frame_indices, dtype=np.int32),
        camera_timestamp_ns=np.asarray(timestamps, dtype=np.int64),
        expected_direction_rad=np.stack(expected_angles),
        expected_unit_x=np.stack(expected_unit_x),
        expected_unit_y=np.stack(expected_unit_y),
        rotation_flow_x_px=np.stack(rotation_flow_x),
        rotation_flow_y_px=np.stack(rotation_flow_y),
        geometric_valid=np.stack(geometric_masks),
        valid_roi=np.stack(roi_masks),
        camera_translation_m=np.asarray(translations, dtype=np.float64),
        delta_yaw_rad=np.asarray(yaws, dtype=np.float64),
        foe_xy=np.asarray(foe_points, dtype=np.float64),
    )
    with frames_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(frame_records[0].keys()))
        writer.writeheader()
        writer.writerows(frame_records)
    valid_intervals = sum(int(row["interval_valid"]) for row in frame_records)
    metadata = {
        "schema": "m0_background_motion_v1",
        "start_frame": args.start_frame,
        "end_frame_inclusive": args.end_frame,
        "frame_count": frame_count,
        "image_shape_y_x": [target_height, target_width],
        "valid_roi_xywh": [x0, y0, valid_width, valid_height],
        "scaled_intrinsics": {"fx": fx_s, "fy": fy_s, "cx": cx_s, "cy": cy_s},
        "valid_intervals": valid_intervals,
        "invalid_intervals": frame_count - valid_intervals,
        "min_translation_m": args.min_translation_m,
        "foe_radius_px": args.foe_radius_px,
        "translation_direction_model": "pinhole_depth_independent_foe",
        "rotation_flow_model": "H_rotation=K*R_transpose*K_inverse",
        "distortion_model": "ignored_in_v1",
        "rotation_flow_usage": "diagnostic_only_not_subtracted_from_spike_vectors",
    }
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(
        f"[完成] 背景预测帧={frame_count} 有效区间={valid_intervals} 输出={output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

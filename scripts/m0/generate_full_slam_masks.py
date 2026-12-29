#!/usr/bin/env python3
"""Stream indexed V1-MT responses directly into full-resolution SLAM masks."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from m0_common import read_manifest, read_opencv_scalar
from motion_cone import (
    compute_background_motion_cone,
    cone_direction_residual,
    spatial_pool_mt,
)


DIRECTION_ANGLES_IMAGE_DEG = [0, -45, -90, -135, 180, 135, 90, 45]
CLASS_UNKNOWN = 0
CLASS_STATIC = 1
CLASS_DYNAMIC = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate timestamped SLAM masks with constant memory usage."
    )
    parser.add_argument("spike_txt", type=Path)
    parser.add_argument("index_csv", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("camera_motion", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/KAIST.yaml"))
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, help="Inclusive; defaults to manifest end")
    parser.add_argument("--sequence-start-frame", type=int, default=0)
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
    parser.add_argument("--motion-frame-offset", type=int, default=0)
    parser.add_argument("--min-translation-m", type=float, default=0.01)
    parser.add_argument("--foe-radius-px", type=float, default=1.5)
    parser.add_argument("--spatial-pool", type=int, default=1)
    parser.add_argument(
        "--motion-model",
        choices=["foe_gated", "rotation_cone"],
        default="foe_gated",
    )
    parser.add_argument("--cone-min-depth-m", type=float, default=2.0)
    parser.add_argument("--cone-max-span-deg", type=float, default=120.0)
    parser.add_argument("--cone-min-rotation-rad", type=float, default=0.001)
    parser.add_argument("--cone-min-rot-flow-px", type=float, default=0.05)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def read_keyed_csv(path: Path, key: str) -> dict[int, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or key not in rows[0]:
        raise ValueError(f"{path}为空或缺少字段{key}")
    result: dict[int, dict[str, str]] = {}
    for row in rows:
        value = int(row[key])
        if value in result:
            raise ValueError(f"{path}存在重复{key}={value}")
        result[value] = row
    return result


def run_identity(args: argparse.Namespace, start: int, end: int) -> dict[str, object]:
    identity: dict[str, object] = {
        "schema": "m0_streaming_slam_mask_run_v1",
        "spike_txt": str(args.spike_txt.resolve()),
        "index_csv": str(args.index_csv.resolve()),
        "manifest": str(args.manifest.resolve()),
        "camera_motion": str(args.camera_motion.resolve()),
        "config": str(args.config.resolve()),
        "start_frame": start,
        "end_frame_inclusive": end,
        "sequence_start_frame": args.sequence_start_frame,
        "warmup_frames": args.warmup_frames,
        "min_strength": args.min_strength,
        "min_confidence": args.min_confidence,
        "max_abs_yaw_rad": args.max_abs_yaw_rad,
        "dynamic_threshold": args.dynamic_threshold,
        "mask_residual": args.mask_residual,
        "distribution_kappa": args.distribution_kappa,
        "motion_frame_offset": args.motion_frame_offset,
        "min_translation_m": args.min_translation_m,
        "foe_radius_px": args.foe_radius_px,
    }
    if args.spatial_pool != 1 or args.motion_model != "foe_gated":
        identity.update(
            {
                "spatial_pool": args.spatial_pool,
                "motion_model": args.motion_model,
                "cone_min_depth_m": args.cone_min_depth_m,
                "cone_max_span_deg": args.cone_max_span_deg,
                "cone_min_rotation_rad": args.cone_min_rotation_rad,
                "cone_min_rot_flow_px": args.cone_min_rot_flow_px,
            }
        )
    return identity


def validate_args(args: argparse.Namespace) -> None:
    if args.start_frame < 0 or args.sequence_start_frame < 0:
        raise ValueError("帧号不能为负数")
    if args.warmup_frames < 0 or args.min_strength < 0:
        raise ValueError("warmup和强度阈值不能为负数")
    if not 0 <= args.min_confidence <= 1:
        raise ValueError("min-confidence必须位于[0,1]")
    if not 0 <= args.dynamic_threshold <= 2:
        raise ValueError("dynamic-threshold必须位于[0,2]")
    if args.max_abs_yaw_rad < 0 or args.distribution_kappa <= 0:
        raise ValueError("yaw阈值必须非负且kappa必须为正")
    if args.min_translation_m < 0 or args.foe_radius_px < 0:
        raise ValueError("几何距离阈值不能为负数")
    if args.spatial_pool < 1 or args.spatial_pool % 2 == 0:
        raise ValueError("spatial-pool必须为正奇数")
    if args.cone_min_depth_m < 0 or not (0.0 <= args.cone_max_span_deg <= 180.0):
        raise ValueError("方向锥参数无效")
    if args.motion_model == "rotation_cone" and args.mask_residual != "direction":
        raise ValueError("rotation_cone模式当前仅支持direction残差")


def main() -> int:
    args = parse_args()
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        print(f"[错误] 缺少NumPy或OpenCV: {error}", file=sys.stderr)
        return 2

    try:
        validate_args(args)
        manifest_rows = read_manifest(args.manifest.resolve())
        manifest = {int(row["frame_index"]): row for row in manifest_rows}
        index = read_keyed_csv(args.index_csv.resolve(), "frame_index")
        motions = read_keyed_csv(args.camera_motion.resolve(), "frame_index")
        end_frame = (
            args.end_frame
            if args.end_frame is not None
            else max(int(row["frame_index"]) for row in manifest_rows)
        )
        if end_frame < args.start_frame:
            raise ValueError("结束帧必须不小于开始帧")
        requested = list(range(args.start_frame, end_frame + 1))
        missing = [frame for frame in requested if frame not in manifest or frame not in index]
        if missing:
            raise ValueError(f"manifest或MT索引缺少帧: {missing[:10]}")

        source_width = int(round(read_opencv_scalar(args.config, "Camera.width")))
        source_height = int(round(read_opencv_scalar(args.config, "Camera.height")))
        fx = read_opencv_scalar(args.config, "Camera.fx")
        fy = read_opencv_scalar(args.config, "Camera.fy")
        cx = read_opencv_scalar(args.config, "Camera.cx")
        cy = read_opencv_scalar(args.config, "Camera.cy")
    except (OSError, ValueError, KeyError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    geometry_row = manifest[requested[0]]
    x0 = int(geometry_row.get("valid_x0", 0))
    y0 = int(geometry_row.get("valid_y0", 0))
    valid_width = int(geometry_row.get("valid_width", 80))
    valid_height = int(geometry_row.get("valid_height", 80))
    scale_x = valid_width / source_width
    scale_y = valid_height / source_height
    if not math.isclose(scale_x, scale_y, rel_tol=0.0, abs_tol=1e-9):
        print(f"[错误] 输入缩放不是等比例: {scale_x} vs {scale_y}", file=sys.stderr)
        return 2
    fx_s = fx * scale_x
    fy_s = fy * scale_y
    cx_s = cx * scale_x + x0
    cy_s = cy * scale_y + y0

    target_height = 80
    target_width = 80
    roi = np.zeros((target_height, target_width), dtype=bool)
    roi[y0 : y0 + valid_height, x0 : x0 + valid_width] = True
    grid_x, grid_y = np.meshgrid(
        np.arange(target_width, dtype=np.float64),
        np.arange(target_height, dtype=np.float64),
    )
    direction_angles = np.radians(
        np.asarray(DIRECTION_ANGLES_IMAGE_DEG, dtype=np.float32)
    )
    cosines = np.cos(direction_angles)[:, None, None]
    sines = np.sin(direction_angles)[:, None, None]

    output_dir = args.output_dir.resolve()
    mask_dir = output_dir / "masks"
    mask_manifest_path = output_dir / "mask_manifest.csv"
    frames_path = output_dir / "frames.csv"
    run_config_path = output_dir / "run_config.json"
    metadata_path = output_dir / "metadata.json"
    identity = run_identity(args, args.start_frame, end_frame)
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    completed: dict[int, dict[str, str]] = {}
    if args.resume:
        try:
            saved_identity = json.loads(run_config_path.read_text(encoding="utf-8"))
            if saved_identity != identity:
                raise ValueError("续跑参数与已有run_config.json不一致")
            if frames_path.exists():
                completed = read_keyed_csv(frames_path, "frame_index")
            for frame, row in completed.items():
                if not (output_dir / row["mask_file"]).is_file():
                    raise ValueError(f"续跑记录存在但Mask缺失: frame={frame}")
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            print(f"[错误] 无法续跑: {error}", file=sys.stderr)
            return 2
    elif any(path.exists() for path in (mask_manifest_path, frames_path, run_config_path, metadata_path)):
        print("[错误] 输出目录已有结果；续跑请加--resume，改参数请使用新目录", file=sys.stderr)
        return 2
    else:
        run_config_path.write_text(
            json.dumps(identity, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    frame_fields = [
        "frame_index", "camera_timestamp_ns", "mask_file", "valid", "status",
        "delta_yaw_rad", "analysis_valid_pixels", "static_pixels",
        "dynamic_pixels", "unknown_pixels_roi", "dynamic_ratio_classified",
        "mean_direction_residual", "mean_distribution_residual",
        "full_unknown_pixels", "full_static_pixels", "full_dynamic_pixels",
    ]
    open_mode = "a" if completed else "w"
    write_header = not completed
    class_totals = {CLASS_UNKNOWN: 0, CLASS_STATIC: 0, CLASS_DYNAMIC: 0}
    full_class_totals = {CLASS_UNKNOWN: 0, CLASS_STATIC: 0, CLASS_DYNAMIC: 0}
    status_counts: dict[str, int] = {}
    for row in completed.values():
        class_totals[CLASS_UNKNOWN] += int(row["unknown_pixels_roi"])
        class_totals[CLASS_STATIC] += int(row["static_pixels"])
        class_totals[CLASS_DYNAMIC] += int(row["dynamic_pixels"])
        full_class_totals[CLASS_UNKNOWN] += int(row["full_unknown_pixels"])
        full_class_totals[CLASS_STATIC] += int(row["full_static_pixels"])
        full_class_totals[CLASS_DYNAMIC] += int(row["full_dynamic_pixels"])
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1

    try:
        spike_stream = args.spike_txt.resolve().open("rb")
        frames_stream = frames_path.open(open_mode, encoding="utf-8", newline="")
    except OSError as error:
        print(f"[错误] 无法打开输入或输出: {error}", file=sys.stderr)
        return 2

    writer = csv.DictWriter(frames_stream, fieldnames=frame_fields)
    if write_header:
        writer.writeheader()
    processed_now = 0
    try:
        for frame_index in requested:
            if frame_index in completed:
                continue
            manifest_row = manifest[frame_index]
            timestamp_ns = int(manifest_row["camera_timestamp_ns"])
            for name, expected in (("valid_x0", x0), ("valid_y0", y0),
                                   ("valid_width", valid_width), ("valid_height", valid_height)):
                if int(manifest_row.get(name, expected)) != expected:
                    raise ValueError(f"frame={frame_index}的{name}发生变化")

            index_row = index[frame_index]
            if index_row.get("valid", "0") != "1":
                raise ValueError(f"MT索引中的frame={frame_index}无效")
            indexed_timestamp = index_row.get("camera_timestamp_ns", "")
            if indexed_timestamp and int(indexed_timestamp) != timestamp_ns:
                raise ValueError(f"frame={frame_index}的MT索引时间戳不一致")
            spike_stream.seek(int(index_row["byte_offset"]))
            raw_line = spike_stream.read(int(index_row["byte_length"]))
            values = np.fromstring(
                raw_line.decode("ascii").strip().replace(",", " "),
                dtype=np.float32,
                sep=" ",
            )
            if values.size != 8 * 80 * 80 or not np.all(np.isfinite(values)):
                raise ValueError(f"frame={frame_index}的MT响应无效，数量={values.size}")
            response = values.reshape(8, 80, 80)
            if args.spatial_pool > 1:
                response = response.copy()
                response[:, ~roi] = 0.0
                response = spatial_pool_mt(response, args.spatial_pool)
                response[:, ~roi] = 0.0
            strength = response.sum(axis=0)
            vx = (response * cosines).sum(axis=0)
            vy = (response * sines).sum(axis=0)
            confidence = np.zeros((80, 80), dtype=np.float32)
            active = strength > 0
            confidence[active] = np.hypot(vx[active], vy[active]) / strength[active]
            observed_angle = np.arctan2(vy, vx).astype(np.float32)

            class_mask = np.full((80, 80), CLASS_UNKNOWN, dtype=np.uint8)
            analysis_valid = np.zeros((80, 80), dtype=bool)
            direction_residual = np.full((80, 80), np.nan, dtype=np.float32)
            distribution_residual = np.full((80, 80), np.nan, dtype=np.float32)
            yaw = math.nan
            status = "missing_camera_motion"
            motion_frame = frame_index + args.motion_frame_offset
            motion_row = motions.get(motion_frame)
            interval_valid = motion_row is not None and motion_row.get("valid", "0") == "1"
            warmed_up = frame_index >= args.sequence_start_frame + args.warmup_frames

            if not warmed_up:
                status = "warmup"
            elif not interval_valid:
                status = "invalid_motion"
            else:
                yaw = float(motion_row["delta_yaw_rad"])
                translation = np.asarray(
                    [float(motion_row["camera_tx_m"]), float(motion_row["camera_ty_m"]),
                     float(motion_row["camera_tz_m"])], dtype=np.float64
                )
                reliable_mt = (strength >= args.min_strength) & (
                    confidence >= args.min_confidence
                )
                if args.motion_model == "rotation_cone":
                    rotation = np.asarray(
                        [
                            [float(motion_row[f"camera_r{r}{c}"]) for c in range(3)]
                            for r in range(3)
                        ],
                        dtype=np.float64,
                    )
                    mid_x, mid_y, half_ang, geometric = compute_background_motion_cone(
                        grid_x,
                        grid_y,
                        fx_s,
                        fy_s,
                        cx_s,
                        cy_s,
                        rotation,
                        translation,
                        min_depth_m=args.cone_min_depth_m,
                        max_cone_span_deg=args.cone_max_span_deg,
                        min_translation_m=args.min_translation_m,
                        min_rotation_rad=args.cone_min_rotation_rad,
                        foe_radius_px=args.foe_radius_px,
                        min_rot_flow_px=args.cone_min_rot_flow_px,
                        roi=roi,
                    )
                    analysis_valid = geometric & reliable_mt
                    if not np.all(np.isfinite(rotation)):
                        status = "invalid_motion"
                    elif not geometric.any():
                        status = "invalid_geometry"
                    else:
                        status = "ok"
                    direction_residual = cone_direction_residual(
                        vx, vy, mid_x, mid_y, half_ang, analysis_valid
                    )
                    selected = direction_residual
                else:
                    tx, ty, tz = translation
                    raw_x = (grid_x - cx_s) * tz - fx_s * tx
                    raw_y = (grid_y - cy_s) * tz - fy_s * ty
                    raw_norm = np.hypot(raw_x, raw_y)
                    geometric = roi & (raw_norm > 1e-9) & (
                        float(np.linalg.norm(translation)) >= args.min_translation_m
                    )
                    if abs(tz) > 1e-9:
                        foe_x = cx_s + fx_s * tx / tz
                        foe_y = cy_s + fy_s * ty / tz
                        geometric &= np.hypot(grid_x - foe_x, grid_y - foe_y) >= args.foe_radius_px
                    expected_angle = np.full((80, 80), np.nan, dtype=np.float32)
                    expected_angle[geometric] = np.arctan2(
                        raw_y[geometric], raw_x[geometric]
                    ).astype(np.float32)
                    small_rotation = math.isfinite(yaw) and abs(yaw) <= args.max_abs_yaw_rad
                    analysis_valid = geometric & reliable_mt & small_rotation
                    if not math.isfinite(yaw):
                        status = "invalid_motion"
                    elif not small_rotation:
                        status = "rotation_gate"
                    elif not geometric.any():
                        status = "invalid_geometry"
                    else:
                        status = "ok"

                    direction_residual[analysis_valid] = 1.0 - np.cos(
                        observed_angle[analysis_valid] - expected_angle[analysis_valid]
                    )
                    if args.mask_residual != "direction":
                        expected_template = np.exp(
                            args.distribution_kappa * np.cos(
                                direction_angles[:, None, None] - expected_angle[None, :, :]
                            )
                        ).astype(np.float32)
                        expected_norm = np.linalg.norm(expected_template, axis=0)
                        observed_norm = np.linalg.norm(response, axis=0)
                        distribution_valid = analysis_valid & (observed_norm > 0) & (expected_norm > 0)
                        numerator = (response * expected_template).sum(axis=0)
                        distribution_residual[distribution_valid] = 1.0 - np.clip(
                            numerator[distribution_valid]
                            / (observed_norm[distribution_valid] * expected_norm[distribution_valid]),
                            0.0, 1.0,
                        )

                    if args.mask_residual == "direction":
                        selected = direction_residual
                    elif args.mask_residual == "distribution":
                        selected = distribution_residual
                    elif args.mask_residual == "mean":
                        selected = 0.5 * (direction_residual + distribution_residual)
                    else:
                        selected = np.maximum(direction_residual, distribution_residual)
                analysis_valid &= np.isfinite(selected)
                class_mask[analysis_valid & (selected < args.dynamic_threshold)] = CLASS_STATIC
                class_mask[analysis_valid & (selected >= args.dynamic_threshold)] = CLASS_DYNAMIC

            static_count = int((class_mask == CLASS_STATIC).sum())
            dynamic_count = int((class_mask == CLASS_DYNAMIC).sum())
            unknown_count = int(roi.sum()) - static_count - dynamic_count
            finite_direction = direction_residual[analysis_valid]
            finite_distribution = distribution_residual[analysis_valid]
            full_resolution = cv2.resize(
                class_mask[y0 : y0 + valid_height, x0 : x0 + valid_width],
                (source_width, source_height), interpolation=cv2.INTER_NEAREST,
            )
            file_name = f"mask_{frame_index:05d}.png"
            relative_path = f"masks/{file_name}"
            if not cv2.imwrite(str(mask_dir / file_name), full_resolution):
                raise OSError(f"无法写入Mask: {mask_dir / file_name}")
            full_counts = np.bincount(full_resolution.reshape(-1), minlength=3)

            row = {
                "frame_index": frame_index,
                "camera_timestamp_ns": timestamp_ns,
                "mask_file": relative_path,
                "valid": 1,
                "status": status,
                "delta_yaw_rad": f"{yaw:.12g}",
                "analysis_valid_pixels": int(analysis_valid.sum()),
                "static_pixels": static_count,
                "dynamic_pixels": dynamic_count,
                "unknown_pixels_roi": unknown_count,
                "dynamic_ratio_classified": f"{dynamic_count / max(int(analysis_valid.sum()), 1):.12g}",
                "mean_direction_residual": f"{float(np.mean(finite_direction)) if finite_direction.size else math.nan:.12g}",
                "mean_distribution_residual": f"{float(np.mean(finite_distribution)) if finite_distribution.size else math.nan:.12g}",
                "full_unknown_pixels": int(full_counts[CLASS_UNKNOWN]),
                "full_static_pixels": int(full_counts[CLASS_STATIC]),
                "full_dynamic_pixels": int(full_counts[CLASS_DYNAMIC]),
            }
            writer.writerow(row)
            frames_stream.flush()
            completed[frame_index] = {key: str(value) for key, value in row.items()}
            class_totals[CLASS_UNKNOWN] += unknown_count
            class_totals[CLASS_STATIC] += static_count
            class_totals[CLASS_DYNAMIC] += dynamic_count
            full_class_totals[CLASS_UNKNOWN] += int(full_counts[CLASS_UNKNOWN])
            full_class_totals[CLASS_STATIC] += int(full_counts[CLASS_STATIC])
            full_class_totals[CLASS_DYNAMIC] += int(full_counts[CLASS_DYNAMIC])
            status_counts[status] = status_counts.get(status, 0) + 1
            processed_now += 1
            if args.progress_every > 0 and processed_now % args.progress_every == 0:
                print(f"[进度] 本次={processed_now} 总完成={len(completed)}/{len(requested)} frame={frame_index}")
    except (OSError, ValueError, KeyError, UnicodeDecodeError) as error:
        print(f"[错误] frame处理失败: {error}", file=sys.stderr)
        return 2
    finally:
        frames_stream.close()
        spike_stream.close()

    ordered = [completed[frame] for frame in requested]
    manifest_fields = [
        "frame_index", "camera_timestamp_ns", "mask_file", "valid",
        "unknown_pixels", "static_pixels", "dynamic_pixels", "dynamic_ratio",
    ]
    with mask_manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=manifest_fields)
        writer.writeheader()
        for row in ordered:
            total = int(row["full_unknown_pixels"]) + int(row["full_static_pixels"]) + int(row["full_dynamic_pixels"])
            writer.writerow({
                "frame_index": row["frame_index"],
                "camera_timestamp_ns": row["camera_timestamp_ns"],
                "mask_file": row["mask_file"],
                "valid": row["valid"],
                "unknown_pixels": row["full_unknown_pixels"],
                "static_pixels": row["full_static_pixels"],
                "dynamic_pixels": row["full_dynamic_pixels"],
                "dynamic_ratio": f"{int(row['full_dynamic_pixels']) / max(total, 1):.12g}",
            })

    total_roi_pixels = sum(class_totals.values())
    total_full_pixels = sum(full_class_totals.values())
    metadata = dict(identity)
    metadata.update({
        "frame_count": len(ordered),
        "output_shape_y_x": [source_height, source_width],
        "class_encoding": {"UNKNOWN": 0, "STATIC": 1, "DYNAMIC": 2},
        "resize": "crop_valid_roi_then_nearest_neighbor",
        "statistics_low_resolution_roi": {
            "unknown_pixels": class_totals[CLASS_UNKNOWN],
            "static_pixels": class_totals[CLASS_STATIC],
            "dynamic_pixels": class_totals[CLASS_DYNAMIC],
            "dynamic_ratio_all_roi": class_totals[CLASS_DYNAMIC] / max(total_roi_pixels, 1),
            "status_counts": status_counts,
        },
        "statistics_full_resolution": {
            "unknown_pixels": full_class_totals[CLASS_UNKNOWN],
            "static_pixels": full_class_totals[CLASS_STATIC],
            "dynamic_pixels": full_class_totals[CLASS_DYNAMIC],
            "dynamic_ratio": full_class_totals[CLASS_DYNAMIC] / max(total_full_pixels, 1),
        },
    })
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[完成] Mask={len(ordered)} 范围={args.start_frame}..{end_frame} "
        f"本次新增={processed_now} 输出={output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

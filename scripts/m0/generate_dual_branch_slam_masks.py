#!/usr/bin/env python3
"""Generate C3 masks by late-fusing two indexed V1-MT response streams.

Branch A is the C0 RGB -> V1-MT response and remains the static/dynamic anchor.
Branch B is the DVS/OMS -> V1-MT response and may add dynamic evidence, but it
cannot turn an A-unknown pixel into STATIC.  This keeps the first C3 experiment
auditable and avoids using sparse OMS evidence as proof of static background.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from m0_common import read_manifest, read_opencv_scalar


DIRECTION_ANGLES_IMAGE_DEG = [0, -45, -90, -135, 180, 135, 90, 45]
CLASS_UNKNOWN = 0
CLASS_STATIC = 1
CLASS_DYNAMIC = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch_a_txt", type=Path, help="C0 dense response TXT")
    parser.add_argument("branch_a_index", type=Path, help="C0 mt_index.csv")
    parser.add_argument("branch_b_txt", type=Path, help="C1/C2 dense response TXT")
    parser.add_argument("branch_b_index", type=Path, help="C1/C2 mt_index.csv")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("camera_motion", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/KAIST.yaml"))
    parser.add_argument("--fusion", choices=["supplement", "max", "confirm"], default="supplement")
    parser.add_argument("--branch-b-weight", type=float, default=0.5)
    parser.add_argument("--branch-a-min-strength", type=float, default=1.0)
    parser.add_argument("--branch-b-min-strength", type=float, default=1.0)
    parser.add_argument("--branch-a-min-confidence", type=float, default=0.60)
    parser.add_argument("--branch-b-min-confidence", type=float, default=0.60)
    parser.add_argument(
        "--dynamic-threshold",
        type=float,
        default=0.50,
        help="Direction residual threshold in the original [0,2] scale.",
    )
    parser.add_argument("--max-abs-yaw-rad", type=float, default=0.005)
    parser.add_argument("--min-translation-m", type=float, default=0.01)
    parser.add_argument("--foe-radius-px", type=float, default=1.5)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, help="Inclusive; defaults to manifest end")
    parser.add_argument("--sequence-start-frame", type=int, default=0)
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--motion-frame-offset", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--validate-only", action="store_true")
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


def validate_args(args: argparse.Namespace) -> None:
    if args.start_frame < 0 or args.sequence_start_frame < 0 or args.warmup_frames < 0:
        raise ValueError("帧号和warmup不能为负数")
    if not 0.0 <= args.branch_b_weight <= 1.0:
        raise ValueError("branch-b-weight必须位于[0,1]")
    for name in ("branch_a_min_confidence", "branch_b_min_confidence"):
        if not 0.0 <= getattr(args, name) <= 1.0:
            raise ValueError(f"{name}必须位于[0,1]")
    if args.branch_a_min_strength < 0 or args.branch_b_min_strength < 0:
        raise ValueError("MT强度阈值不能为负数")
    if not 0.0 <= args.dynamic_threshold <= 2.0:
        raise ValueError("dynamic-threshold必须位于[0,2]")
    if args.max_abs_yaw_rad < 0 or args.min_translation_m < 0 or args.foe_radius_px < 0:
        raise ValueError("几何阈值不能为负数")


def fuse_scalar(
    score_a: float,
    valid_a: bool,
    score_b: float,
    valid_b: bool,
    mode: str,
    weight_b: float,
) -> tuple[float, bool, bool]:
    """Pure scalar definition used by tests and mirrored by the array path.

    Scores are normalized to [0,1].  The third return value indicates whether
    the fused evidence is strong enough to assert STATIC when it is below the
    dynamic threshold.  For supplement/max, only branch A can assert STATIC.
    """
    a = min(max(score_a, 0.0), 1.0) if valid_a else 0.0
    b = min(max(score_b, 0.0), 1.0) if valid_b else 0.0
    if mode == "supplement":
        score = a + weight_b * (1.0 - a) * b
        return score, valid_a or valid_b, valid_a
    if mode == "max":
        return max(a, weight_b * b), valid_a or valid_b, valid_a
    if mode == "confirm":
        return min(a, b), valid_a and valid_b, valid_a and valid_b
    raise ValueError(f"未知融合模式: {mode}")


def classify_scalar(score: float, valid: bool, static_eligible: bool, threshold: float) -> int:
    if valid and score >= threshold:
        return CLASS_DYNAMIC
    if static_eligible and score < threshold:
        return CLASS_STATIC
    return CLASS_UNKNOWN


def validate_index_contract(
    label: str,
    path: Path,
    index: dict[int, dict[str, str]],
    manifest: dict[int, dict[str, str]],
    requested: list[int],
) -> None:
    if not path.is_file():
        raise ValueError(f"{label}响应TXT不存在: {path}")
    file_size = path.stat().st_size
    missing = [frame for frame in requested if frame not in index]
    if missing:
        raise ValueError(f"{label}索引缺少帧: {missing[:10]}")
    for frame in requested:
        row = index[frame]
        if row.get("valid", "0") != "1":
            raise ValueError(f"{label}索引frame={frame}无效: {row.get('error', '')}")
        if int(row.get("value_count", "0")) != 8 * 80 * 80:
            raise ValueError(f"{label}索引frame={frame}值数量不是51200")
        timestamp = row.get("camera_timestamp_ns", "")
        expected = int(manifest[frame]["camera_timestamp_ns"])
        if timestamp and int(timestamp) != expected:
            raise ValueError(f"{label}索引frame={frame}时间戳不一致")
        offset = int(row["byte_offset"])
        length = int(row["byte_length"])
        if offset < 0 or length <= 0 or offset + length > file_size:
            raise ValueError(f"{label}索引frame={frame}字节范围越界")


def read_response(stream, row: dict[str, str], label: str, frame: int, np):
    stream.seek(int(row["byte_offset"]))
    raw = stream.read(int(row["byte_length"]))
    values = np.fromstring(raw.decode("ascii").strip().replace(",", " "), dtype=np.float32, sep=" ")
    if values.size != 8 * 80 * 80 or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(f"{label} frame={frame}响应无效，数量={values.size}")
    return values.reshape(8, 80, 80)


def decode_direction(response, cosines, sines, min_strength: float, min_confidence: float, np):
    strength = response.sum(axis=0)
    vx = (response * cosines).sum(axis=0)
    vy = (response * sines).sum(axis=0)
    confidence = np.zeros((80, 80), dtype=np.float32)
    active = strength > 0
    confidence[active] = np.hypot(vx[active], vy[active]) / strength[active]
    angle = np.arctan2(vy, vx).astype(np.float32)
    reliable = (strength >= min_strength) & (confidence >= min_confidence)
    return strength, confidence, angle, reliable


def run_identity(args: argparse.Namespace, start: int, end: int) -> dict[str, object]:
    return {
        "schema": "c3_dual_branch_slam_mask_run_v1",
        "branch_a_txt": str(args.branch_a_txt.resolve()),
        "branch_a_index": str(args.branch_a_index.resolve()),
        "branch_b_txt": str(args.branch_b_txt.resolve()),
        "branch_b_index": str(args.branch_b_index.resolve()),
        "manifest": str(args.manifest.resolve()),
        "camera_motion": str(args.camera_motion.resolve()),
        "config": str(args.config.resolve()),
        "fusion": args.fusion,
        "branch_b_weight": args.branch_b_weight,
        "branch_a_min_strength": args.branch_a_min_strength,
        "branch_b_min_strength": args.branch_b_min_strength,
        "branch_a_min_confidence": args.branch_a_min_confidence,
        "branch_b_min_confidence": args.branch_b_min_confidence,
        "dynamic_threshold_residual": args.dynamic_threshold,
        "start_frame": start,
        "end_frame_inclusive": end,
        "sequence_start_frame": args.sequence_start_frame,
        "warmup_frames": args.warmup_frames,
        "motion_frame_offset": args.motion_frame_offset,
        "max_abs_yaw_rad": args.max_abs_yaw_rad,
        "min_translation_m": args.min_translation_m,
        "foe_radius_px": args.foe_radius_px,
    }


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
        index_a = read_keyed_csv(args.branch_a_index.resolve(), "frame_index")
        index_b = read_keyed_csv(args.branch_b_index.resolve(), "frame_index")
        motions = read_keyed_csv(args.camera_motion.resolve(), "frame_index")
        end = args.end_frame if args.end_frame is not None else max(manifest)
        if end < args.start_frame:
            raise ValueError("结束帧必须不小于开始帧")
        requested = list(range(args.start_frame, end + 1))
        missing_manifest = [frame for frame in requested if frame not in manifest]
        if missing_manifest:
            raise ValueError(f"manifest缺少帧: {missing_manifest[:10]}")
        validate_index_contract("branch_a", args.branch_a_txt.resolve(), index_a, manifest, requested)
        validate_index_contract("branch_b", args.branch_b_txt.resolve(), index_b, manifest, requested)
        source_width = int(round(read_opencv_scalar(args.config, "Camera.width")))
        source_height = int(round(read_opencv_scalar(args.config, "Camera.height")))
        fx = read_opencv_scalar(args.config, "Camera.fx")
        fy = read_opencv_scalar(args.config, "Camera.fy")
        cx = read_opencv_scalar(args.config, "Camera.cx")
        cy = read_opencv_scalar(args.config, "Camera.cy")
    except (OSError, ValueError, KeyError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    print(
        f"[对齐通过] 帧={len(requested)} 范围={requested[0]}..{requested[-1]} "
        f"A={args.branch_a_txt.resolve()} B={args.branch_b_txt.resolve()}"
    )
    if args.validate_only:
        return 0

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
    fx_s, fy_s = fx * scale_x, fy * scale_y
    cx_s, cy_s = cx * scale_x + x0, cy * scale_y + y0

    roi = np.zeros((80, 80), dtype=bool)
    roi[y0 : y0 + valid_height, x0 : x0 + valid_width] = True
    grid_x, grid_y = np.meshgrid(np.arange(80, dtype=np.float64), np.arange(80, dtype=np.float64))
    angles = np.radians(np.asarray(DIRECTION_ANGLES_IMAGE_DEG, dtype=np.float32))
    cosines, sines = np.cos(angles)[:, None, None], np.sin(angles)[:, None, None]
    normalized_threshold = args.dynamic_threshold / 2.0

    output_dir = args.output_dir.resolve()
    mask_dir = output_dir / "masks"
    frames_path = output_dir / "frames.csv"
    mask_manifest_path = output_dir / "mask_manifest.csv"
    config_path = output_dir / "run_config.json"
    metadata_path = output_dir / "metadata.json"
    identity = run_identity(args, requested[0], requested[-1])
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    completed: dict[int, dict[str, str]] = {}
    if args.resume:
        try:
            if json.loads(config_path.read_text(encoding="utf-8")) != identity:
                raise ValueError("续跑参数与run_config.json不一致")
            if frames_path.exists():
                completed = read_keyed_csv(frames_path, "frame_index")
            for frame, row in completed.items():
                if not (output_dir / row["mask_file"]).is_file():
                    raise ValueError(f"续跑记录存在但Mask缺失: frame={frame}")
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            print(f"[错误] 无法续跑: {error}", file=sys.stderr)
            return 2
    elif any(path.exists() for path in (frames_path, mask_manifest_path, config_path, metadata_path)):
        print("[错误] 输出目录已有结果；续跑请加--resume，改参数请使用新目录", file=sys.stderr)
        return 2
    else:
        config_path.write_text(json.dumps(identity, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fields = [
        "frame_index", "camera_timestamp_ns", "mask_file", "valid", "status", "delta_yaw_rad",
        "a_valid_pixels", "b_valid_pixels", "a_dynamic_pixels", "b_dynamic_pixels",
        "fused_valid_pixels", "static_pixels", "dynamic_pixels", "unknown_pixels_roi",
        "added_dynamic_pixels", "preserved_a_dynamic_pixels", "suppressed_a_dynamic_pixels",
        "mean_a_residual", "mean_b_residual", "mean_fused_score",
        "full_unknown_pixels", "full_static_pixels", "full_dynamic_pixels",
    ]
    totals = {name: 0 for name in (
        "roi", "unknown", "static", "dynamic", "a_valid", "b_valid", "a_dynamic", "b_dynamic",
        "fused_valid", "added_dynamic", "preserved_a_dynamic", "suppressed_a_dynamic",
        "full_unknown", "full_static", "full_dynamic",
    )}
    status_counts: dict[str, int] = {}
    for row in completed.values():
        totals["roi"] += int(row["unknown_pixels_roi"]) + int(row["static_pixels"]) + int(row["dynamic_pixels"])
        for source, target in (
            ("unknown_pixels_roi", "unknown"), ("static_pixels", "static"), ("dynamic_pixels", "dynamic"),
            ("a_valid_pixels", "a_valid"), ("b_valid_pixels", "b_valid"),
            ("a_dynamic_pixels", "a_dynamic"), ("b_dynamic_pixels", "b_dynamic"),
            ("fused_valid_pixels", "fused_valid"), ("added_dynamic_pixels", "added_dynamic"),
            ("preserved_a_dynamic_pixels", "preserved_a_dynamic"),
            ("suppressed_a_dynamic_pixels", "suppressed_a_dynamic"),
            ("full_unknown_pixels", "full_unknown"), ("full_static_pixels", "full_static"),
            ("full_dynamic_pixels", "full_dynamic"),
        ):
            totals[target] += int(row[source])
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1

    mode = "a" if completed else "w"
    try:
        stream_a = args.branch_a_txt.resolve().open("rb")
        stream_b = args.branch_b_txt.resolve().open("rb")
        frame_stream = frames_path.open(mode, encoding="utf-8", newline="")
    except OSError as error:
        print(f"[错误] 无法打开输入或输出: {error}", file=sys.stderr)
        return 2
    writer = csv.DictWriter(frame_stream, fieldnames=fields)
    if not completed:
        writer.writeheader()

    processed_now = 0
    try:
        for frame in requested:
            if frame in completed:
                continue
            manifest_row = manifest[frame]
            timestamp = int(manifest_row["camera_timestamp_ns"])
            for name, expected in (("valid_x0", x0), ("valid_y0", y0), ("valid_width", valid_width), ("valid_height", valid_height)):
                if int(manifest_row.get(name, expected)) != expected:
                    raise ValueError(f"frame={frame}的{name}发生变化")

            response_a = read_response(stream_a, index_a[frame], "branch_a", frame, np)
            response_b = read_response(stream_b, index_b[frame], "branch_b", frame, np)
            _, _, angle_a, reliable_a = decode_direction(
                response_a, cosines, sines, args.branch_a_min_strength, args.branch_a_min_confidence, np
            )
            _, _, angle_b, reliable_b = decode_direction(
                response_b, cosines, sines, args.branch_b_min_strength, args.branch_b_min_confidence, np
            )

            class_mask = np.full((80, 80), CLASS_UNKNOWN, dtype=np.uint8)
            residual_a = np.full((80, 80), np.nan, dtype=np.float32)
            residual_b = np.full((80, 80), np.nan, dtype=np.float32)
            score_a = np.zeros((80, 80), dtype=np.float32)
            score_b = np.zeros((80, 80), dtype=np.float32)
            fused_score = np.zeros((80, 80), dtype=np.float32)
            valid_a = np.zeros((80, 80), dtype=bool)
            valid_b = np.zeros((80, 80), dtype=bool)
            fused_valid = np.zeros((80, 80), dtype=bool)
            static_eligible = np.zeros((80, 80), dtype=bool)
            status = "missing_camera_motion"
            yaw = math.nan
            motion = motions.get(frame + args.motion_frame_offset)
            warmed = frame >= args.sequence_start_frame + args.warmup_frames
            interval_valid = motion is not None and motion.get("valid", "0") == "1"

            if not warmed:
                status = "warmup"
            elif not interval_valid:
                status = "invalid_motion"
            else:
                yaw = float(motion["delta_yaw_rad"])
                translation = np.asarray(
                    [float(motion["camera_tx_m"]), float(motion["camera_ty_m"]), float(motion["camera_tz_m"])],
                    dtype=np.float64,
                )
                tx, ty, tz = translation
                raw_x = (grid_x - cx_s) * tz - fx_s * tx
                raw_y = (grid_y - cy_s) * tz - fy_s * ty
                raw_norm = np.hypot(raw_x, raw_y)
                geometric = roi & (raw_norm > 1e-9) & (float(np.linalg.norm(translation)) >= args.min_translation_m)
                if abs(tz) > 1e-9:
                    foe_x = cx_s + fx_s * tx / tz
                    foe_y = cy_s + fy_s * ty / tz
                    geometric &= np.hypot(grid_x - foe_x, grid_y - foe_y) >= args.foe_radius_px
                expected = np.full((80, 80), np.nan, dtype=np.float32)
                expected[geometric] = np.arctan2(raw_y[geometric], raw_x[geometric]).astype(np.float32)
                small_rotation = math.isfinite(yaw) and abs(yaw) <= args.max_abs_yaw_rad
                valid_a = geometric & reliable_a & small_rotation
                valid_b = geometric & reliable_b & small_rotation
                if not math.isfinite(yaw):
                    status = "invalid_motion"
                elif not small_rotation:
                    status = "rotation_gate"
                elif not geometric.any():
                    status = "invalid_geometry"
                else:
                    status = "ok"

                residual_a[valid_a] = 1.0 - np.cos(angle_a[valid_a] - expected[valid_a])
                residual_b[valid_b] = 1.0 - np.cos(angle_b[valid_b] - expected[valid_b])
                score_a[valid_a] = np.clip(residual_a[valid_a] / 2.0, 0.0, 1.0)
                score_b[valid_b] = np.clip(residual_b[valid_b] / 2.0, 0.0, 1.0)

                if args.fusion == "supplement":
                    fused_score = score_a + args.branch_b_weight * (1.0 - score_a) * score_b
                    fused_valid = valid_a | valid_b
                    static_eligible = valid_a
                elif args.fusion == "max":
                    fused_score = np.maximum(score_a, args.branch_b_weight * score_b)
                    fused_valid = valid_a | valid_b
                    static_eligible = valid_a
                else:
                    fused_score = np.minimum(score_a, score_b)
                    fused_valid = valid_a & valid_b
                    static_eligible = fused_valid

                dynamic = fused_valid & (fused_score >= normalized_threshold)
                static = static_eligible & ~dynamic & (fused_score < normalized_threshold)
                class_mask[static] = CLASS_STATIC
                class_mask[dynamic] = CLASS_DYNAMIC

            a_dynamic = valid_a & (score_a >= normalized_threshold)
            b_dynamic = valid_b & (score_b >= normalized_threshold)
            fused_dynamic = class_mask == CLASS_DYNAMIC
            added = fused_dynamic & ~a_dynamic
            preserved = fused_dynamic & a_dynamic
            suppressed = a_dynamic & ~fused_dynamic
            static_count = int((class_mask == CLASS_STATIC).sum())
            dynamic_count = int(fused_dynamic.sum())
            unknown_count = int(roi.sum()) - static_count - dynamic_count
            full = cv2.resize(
                class_mask[y0 : y0 + valid_height, x0 : x0 + valid_width],
                (source_width, source_height), interpolation=cv2.INTER_NEAREST,
            )
            file_name = f"mask_{frame:05d}.png"
            relative = f"masks/{file_name}"
            if not cv2.imwrite(str(mask_dir / file_name), full):
                raise OSError(f"无法写入Mask: {mask_dir / file_name}")
            full_counts = np.bincount(full.reshape(-1), minlength=3)
            finite_fused = fused_score[fused_valid]
            row = {
                "frame_index": frame, "camera_timestamp_ns": timestamp, "mask_file": relative,
                "valid": 1, "status": status, "delta_yaw_rad": f"{yaw:.12g}",
                "a_valid_pixels": int(valid_a.sum()), "b_valid_pixels": int(valid_b.sum()),
                "a_dynamic_pixels": int(a_dynamic.sum()), "b_dynamic_pixels": int(b_dynamic.sum()),
                "fused_valid_pixels": int(fused_valid.sum()), "static_pixels": static_count,
                "dynamic_pixels": dynamic_count, "unknown_pixels_roi": unknown_count,
                "added_dynamic_pixels": int(added.sum()), "preserved_a_dynamic_pixels": int(preserved.sum()),
                "suppressed_a_dynamic_pixels": int(suppressed.sum()),
                "mean_a_residual": f"{float(np.nanmean(residual_a)) if np.isfinite(residual_a).any() else math.nan:.12g}",
                "mean_b_residual": f"{float(np.nanmean(residual_b)) if np.isfinite(residual_b).any() else math.nan:.12g}",
                "mean_fused_score": f"{float(finite_fused.mean()) if finite_fused.size else math.nan:.12g}",
                "full_unknown_pixels": int(full_counts[CLASS_UNKNOWN]),
                "full_static_pixels": int(full_counts[CLASS_STATIC]),
                "full_dynamic_pixels": int(full_counts[CLASS_DYNAMIC]),
            }
            writer.writerow(row)
            frame_stream.flush()
            completed[frame] = {key: str(value) for key, value in row.items()}
            totals["roi"] += unknown_count + static_count + dynamic_count
            for value, target in (
                (unknown_count, "unknown"), (static_count, "static"), (dynamic_count, "dynamic"),
                (int(valid_a.sum()), "a_valid"), (int(valid_b.sum()), "b_valid"),
                (int(a_dynamic.sum()), "a_dynamic"), (int(b_dynamic.sum()), "b_dynamic"),
                (int(fused_valid.sum()), "fused_valid"), (int(added.sum()), "added_dynamic"),
                (int(preserved.sum()), "preserved_a_dynamic"), (int(suppressed.sum()), "suppressed_a_dynamic"),
                (int(full_counts[0]), "full_unknown"), (int(full_counts[1]), "full_static"),
                (int(full_counts[2]), "full_dynamic"),
            ):
                totals[target] += value
            status_counts[status] = status_counts.get(status, 0) + 1
            processed_now += 1
            if args.progress_every > 0 and processed_now % args.progress_every == 0:
                print(f"[进度] 本次={processed_now} 总完成={len(completed)}/{len(requested)} frame={frame}")
    except (OSError, ValueError, KeyError, UnicodeDecodeError) as error:
        print(f"[错误] frame处理失败: {error}", file=sys.stderr)
        return 2
    finally:
        frame_stream.close()
        stream_a.close()
        stream_b.close()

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
                "frame_index": row["frame_index"], "camera_timestamp_ns": row["camera_timestamp_ns"],
                "mask_file": row["mask_file"], "valid": row["valid"],
                "unknown_pixels": row["full_unknown_pixels"], "static_pixels": row["full_static_pixels"],
                "dynamic_pixels": row["full_dynamic_pixels"],
                "dynamic_ratio": f"{int(row['full_dynamic_pixels']) / max(total, 1):.12g}",
            })

    metadata = dict(identity)
    metadata.update({
        "frame_count": len(ordered),
        "output_shape_y_x": [source_height, source_width],
        "response_shape_direction_y_x": [8, 80, 80],
        "direction_angles_image_deg": DIRECTION_ANGLES_IMAGE_DEG,
        "score_definition": "clip(direction_residual / 2, 0, 1)",
        "fusion_definition": {
            "supplement": "a + weight_b * (1-a) * b",
            "max": "max(a, weight_b*b)",
            "confirm": "min(a,b), valid only where both branches are valid",
        }[args.fusion],
        "static_policy": "supplement/max require valid branch A; confirm requires both branches",
        "class_encoding": {"UNKNOWN": 0, "STATIC": 1, "DYNAMIC": 2},
        "statistics_low_resolution_roi": {
            key: value for key, value in totals.items() if not key.startswith("full_")
        },
        "ratios_low_resolution_roi": {
            "unknown": totals["unknown"] / max(totals["roi"], 1),
            "static": totals["static"] / max(totals["roi"], 1),
            "dynamic": totals["dynamic"] / max(totals["roi"], 1),
            "branch_a_valid": totals["a_valid"] / max(totals["roi"], 1),
            "branch_b_valid": totals["b_valid"] / max(totals["roi"], 1),
        },
        "statistics_full_resolution": {
            "unknown_pixels": totals["full_unknown"], "static_pixels": totals["full_static"],
            "dynamic_pixels": totals["full_dynamic"],
            "dynamic_ratio": totals["full_dynamic"] / max(
                totals["full_unknown"] + totals["full_static"] + totals["full_dynamic"], 1
            ),
        },
        "status_counts": status_counts,
        "limitations": [
            "This is direction-residual late fusion; response magnitudes are used only for reliability gates.",
            "No dynamic-mask ground truth is used by this generator.",
            "Branch B may add DYNAMIC evidence but cannot independently assert STATIC in supplement/max modes.",
        ],
    })
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[完成] C3 Mask={len(ordered)} 范围={requested[0]}..{requested[-1]} "
        f"fusion={args.fusion} weight_b={args.branch_b_weight} 输出={output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Filter raw C3 additions with spatial support and temporal persistence.

The input C3 mask is a monotonic supplement of C0.  This tool preserves every
C0 class unless an accepted C3 addition changes STATIC/UNKNOWN to DYNAMIC.
Two modes are provided:

* expansion: keep additions near a dilated C0 dynamic region only.
* expansion_persistent: also keep sufficiently large additions that persist
  across a short temporal window.

The source policy can additionally protect C0 STATIC pixels.  In
``unknown_only`` mode, only C0 UNKNOWN -> DYNAMIC additions are allowed.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from m0_common import read_manifest


CLASS_UNKNOWN = 0
CLASS_STATIC = 1
CLASS_DYNAMIC = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c0_mask_manifest", type=Path)
    parser.add_argument("raw_c3_mask_manifest", type=Path)
    parser.add_argument("frame_manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--mode", choices=["expansion", "expansion_persistent"], default="expansion")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, help="Inclusive; defaults to raw C3 end")
    parser.add_argument("--spatial-radius", type=int, default=2)
    parser.add_argument("--min-new-component-area", type=int, default=4)
    parser.add_argument("--temporal-window", type=int, default=3)
    parser.add_argument("--temporal-min-hits", type=int, default=2)
    parser.add_argument("--temporal-radius", type=int, default=2)
    parser.add_argument(
        "--source-policy",
        choices=["all", "unknown_only"],
        default="all",
        help="all keeps accepted STATIC/UNKNOWN additions; unknown_only protects C0 STATIC",
    )
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_keyed_csv(path: Path, key: str = "frame_index") -> dict[int, dict[str, str]]:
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


def validate_parameters(args: argparse.Namespace) -> None:
    if args.start_frame < 0:
        raise ValueError("start-frame不能为负数")
    if args.end_frame is not None and args.end_frame < args.start_frame:
        raise ValueError("end-frame不能小于start-frame")
    if args.spatial_radius < 0 or args.temporal_radius < 0:
        raise ValueError("空间半径不能为负数")
    if args.min_new_component_area <= 0:
        raise ValueError("min-new-component-area必须大于0")
    if args.temporal_window <= 0 or args.temporal_window % 2 == 0:
        raise ValueError("temporal-window必须为正奇数")
    if not 1 <= args.temporal_min_hits <= args.temporal_window:
        raise ValueError("temporal-min-hits必须位于[1, temporal-window]")


def geometry_from_manifest(row: dict[str, str]) -> tuple[int, int, int, int]:
    x0 = int(row.get("valid_x0", 0))
    y0 = int(row.get("valid_y0", 0))
    width = int(row.get("valid_width", 80))
    height = int(row.get("valid_height", 80))
    if x0 < 0 or y0 < 0 or width <= 0 or height <= 0:
        raise ValueError(f"无效ROI: x={x0} y={y0} width={width} height={height}")
    if x0 + width > 80 or y0 + height > 80:
        raise ValueError(f"ROI超出80x80: x={x0} y={y0} width={width} height={height}")
    return x0, y0, width, height


def read_lowres_mask(manifest_path: Path, row: dict[str, str], geometry, cv2, np):
    path = manifest_path.parent / row["mask_file"]
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"无法读取Mask: {path}")
    x0, y0, width, height = geometry
    if mask.shape == (80, 80):
        canvas = mask.copy()
    else:
        resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        canvas = np.full((80, 80), CLASS_UNKNOWN, dtype=np.uint8)
        canvas[y0 : y0 + height, x0 : x0 + width] = resized
    classes = set(int(value) for value in np.unique(canvas))
    if not classes.issubset({CLASS_UNKNOWN, CLASS_STATIC, CLASS_DYNAMIC}):
        raise ValueError(f"Mask含未知类别{sorted(classes)}: {path}")
    return canvas, mask.shape


def dilate(binary, radius: int, cv2, np):
    if radius == 0:
        return binary.copy()
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
    return cv2.dilate(binary.astype(np.uint8), kernel, iterations=1).astype(bool)


def area_filtered_components(binary, min_area: int, cv2, np):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8
    )
    support = np.zeros(binary.shape, dtype=bool)
    components: list[object] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        component = labels == label
        support |= component
        components.append(component)
    return support, components


def source_class_allowed(c0_class: int, source_policy: str) -> bool:
    """Return whether one C0 source class may be promoted to DYNAMIC."""
    if source_policy == "all":
        return c0_class in {CLASS_UNKNOWN, CLASS_STATIC}
    if source_policy == "unknown_only":
        return c0_class == CLASS_UNKNOWN
    raise ValueError(f"未知source-policy: {source_policy}")


def apply_source_policy(candidate_kept, c0_stack, source_policy: str):
    """Apply the C0-class conflict policy after geometric/temporal filtering."""
    if source_policy == "all":
        return candidate_kept.copy()
    if source_policy == "unknown_only":
        return candidate_kept & (c0_stack == CLASS_UNKNOWN)
    raise ValueError(f"未知source-policy: {source_policy}")


def main() -> int:
    args = parse_args()
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        print(f"[错误] 需要NumPy和OpenCV: {error}", file=sys.stderr)
        return 2

    try:
        validate_parameters(args)
        manifest_rows = read_manifest(args.frame_manifest.resolve())
        manifest = {int(row["frame_index"]): row for row in manifest_rows}
        c0_rows = read_keyed_csv(args.c0_mask_manifest.resolve())
        raw_rows = read_keyed_csv(args.raw_c3_mask_manifest.resolve())
        end = args.end_frame if args.end_frame is not None else max(raw_rows)
        requested = list(range(args.start_frame, end + 1))
        missing = [
            frame for frame in requested
            if frame not in manifest or frame not in c0_rows or frame not in raw_rows
        ]
        if missing:
            raise ValueError(f"输入缺少帧: {missing[:20]}")
        geometry = geometry_from_manifest(manifest[requested[0]])
        for frame in requested:
            if geometry_from_manifest(manifest[frame]) != geometry:
                raise ValueError(f"frame={frame}的有效ROI发生变化")
            c0_timestamp = int(c0_rows[frame]["camera_timestamp_ns"])
            raw_timestamp = int(raw_rows[frame]["camera_timestamp_ns"])
            expected = int(manifest[frame]["camera_timestamp_ns"])
            if c0_timestamp != expected or raw_timestamp != expected:
                raise ValueError(f"frame={frame}的Mask时间戳不一致")
    except (OSError, ValueError, KeyError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    output_dir = args.output_dir.resolve()
    mask_dir = output_dir / "masks"
    frames_path = output_dir / "frames.csv"
    mask_manifest_path = output_dir / "mask_manifest.csv"
    metadata_path = output_dir / "metadata.json"
    config_path = output_dir / "run_config.json"
    outputs = [frames_path, mask_manifest_path, metadata_path, config_path]
    if not args.overwrite and any(path.exists() for path in outputs):
        print("[错误] 输出已存在；请使用--overwrite或新目录", file=sys.stderr)
        return 2
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    identity = {
        "schema": "c3_class_aware_filter_run_v2",
        "c0_mask_manifest": str(args.c0_mask_manifest.resolve()),
        "raw_c3_mask_manifest": str(args.raw_c3_mask_manifest.resolve()),
        "frame_manifest": str(args.frame_manifest.resolve()),
        "mode": args.mode,
        "start_frame": requested[0],
        "end_frame_inclusive": requested[-1],
        "spatial_radius": args.spatial_radius,
        "min_new_component_area": args.min_new_component_area,
        "temporal_window": args.temporal_window,
        "temporal_min_hits": args.temporal_min_hits,
        "temporal_radius": args.temporal_radius,
        "source_policy": args.source_policy,
    }
    config_path.write_text(json.dumps(identity, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    c0_masks = []
    raw_masks = []
    full_shapes: list[tuple[int, int]] = []
    try:
        for number, frame in enumerate(requested, 1):
            c0_mask, c0_shape = read_lowres_mask(
                args.c0_mask_manifest.resolve(), c0_rows[frame], geometry, cv2, np
            )
            raw_mask, raw_shape = read_lowres_mask(
                args.raw_c3_mask_manifest.resolve(), raw_rows[frame], geometry, cv2, np
            )
            if c0_shape != raw_shape:
                raise ValueError(f"frame={frame}的C0/C3 Mask尺寸不一致: {c0_shape} vs {raw_shape}")
            if np.any((c0_mask == CLASS_DYNAMIC) & (raw_mask != CLASS_DYNAMIC)):
                raise ValueError(f"frame={frame}的raw C3抑制了C0动态像素")
            c0_masks.append(c0_mask)
            raw_masks.append(raw_mask)
            full_shapes.append(c0_shape)
            if args.progress_every > 0 and number % args.progress_every == 0:
                print(f"[读取] {number}/{len(requested)}")
    except (OSError, ValueError, KeyError) as error:
        print(f"[错误] 读取Mask失败: {error}", file=sys.stderr)
        return 2

    c0_stack = np.stack(c0_masks)
    raw_stack = np.stack(raw_masks)
    roi = np.zeros((80, 80), dtype=bool)
    x0, y0, valid_width, valid_height = geometry
    roi[y0 : y0 + valid_height, x0 : x0 + valid_width] = True
    c0_dynamic = c0_stack == CLASS_DYNAMIC
    raw_dynamic = raw_stack == CLASS_DYNAMIC
    additions = raw_dynamic & ~c0_dynamic & roi[None, :, :]

    expansion_kept = np.zeros_like(additions)
    far_candidates = np.zeros_like(additions)
    large_support = np.zeros_like(additions)
    components_by_frame: list[list[object]] = []
    for index in range(len(requested)):
        near = dilate(c0_dynamic[index], args.spatial_radius, cv2, np)
        expansion_kept[index] = additions[index] & near
        far = additions[index] & ~near
        far_candidates[index] = far
        support, components = area_filtered_components(
            far, args.min_new_component_area, cv2, np
        )
        large_support[index] = support
        components_by_frame.append(components)

    persistent_kept = np.zeros_like(additions)
    if args.mode == "expansion_persistent":
        half_window = args.temporal_window // 2
        for index, components in enumerate(components_by_frame):
            first = max(0, index - half_window)
            last = min(len(requested), index + half_window + 1)
            for component in components:
                search = dilate(component, args.temporal_radius, cv2, np)
                hits = sum(bool(np.any(search & large_support[other])) for other in range(first, last))
                if hits >= args.temporal_min_hits:
                    persistent_kept[index] |= component

    candidate_kept = expansion_kept | persistent_kept
    kept_additions = apply_source_policy(candidate_kept, c0_stack, args.source_policy)
    policy_rejected = candidate_kept & ~kept_additions
    output_stack = c0_stack.copy()
    output_stack[kept_additions] = CLASS_DYNAMIC

    frame_fields = [
        "frame_index", "camera_timestamp_ns", "mask_file", "valid",
        "c0_dynamic_pixels", "raw_c3_dynamic_pixels", "raw_added_pixels",
        "raw_added_from_static", "raw_added_from_unknown",
        "expansion_kept_pixels", "large_far_candidate_pixels",
        "persistent_kept_pixels", "kept_added_pixels", "kept_from_static",
        "kept_from_unknown", "rejected_added_pixels", "output_dynamic_pixels",
        "full_unknown_pixels", "full_static_pixels", "full_dynamic_pixels",
        "candidate_kept_pixels", "policy_rejected_pixels",
        "policy_rejected_from_static", "policy_rejected_from_unknown",
    ]
    records: list[dict[str, object]] = []
    totals = {field: 0 for field in frame_fields[4:]}
    try:
        for index, frame in enumerate(requested):
            c0 = c0_stack[index]
            raw = raw_stack[index]
            output = output_stack[index]
            added = additions[index]
            kept = kept_additions[index]
            from_static = added & (c0 == CLASS_STATIC)
            from_unknown = added & (c0 == CLASS_UNKNOWN)
            kept_static = kept & (c0 == CLASS_STATIC)
            kept_unknown = kept & (c0 == CLASS_UNKNOWN)
            policy_rejected_frame = policy_rejected[index]
            height, width = full_shapes[index]
            full = cv2.resize(
                output[y0 : y0 + valid_height, x0 : x0 + valid_width],
                (width, height), interpolation=cv2.INTER_NEAREST,
            )
            file_name = f"mask_{frame:05d}.png"
            relative = f"masks/{file_name}"
            if not cv2.imwrite(str(mask_dir / file_name), full):
                raise OSError(f"无法写入Mask: {mask_dir / file_name}")
            full_counts = np.bincount(full.reshape(-1), minlength=3)
            row = {
                "frame_index": frame,
                "camera_timestamp_ns": manifest[frame]["camera_timestamp_ns"],
                "mask_file": relative,
                "valid": 1,
                "c0_dynamic_pixels": int((c0 == CLASS_DYNAMIC).sum()),
                "raw_c3_dynamic_pixels": int((raw == CLASS_DYNAMIC).sum()),
                "raw_added_pixels": int(added.sum()),
                "raw_added_from_static": int(from_static.sum()),
                "raw_added_from_unknown": int(from_unknown.sum()),
                "expansion_kept_pixels": int(expansion_kept[index].sum()),
                "large_far_candidate_pixels": int(large_support[index].sum()),
                "persistent_kept_pixels": int(persistent_kept[index].sum()),
                "kept_added_pixels": int(kept.sum()),
                "kept_from_static": int(kept_static.sum()),
                "kept_from_unknown": int(kept_unknown.sum()),
                "rejected_added_pixels": int(added.sum() - kept.sum()),
                "output_dynamic_pixels": int((output == CLASS_DYNAMIC).sum()),
                "full_unknown_pixels": int(full_counts[CLASS_UNKNOWN]),
                "full_static_pixels": int(full_counts[CLASS_STATIC]),
                "full_dynamic_pixels": int(full_counts[CLASS_DYNAMIC]),
                "candidate_kept_pixels": int(candidate_kept[index].sum()),
                "policy_rejected_pixels": int(policy_rejected_frame.sum()),
                "policy_rejected_from_static": int(
                    (policy_rejected_frame & (c0 == CLASS_STATIC)).sum()
                ),
                "policy_rejected_from_unknown": int(
                    (policy_rejected_frame & (c0 == CLASS_UNKNOWN)).sum()
                ),
            }
            records.append(row)
            for field in totals:
                totals[field] += int(row[field])
            if args.progress_every > 0 and (index + 1) % args.progress_every == 0:
                print(f"[输出] {index + 1}/{len(requested)}")
    except (OSError, ValueError) as error:
        print(f"[错误] 输出Mask失败: {error}", file=sys.stderr)
        return 2

    with frames_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=frame_fields)
        writer.writeheader()
        writer.writerows(records)

    manifest_fields = [
        "frame_index", "camera_timestamp_ns", "mask_file", "valid",
        "unknown_pixels", "static_pixels", "dynamic_pixels", "dynamic_ratio",
    ]
    with mask_manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=manifest_fields)
        writer.writeheader()
        for row in records:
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

    raw_added = totals["raw_added_pixels"]
    kept_added = totals["kept_added_pixels"]
    full_total = totals["full_unknown_pixels"] + totals["full_static_pixels"] + totals["full_dynamic_pixels"]
    metadata = dict(identity)
    metadata.update({
        "frame_count": len(requested),
        "low_resolution_shape_y_x": [80, 80],
        "valid_roi_xywh": [x0, y0, valid_width, valid_height],
        "class_encoding": {"UNKNOWN": 0, "STATIC": 1, "DYNAMIC": 2},
        "statistics_low_resolution": totals,
        "retention": {
            "raw_added_pixels": raw_added,
            "kept_added_pixels": kept_added,
            "rejected_added_pixels": raw_added - kept_added,
            "kept_ratio": kept_added / max(raw_added, 1),
            "kept_from_static_ratio": totals["kept_from_static"] / max(totals["raw_added_from_static"], 1),
            "kept_from_unknown_ratio": totals["kept_from_unknown"] / max(totals["raw_added_from_unknown"], 1),
        },
        "statistics_full_resolution": {
            "unknown_pixels": totals["full_unknown_pixels"],
            "static_pixels": totals["full_static_pixels"],
            "dynamic_pixels": totals["full_dynamic_pixels"],
            "dynamic_ratio": totals["full_dynamic_pixels"] / max(full_total, 1),
        },
        "invariants": {
            "all_c0_dynamic_preserved": bool(np.all(output_stack[c0_dynamic] == CLASS_DYNAMIC)),
            "only_raw_c3_additions_can_be_added": bool(np.all(~kept_additions | additions)),
            "source_policy_respected": bool(
                args.source_policy != "unknown_only"
                or not np.any(kept_additions & (c0_stack == CLASS_STATIC))
            ),
        },
        "limitations": [
            "Temporal persistence is measured in image coordinates with a dilation tolerance; no optical-flow warping is applied.",
            "No dynamic-mask ground truth is used; retained regions remain candidate dynamics.",
        ],
    })
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[完成] mode={args.mode} source_policy={args.source_policy} 帧={len(requested)} 原始新增={raw_added} "
        f"保留={kept_added} 拒绝={raw_added-kept_added} 输出={output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

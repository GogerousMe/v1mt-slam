#!/usr/bin/env python3
"""Render representative C0/C2/C3 late-fusion panels.

The tool can automatically select frames with the most C3-added dynamic cells
from frames.csv and can also include explicit frame ranges.  MT strength maps
use a shared per-frame scale so sparse C2 support is not visually exaggerated.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from visualize_c0_oms_comparison import (
    CLASS_DYNAMIC,
    CLASS_STATIC,
    CLASS_UNKNOWN,
    decode_response,
    load_mask_canvas,
    load_source,
    mask_overlay,
    read_response,
    read_rows,
    strength_color,
    titled_cell,
    valid_roi,
)


def parse_frame_spec(text: str) -> list[int]:
    """Parse comma-separated frame numbers and inclusive ranges."""
    if not text.strip():
        return []
    result: set[int] = set()
    for raw_item in text.split(","):
        item = raw_item.strip()
        if not item:
            continue
        if "-" in item:
            parts = item.split("-", 1)
            try:
                start, end = int(parts[0]), int(parts[1])
            except ValueError as error:
                raise ValueError(f"无效帧范围: {item}") from error
            if start < 0 or end < start:
                raise ValueError(f"无效帧范围: {item}")
            result.update(range(start, end + 1))
        else:
            try:
                frame = int(item)
            except ValueError as error:
                raise ValueError(f"无效帧号: {item}") from error
            if frame < 0:
                raise ValueError(f"帧号不能为负数: {frame}")
            result.add(frame)
    return sorted(result)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c0_spike_txt", type=Path)
    parser.add_argument("c0_index_csv", type=Path)
    parser.add_argument("c0_mask_manifest", type=Path)
    parser.add_argument("c2_spike_txt", type=Path)
    parser.add_argument("c2_index_csv", type=Path)
    parser.add_argument("c3_mask_manifest", type=Path)
    parser.add_argument("c3_frames_csv", type=Path)
    parser.add_argument("frame_manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument(
        "--frames",
        default="",
        help='Additional frames/ranges, for example "118-122,279-281,431-438".',
    )
    parser.add_argument("--cell-size", type=int, default=320)
    parser.add_argument("--strength-percentile", type=float, default=99.0)
    parser.add_argument("--active-threshold", type=float, default=0.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def select_frames(rows: dict[int, dict[str, str]], top_k: int, explicit: list[int]) -> list[int]:
    if top_k < 0:
        raise ValueError("top-k不能为负数")
    ranked = sorted(
        rows,
        key=lambda frame: (-added_count(rows[frame]), frame),
    )
    selected = set(ranked[:top_k])
    selected.update(explicit)
    if not selected:
        raise ValueError("没有选择任何帧；请设置--top-k或--frames")
    missing = sorted(selected.difference(rows))
    if missing:
        raise ValueError(f"C3 frames.csv缺少帧: {missing[:20]}")
    return sorted(selected)


def added_count(row: dict[str, str]) -> int:
    if "kept_added_pixels" in row:
        return int(row["kept_added_pixels"])
    return int(row.get("added_dynamic_pixels", "0"))


def additions_overlay(source, c0_mask, c3_mask, cv2, np):
    """Overlay C3 additions, separated by their C0 source class."""
    added = (c3_mask == CLASS_DYNAMIC) & (c0_mask != CLASS_DYNAMIC)
    from_static = added & (c0_mask == CLASS_STATIC)
    from_unknown = added & (c0_mask == CLASS_UNKNOWN)
    result = source.copy()
    tint = np.zeros_like(result)
    tint[from_static] = (0, 165, 255)       # orange
    tint[from_unknown] = (255, 0, 255)      # magenta
    result[added] = cv2.addWeighted(result, 0.35, tint, 0.65, 0)[added]
    for mask, color in ((from_static, (0, 215, 255)), (from_unknown, (255, 80, 255))):
        contours, _ = cv2.findContours(
            mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(result, contours, -1, color, 1)
    return result, int(from_static.sum()), int(from_unknown.sum())


def main() -> int:
    args = parse_args()
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        print(f"[错误] 需要NumPy和OpenCV: {error}", file=sys.stderr)
        return 2

    if args.cell_size < 120:
        print("[错误] cell-size必须>=120", file=sys.stderr)
        return 2
    if not 50.0 <= args.strength_percentile <= 100.0:
        print("[错误] strength-percentile必须位于[50,100]", file=sys.stderr)
        return 2

    inputs = [
        args.c0_spike_txt, args.c0_index_csv, args.c0_mask_manifest,
        args.c2_spike_txt, args.c2_index_csv, args.c3_mask_manifest,
        args.c3_frames_csv, args.frame_manifest,
    ]
    missing_files = [str(path) for path in inputs if not path.is_file()]
    if missing_files:
        print("[错误] 输入文件不存在:\n  " + "\n  ".join(missing_files), file=sys.stderr)
        return 2

    try:
        explicit = parse_frame_spec(args.frames)
        manifest = read_rows(args.frame_manifest.resolve())
        c0_index = read_rows(args.c0_index_csv.resolve())
        c2_index = read_rows(args.c2_index_csv.resolve())
        c0_masks = read_rows(args.c0_mask_manifest.resolve())
        c3_masks = read_rows(args.c3_mask_manifest.resolve())
        c3_frames = read_rows(args.c3_frames_csv.resolve())
        selected = select_frames(c3_frames, args.top_k, explicit)
    except (OSError, ValueError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    collections = [manifest, c0_index, c2_index, c0_masks, c3_masks]
    missing_frames = [frame for frame in selected if any(frame not in table for table in collections)]
    if missing_frames:
        print(f"[错误] 输入缺少帧: {missing_frames[:20]}", file=sys.stderr)
        return 2

    output_dir = args.output_dir.resolve()
    panel_dir = output_dir / "panels"
    csv_path = output_dir / "selected_frames.csv"
    summary_path = output_dir / "summary.json"
    if not args.overwrite and (csv_path.exists() or summary_path.exists()):
        print("[错误] 输出已存在；请使用--overwrite或新目录", file=sys.stderr)
        return 2
    output_dir.mkdir(parents=True, exist_ok=True)
    panel_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    try:
        with args.c0_spike_txt.resolve().open("rb") as c0_stream, args.c2_spike_txt.resolve().open("rb") as c2_stream:
            for number, frame in enumerate(selected, 1):
                manifest_row = manifest[frame]
                roi = valid_roi(manifest_row, np)
                c0_response = read_response(c0_stream, c0_index[frame], np)
                c2_response = read_response(c2_stream, c2_index[frame], np)
                c0_strength, _, _, c0_active = decode_response(
                    c0_response, roi, args.active_threshold, np
                )
                c2_strength, _, _, c2_active = decode_response(
                    c2_response, roi, args.active_threshold, np
                )
                positive = np.concatenate([
                    c0_strength[roi & (c0_strength > 0)],
                    c2_strength[roi & (c2_strength > 0)],
                ])
                shared_upper = (
                    float(np.percentile(positive, args.strength_percentile))
                    if positive.size else 1.0
                )

                source_path = args.frame_manifest.resolve().parent / manifest_row["input_file"]
                source = load_source(source_path, cv2, np)
                c0_mask = load_mask_canvas(
                    args.c0_mask_manifest.resolve(), c0_masks[frame], roi, cv2, np
                )
                c3_mask = load_mask_canvas(
                    args.c3_mask_manifest.resolve(), c3_masks[frame], roi, cv2, np
                )
                added_image, added_static, added_unknown = additions_overlay(
                    source, c0_mask, c3_mask, cv2, np
                )
                valid_count = max(int(roi.sum()), 1)
                c0_dynamic = int(((c0_mask == CLASS_DYNAMIC) & roi).sum())
                c3_dynamic = int(((c3_mask == CLASS_DYNAMIC) & roi).sum())
                c0_active_count = int(c0_active.sum())
                c2_active_count = int(c2_active.sum())
                added_total = added_static + added_unknown
                expected_added = added_count(c3_frames[frame])
                if added_total != expected_added:
                    raise ValueError(
                        f"frame={frame}可视化Mask新增={added_total}，frames.csv记录={expected_added}"
                    )

                cells = [
                    titled_cell(source, "Input", f"frame {frame}", args.cell_size, cv2, np),
                    titled_cell(
                        strength_color(c0_strength, roi, shared_upper, cv2, np),
                        "C0 RGB MT strength", f"active {c0_active_count/valid_count:.1%}",
                        args.cell_size, cv2, np,
                    ),
                    titled_cell(
                        strength_color(c2_strength, roi, shared_upper, cv2, np),
                        "C2 DVS+OMS MT strength", f"active {c2_active_count/valid_count:.1%}",
                        args.cell_size, cv2, np,
                    ),
                    titled_cell(
                        mask_overlay(source, c0_mask, cv2, np),
                        "C0 dynamic Mask", f"dynamic {c0_dynamic/valid_count:.1%}",
                        args.cell_size, cv2, np,
                    ),
                    titled_cell(
                        mask_overlay(source, c3_mask, cv2, np),
                        "Output dynamic Mask", f"dynamic {c3_dynamic/valid_count:.1%}",
                        args.cell_size, cv2, np,
                    ),
                    titled_cell(
                        added_image, "C3 additions",
                        f"orange=STATIC {added_static}, magenta=UNKNOWN {added_unknown}",
                        args.cell_size, cv2, np,
                    ),
                ]
                panel = np.concatenate(
                    [np.concatenate(cells[:3], axis=1), np.concatenate(cells[3:], axis=1)],
                    axis=0,
                )
                panel_path = panel_dir / f"frame_{frame:05d}.png"
                if not cv2.imwrite(str(panel_path), panel):
                    raise OSError(f"无法写入面板: {panel_path}")
                records.append({
                    "frame_index": frame,
                    "camera_timestamp_ns": manifest_row["camera_timestamp_ns"],
                    "render_order": number,
                    "c0_active_pixels": c0_active_count,
                    "c2_active_pixels": c2_active_count,
                    "c0_dynamic_pixels": c0_dynamic,
                    "c3_dynamic_pixels": c3_dynamic,
                    "added_from_static": added_static,
                    "added_from_unknown": added_unknown,
                    "added_total": added_total,
                    "panel_file": str(panel_path.relative_to(output_dir)),
                })
    except (OSError, UnicodeDecodeError, ValueError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "schema": "c3_dual_branch_visualization_v1",
        "selected_frames": selected,
        "top_k": args.top_k,
        "explicit_frame_spec": args.frames,
        "rendered_frames": len(records),
        "shared_strength_scale": f"per-frame p{args.strength_percentile:g} over C0 and C2 positive MT responses",
        "added_dynamic_totals_selected": {
            "from_static": sum(int(row["added_from_static"]) for row in records),
            "from_unknown": sum(int(row["added_from_unknown"]) for row in records),
            "total": sum(int(row["added_total"]) for row in records),
        },
        "legend": {
            "mask_overlay": "red fill/yellow outline = DYNAMIC",
            "c3_additions": "orange = C0 STATIC to C3 DYNAMIC; magenta = C0 UNKNOWN to C3 DYNAMIC",
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[完成] 选择帧={len(selected)} 面板={panel_dir}")
    print(f"[完成] 统计={csv_path} / {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

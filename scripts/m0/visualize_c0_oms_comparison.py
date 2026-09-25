#!/usr/bin/env python3
"""Render aligned C0 versus event+OMS MT responses and dynamic masks.

The two MT strength maps share one per-frame scale.  This is intentional:
normalizing them independently would hide the loss of spatial response support.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


DIRECTION_ANGLES_IMAGE_DEG = [0, -45, -90, -135, 180, 135, 90, 45]
CLASS_UNKNOWN = 0
CLASS_STATIC = 1
CLASS_DYNAMIC = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare aligned C0 and event+OMS MT responses/masks."
    )
    parser.add_argument("c0_spike_txt", type=Path)
    parser.add_argument("c0_index_csv", type=Path)
    parser.add_argument("c0_mask_manifest", type=Path)
    parser.add_argument("oms_spike_txt", type=Path)
    parser.add_argument("oms_index_csv", type=Path)
    parser.add_argument("oms_mask_manifest", type=Path)
    parser.add_argument("frame_manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=999, help="Inclusive")
    parser.add_argument("--render-step", type=int, default=1)
    parser.add_argument("--cell-size", type=int, default=320)
    parser.add_argument("--strength-percentile", type=float, default=99.0)
    parser.add_argument("--active-threshold", type=float, default=0.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_rows(path: Path, key: str = "frame_index") -> dict[int, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or key not in rows[0]:
        raise ValueError(f"Missing '{key}' rows in {path}")
    result: dict[int, dict[str, str]] = {}
    for row in rows:
        frame = int(row[key])
        if frame in result:
            raise ValueError(f"Duplicate frame_index={frame} in {path}")
        result[frame] = row
    return result


def read_response(stream, row: dict[str, str], np):
    if row.get("valid", "1") != "1":
        raise ValueError(f"Invalid MT row for frame {row.get('frame_index')}")
    stream.seek(int(row["byte_offset"]))
    raw = stream.read(int(row["byte_length"]))
    values = np.fromstring(
        raw.decode("ascii").strip().replace(",", " "), dtype=np.float32, sep=" "
    )
    if values.size != 8 * 80 * 80:
        raise ValueError(
            f"Frame {row.get('frame_index')} contains {values.size}, expected 51200 values"
        )
    return values.reshape(8, 80, 80)


def valid_roi(row: dict[str, str], np):
    mask = np.zeros((80, 80), dtype=bool)
    x0 = int(row.get("valid_x0", 0))
    y0 = int(row.get("valid_y0", 0))
    width = int(row.get("valid_width", 80))
    height = int(row.get("valid_height", 80))
    if x0 < 0 or y0 < 0 or width <= 0 or height <= 0:
        raise ValueError(f"Invalid ROI x={x0} y={y0} w={width} h={height}")
    mask[y0 : min(y0 + height, 80), x0 : min(x0 + width, 80)] = True
    return mask


def decode_response(response, roi, active_threshold, np):
    angles = np.radians(np.asarray(DIRECTION_ANGLES_IMAGE_DEG, dtype=np.float32))
    strength = response.sum(axis=0, dtype=np.float32)
    vx = (response * np.cos(angles)[:, None, None]).sum(axis=0)
    vy = (response * np.sin(angles)[:, None, None]).sum(axis=0)
    confidence = np.zeros((80, 80), dtype=np.float32)
    active = (strength > active_threshold) & roi
    confidence[active] = np.hypot(vx[active], vy[active]) / strength[active]
    angle = np.arctan2(vy, vx).astype(np.float32)
    return strength, confidence, angle, active


def load_source(path: Path, cv2, np):
    source = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if source is None:
        return np.zeros((80, 80, 3), dtype=np.uint8)
    if source.shape != (80, 80):
        source = cv2.resize(source, (80, 80), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)


def load_mask_canvas(manifest_path: Path, row: dict[str, str], roi, cv2, np):
    if row.get("valid", "1") != "1":
        return np.zeros((80, 80), dtype=np.uint8)
    mask_path = manifest_path.parent / row["mask_file"]
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Cannot read mask: {mask_path}")
    if mask.shape == (80, 80):
        return mask
    ys, xs = np.where(roi)
    if xs.size == 0:
        raise ValueError("Valid ROI is empty")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    resized = cv2.resize(mask, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((80, 80), dtype=np.uint8)
    canvas[y0:y1, x0:x1] = resized
    return canvas


def strength_color(strength, roi, shared_upper, cv2, np):
    scaled = np.clip(strength / max(shared_upper, 1e-12) * 255.0, 0, 255).astype(
        np.uint8
    )
    color = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    color[~roi] = 0
    return color


def direction_color(strength, confidence, angle, roi, shared_upper, cv2, np):
    hsv = np.zeros((80, 80, 3), dtype=np.uint8)
    hsv[..., 0] = np.mod((angle + np.pi) / (2.0 * np.pi) * 179.0, 180).astype(
        np.uint8
    )
    hsv[..., 1] = np.clip(confidence * 255.0, 0, 255).astype(np.uint8)
    hsv[..., 2] = np.clip(
        strength / max(shared_upper, 1e-12) * 255.0, 0, 255
    ).astype(np.uint8)
    color = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    color[~roi] = 0
    return color


def active_comparison(c0_active, oms_active, np):
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    only_c0 = c0_active & ~oms_active
    only_oms = oms_active & ~c0_active
    both = c0_active & oms_active
    image[only_c0] = (255, 180, 0)   # cyan-blue: C0 only
    image[only_oms] = (180, 0, 255)  # magenta: OMS only
    image[both] = (255, 255, 255)
    return image


def mask_color(mask, np):
    color = np.zeros((80, 80, 3), dtype=np.uint8)
    color[mask == CLASS_UNKNOWN] = (48, 48, 48)
    color[mask == CLASS_STATIC] = (80, 180, 80)
    color[mask == CLASS_DYNAMIC] = (40, 40, 230)
    return color


def mask_overlay(source, mask, cv2, np):
    result = source.copy()
    dynamic = mask == CLASS_DYNAMIC
    tint = np.zeros_like(result)
    tint[dynamic] = (20, 20, 255)
    result[dynamic] = cv2.addWeighted(result, 0.45, tint, 0.55, 0)[dynamic]
    contours, _ = cv2.findContours(
        dynamic.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(result, contours, -1, (0, 255, 255), 1)
    return result


def mask_difference(c0_mask, oms_mask, np):
    c0 = c0_mask == CLASS_DYNAMIC
    oms = oms_mask == CLASS_DYNAMIC
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    image[c0 & ~oms] = (255, 180, 0)
    image[oms & ~c0] = (180, 0, 255)
    image[c0 & oms] = (0, 255, 255)
    return image


def titled_cell(image, title, subtitle, cell_size, cv2, np):
    header = 46
    body = cv2.resize(image, (cell_size, cell_size), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((cell_size + header, cell_size, 3), 245, dtype=np.uint8)
    canvas[header:] = body
    cv2.putText(canvas, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (28, 28, 28), 1, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (8, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (75, 75, 75), 1, cv2.LINE_AA)
    return canvas


def safe_mean(values, np):
    return float(np.mean(values)) if values else 0.0


def draw_sequence_plot(records, output_path: Path, cv2, np):
    width, height = 1600, 920
    canvas = np.full((height, width, 3), 250, dtype=np.uint8)
    margin_x, margin_y, gap = 70, 65, 55
    plot_w = (width - 2 * margin_x - gap) // 2
    plot_h = (height - 2 * margin_y - gap) // 2
    specs = [
        ("c0_active_pixel_ratio", "oms_active_pixel_ratio", "Active pixel ratio", 100.0, "%"),
        ("c0_total_spikes", "oms_total_spikes", "Spikes per frame (window-dependent)", 1.0, ""),
        ("c0_mean_strength_active", "oms_mean_strength_active", "Mean strength at active pixels", 1.0, ""),
        ("c0_dynamic_ratio_roi", "oms_dynamic_ratio_roi", "Dynamic Mask ratio in valid ROI", 100.0, "%"),
    ]
    c0_color = (210, 105, 30)
    oms_color = (35, 120, 235)
    for panel_index, (c0_key, oms_key, title, scale, suffix) in enumerate(specs):
        col, row = panel_index % 2, panel_index // 2
        x0 = margin_x + col * (plot_w + gap)
        y0 = margin_y + row * (plot_h + gap)
        values_c0 = np.asarray([float(item[c0_key]) * scale for item in records], dtype=np.float64)
        values_oms = np.asarray([float(item[oms_key]) * scale for item in records], dtype=np.float64)
        combined = np.concatenate([values_c0[np.isfinite(values_c0)], values_oms[np.isfinite(values_oms)]])
        ymax = float(np.percentile(combined, 99.0)) if combined.size else 1.0
        ymax = max(ymax * 1.08, 1e-9)
        cv2.rectangle(canvas, (x0, y0), (x0 + plot_w, y0 + plot_h), (220, 220, 220), 1)
        for tick in range(5):
            yy = y0 + int(plot_h * tick / 4)
            value = ymax * (1.0 - tick / 4)
            cv2.line(canvas, (x0, yy), (x0 + plot_w, yy), (232, 232, 232), 1)
            cv2.putText(canvas, f"{value:.2g}{suffix}", (x0 - 58, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 80, 80), 1, cv2.LINE_AA)
        cv2.putText(canvas, title, (x0, y0 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25, 25, 25), 1, cv2.LINE_AA)

        def points(values):
            if len(values) == 1:
                xs = np.asarray([x0], dtype=np.int32)
            else:
                xs = np.linspace(x0, x0 + plot_w, len(values)).astype(np.int32)
            clipped = np.clip(values, 0.0, ymax)
            ys = (y0 + plot_h - clipped / ymax * plot_h).astype(np.int32)
            return np.stack([xs, ys], axis=1).reshape(-1, 1, 2)

        cv2.polylines(canvas, [points(values_c0)], False, c0_color, 2, cv2.LINE_AA)
        cv2.polylines(canvas, [points(values_oms)], False, oms_color, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"frames {records[0]['frame_index']}..{records[-1]['frame_index']}", (x0, y0 + plot_h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (85, 85, 85), 1, cv2.LINE_AA)

    cv2.line(canvas, (width - 330, 25), (width - 285, 25), c0_color, 3)
    cv2.putText(canvas, "C0", (width - 275, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (35, 35, 35), 1, cv2.LINE_AA)
    cv2.line(canvas, (width - 205, 25), (width - 160, 25), oms_color, 3)
    cv2.putText(canvas, "Event+OMS", (width - 150, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (35, 35, 35), 1, cv2.LINE_AA)
    cv2.imwrite(str(output_path), canvas)


def main() -> int:
    args = parse_args()
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        print(f"[错误] 需要 NumPy 和 OpenCV: {error}", file=sys.stderr)
        return 2

    if args.start_frame < 0 or args.end_frame < args.start_frame:
        print("[错误] 帧范围无效", file=sys.stderr)
        return 2
    if args.render_step <= 0 or args.cell_size < 120:
        print("[错误] render-step必须>0且cell-size必须>=120", file=sys.stderr)
        return 2
    if not 50.0 <= args.strength_percentile <= 100.0:
        print("[错误] strength-percentile必须在[50,100]", file=sys.stderr)
        return 2

    paths = [
        args.c0_spike_txt, args.c0_index_csv, args.c0_mask_manifest,
        args.oms_spike_txt, args.oms_index_csv, args.oms_mask_manifest,
        args.frame_manifest,
    ]
    missing_files = [str(path) for path in paths if not path.is_file()]
    if missing_files:
        print("[错误] 输入文件不存在:\n  " + "\n  ".join(missing_files), file=sys.stderr)
        return 2

    output_dir = args.output_dir.resolve()
    panel_dir = output_dir / "panels"
    csv_path = output_dir / "frame_comparison.csv"
    summary_path = output_dir / "summary.json"
    plot_path = output_dir / "sequence_metrics.png"
    if not args.overwrite and (csv_path.exists() or summary_path.exists() or plot_path.exists()):
        print("[错误] 输出已存在；请使用--overwrite或新目录", file=sys.stderr)
        return 2

    try:
        manifest = read_rows(args.frame_manifest.resolve())
        c0_index = read_rows(args.c0_index_csv.resolve())
        oms_index = read_rows(args.oms_index_csv.resolve())
        c0_masks = read_rows(args.c0_mask_manifest.resolve())
        oms_masks = read_rows(args.oms_mask_manifest.resolve())
    except (OSError, ValueError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    requested = list(range(args.start_frame, args.end_frame + 1, args.render_step))
    collections = [manifest, c0_index, oms_index, c0_masks, oms_masks]
    missing_frames = [f for f in requested if any(f not in table for table in collections)]
    if missing_frames:
        print(f"[错误] 输入缺少帧: {missing_frames[:20]}", file=sys.stderr)
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    panel_dir.mkdir(parents=True, exist_ok=True)
    records = []
    try:
        with args.c0_spike_txt.resolve().open("rb") as c0_stream, args.oms_spike_txt.resolve().open("rb") as oms_stream:
            for number, frame in enumerate(requested, 1):
                manifest_row = manifest[frame]
                roi = valid_roi(manifest_row, np)
                c0_response = read_response(c0_stream, c0_index[frame], np)
                oms_response = read_response(oms_stream, oms_index[frame], np)
                c0_strength, c0_confidence, c0_angle, c0_active = decode_response(
                    c0_response, roi, args.active_threshold, np
                )
                oms_strength, oms_confidence, oms_angle, oms_active = decode_response(
                    oms_response, roi, args.active_threshold, np
                )
                positive = np.concatenate(
                    [c0_strength[roi & (c0_strength > 0)], oms_strength[roi & (oms_strength > 0)]]
                )
                shared_upper = float(np.percentile(positive, args.strength_percentile)) if positive.size else 1.0

                source_path = args.frame_manifest.resolve().parent / manifest_row["input_file"]
                source = load_source(source_path, cv2, np)
                c0_mask = load_mask_canvas(args.c0_mask_manifest.resolve(), c0_masks[frame], roi, cv2, np)
                oms_mask = load_mask_canvas(args.oms_mask_manifest.resolve(), oms_masks[frame], roi, cv2, np)

                valid_count = max(int(roi.sum()), 1)
                c0_active_count = int(c0_active.sum())
                oms_active_count = int(oms_active.sum())
                c0_dynamic = int(((c0_mask == CLASS_DYNAMIC) & roi).sum())
                oms_dynamic = int(((oms_mask == CLASS_DYNAMIC) & roi).sum())
                c0_total = float(c0_strength[roi].sum())
                oms_total = float(oms_strength[roi].sum())
                c0_mean_active = float(c0_strength[c0_active].mean()) if c0_active_count else 0.0
                oms_mean_active = float(oms_strength[oms_active].mean()) if oms_active_count else 0.0

                cells = [
                    titled_cell(source, "Input", f"frame {frame}", args.cell_size, cv2, np),
                    titled_cell(strength_color(c0_strength, roi, shared_upper, cv2, np), "C0 MT strength", f"active {c0_active_count/valid_count:.1%}", args.cell_size, cv2, np),
                    titled_cell(strength_color(oms_strength, roi, shared_upper, cv2, np), "Event+OMS MT strength", f"active {oms_active_count/valid_count:.1%}", args.cell_size, cv2, np),
                    titled_cell(direction_color(c0_strength, c0_confidence, c0_angle, roi, shared_upper, cv2, np), "C0 MT direction", f"spikes {c0_total:.0f}", args.cell_size, cv2, np),
                    titled_cell(direction_color(oms_strength, oms_confidence, oms_angle, roi, shared_upper, cv2, np), "Event+OMS direction", f"spikes {oms_total:.0f}", args.cell_size, cv2, np),
                    titled_cell(active_comparison(c0_active, oms_active, np), "Active support", "cyan=C0 magenta=OMS white=both", args.cell_size, cv2, np),
                    titled_cell(mask_overlay(source, c0_mask, cv2, np), "C0 dynamic Mask", f"dynamic {c0_dynamic/valid_count:.1%}", args.cell_size, cv2, np),
                    titled_cell(mask_overlay(source, oms_mask, cv2, np), "Event+OMS dynamic Mask", f"dynamic {oms_dynamic/valid_count:.1%}", args.cell_size, cv2, np),
                    titled_cell(mask_difference(c0_mask, oms_mask, np), "Dynamic difference", "cyan=C0 magenta=OMS yellow=both", args.cell_size, cv2, np),
                ]
                panel = np.concatenate(
                    [np.concatenate(cells[0:3], axis=1), np.concatenate(cells[3:6], axis=1), np.concatenate(cells[6:9], axis=1)],
                    axis=0,
                )
                cv2.imwrite(str(panel_dir / f"frame_{frame:05d}.png"), panel)
                records.append({
                    "frame_index": frame,
                    "camera_timestamp_ns": manifest_row["camera_timestamp_ns"],
                    "c0_total_spikes": f"{c0_total:.12g}",
                    "oms_total_spikes": f"{oms_total:.12g}",
                    "oms_over_c0_total_spikes": f"{oms_total / c0_total:.12g}" if c0_total > 0 else "nan",
                    "c0_active_pixel_ratio": f"{c0_active_count / valid_count:.12g}",
                    "oms_active_pixel_ratio": f"{oms_active_count / valid_count:.12g}",
                    "c0_mean_strength_active": f"{c0_mean_active:.12g}",
                    "oms_mean_strength_active": f"{oms_mean_active:.12g}",
                    "c0_dynamic_ratio_roi": f"{c0_dynamic / valid_count:.12g}",
                    "oms_dynamic_ratio_roi": f"{oms_dynamic / valid_count:.12g}",
                    "shared_strength_upper": f"{shared_upper:.12g}",
                })
                if number % 100 == 0:
                    print(f"[进度] 已渲染 {number}/{len(requested)} 帧")
    except (OSError, UnicodeDecodeError, ValueError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    draw_sequence_plot(records, plot_path, cv2, np)

    numeric = lambda key: [float(row[key]) for row in records]
    summary = {
        "schema": "c0_oms_visual_comparison_v1",
        "frame_range": [args.start_frame, args.end_frame],
        "render_step": args.render_step,
        "rendered_frames": len(records),
        "shared_strength_scale": f"per-frame p{args.strength_percentile:g} over both positive MT maps",
        "statistics": {
            "c0_mean_total_spikes": safe_mean(numeric("c0_total_spikes"), np),
            "oms_mean_total_spikes": safe_mean(numeric("oms_total_spikes"), np),
            "c0_mean_active_pixel_ratio": safe_mean(numeric("c0_active_pixel_ratio"), np),
            "oms_mean_active_pixel_ratio": safe_mean(numeric("oms_active_pixel_ratio"), np),
            "c0_mean_strength_active": safe_mean(numeric("c0_mean_strength_active"), np),
            "oms_mean_strength_active": safe_mean(numeric("oms_mean_strength_active"), np),
            "c0_mean_dynamic_ratio_roi": safe_mean(numeric("c0_dynamic_ratio_roi"), np),
            "oms_mean_dynamic_ratio_roi": safe_mean(numeric("oms_dynamic_ratio_roi"), np),
        },
        "legend": {
            "active_support": "cyan=C0 only, magenta=OMS only, white=both",
            "dynamic_difference": "cyan=C0 only, magenta=OMS only, yellow=both",
            "mask_overlay": "red/yellow outline=dynamic; UNKNOWN is not painted",
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[完成] 对比帧={len(records)} 输出={output_dir}")
    print(f"[完成] 面板={panel_dir}")
    print(f"[完成] 统计={csv_path} / {summary_path} / {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

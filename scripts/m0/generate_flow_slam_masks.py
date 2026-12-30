#!/usr/bin/env python3
"""Generate fair dense optical-flow (Farneback) FOE SLAM masks for KAIST."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

from m0_common import read_manifest, read_opencv_scalar

CLASS_UNKNOWN = 0
CLASS_STATIC = 1
CLASS_DYNAMIC = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate timestamped Farneback optical-flow FOE masks matching C0 geometry."
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("camera_motion", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/KAIST.yaml"))
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--min-mag-px", type=float, default=0.5)
    parser.add_argument("--max-abs-yaw-rad", type=float, default=0.005)
    parser.add_argument("--dynamic-threshold", type=float, default=0.50)
    parser.add_argument("--min-translation-m", type=float, default=0.01)
    parser.add_argument("--foe-radius-grid-px", type=float, default=1.5)
    parser.add_argument("--flow-scale", type=float, default=0.5, help="Resize factor before Farneback (0.5=640x280, 1.0=full)")
    parser.add_argument("--progress-every", type=int, default=200)
    return parser.parse_args()


def read_keyed_csv(path: Path, key: str) -> dict[int, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {int(row[key]): row for row in rows}


def load_gray(path: Path, cv2):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise OSError(f"Failed to read image: {path}")
    if raw.ndim == 2:
        color = cv2.cvtColor(raw, cv2.COLOR_BayerRG2RGB)
        return cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)
    if raw.ndim == 3:
        return cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported image shape: {raw.shape}")


def main() -> int:
    args = parse_args()
    import cv2
    import numpy as np

    t0 = time.perf_counter()
    dataset = args.dataset.resolve()
    manifest_rows = read_manifest(args.manifest.resolve())
    motions = read_keyed_csv(args.camera_motion.resolve(), "frame_index")

    source_width = int(round(read_opencv_scalar(args.config, "Camera.width")))
    source_height = int(round(read_opencv_scalar(args.config, "Camera.height")))
    fx = read_opencv_scalar(args.config, "Camera.fx")
    fy = read_opencv_scalar(args.config, "Camera.fy")
    cx = read_opencv_scalar(args.config, "Camera.cx")
    cy = read_opencv_scalar(args.config, "Camera.cy")

    scale = float(args.flow_scale)
    fw = int(round(source_width * scale))
    fh = int(round(source_height * scale))
    fx_f, fy_f = fx * scale, fy * scale
    cx_f, cy_f = cx * scale, cy * scale
    # Match C0's 1.5 px on 80-px grid width
    foe_radius_f = args.foe_radius_grid_px * (fw / 80.0)
    min_mag_f = args.min_mag_px * scale

    grid_x, grid_y = np.meshgrid(
        np.arange(fw, dtype=np.float32),
        np.arange(fh, dtype=np.float32),
    )

    output_dir = args.output_dir.resolve()
    mask_dir = output_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries = []
    status_counts: dict[str, int] = {}
    totals = [0, 0, 0]
    prev_small = None
    flow_time_s = 0.0

    for idx, row in enumerate(manifest_rows):
        frame_index = int(row["frame_index"])
        ts_ns = int(row["camera_timestamp_ns"])
        gray = load_gray(dataset / row["source_image"], cv2)
        small = gray if scale == 1.0 else cv2.resize(gray, (fw, fh), interpolation=cv2.INTER_AREA)

        class_mask = np.full((fh, fw), CLASS_UNKNOWN, dtype=np.uint8)
        m_row = motions.get(frame_index)
        interval_valid = m_row is not None and m_row.get("valid", "0") == "1"

        if frame_index < args.warmup_frames or prev_small is None:
            status = "warmup"
        elif not interval_valid:
            status = "invalid_motion"
        else:
            yaw = float(m_row["delta_yaw_rad"])
            tx = float(m_row["camera_tx_m"])
            ty = float(m_row["camera_ty_m"])
            tz = float(m_row["camera_tz_m"])
            trans_norm = math.sqrt(tx * tx + ty * ty + tz * tz)
            if not math.isfinite(yaw):
                status = "invalid_motion"
            elif abs(yaw) > args.max_abs_yaw_rad:
                status = "rotation_gate"
            elif trans_norm < args.min_translation_m:
                status = "invalid_geometry"
            else:
                status = "ok"
                tf0 = time.perf_counter()
                # Backward flow negated gives current-frame motion x_curr - x_prev
                flow = -cv2.calcOpticalFlowFarneback(
                    small, prev_small, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                flow_time_s += time.perf_counter() - tf0

                dx = (grid_x - cx_f) * tz - fx_f * tx
                dy = (grid_y - cy_f) * tz - fy_f * ty
                norm = np.hypot(dx, dy)
                mag = np.hypot(flow[..., 0], flow[..., 1])
                valid = (mag >= min_mag_f) & (norm > 1e-6)
                if abs(tz) > 1e-9:
                    foe_x = cx_f + fx_f * tx / tz
                    foe_y = cy_f + fy_f * ty / tz
                    valid &= np.hypot(grid_x - foe_x, grid_y - foe_y) >= foe_radius_f
                dot = dx * flow[..., 0] + dy * flow[..., 1]
                cos_diff = np.clip(dot / np.maximum(norm * mag, 1e-12), -1.0, 1.0)
                residual = 1.0 - cos_diff
                class_mask[valid & (residual < args.dynamic_threshold)] = CLASS_STATIC
                class_mask[valid & (residual >= args.dynamic_threshold)] = CLASS_DYNAMIC

        prev_small = small
        status_counts[status] = status_counts.get(status, 0) + 1
        full_mask = (
            class_mask
            if (fw == source_width and fh == source_height)
            else cv2.resize(class_mask, (source_width, source_height), interpolation=cv2.INTER_NEAREST)
        )
        file_name = f"mask_{frame_index:05d}.png"
        if not cv2.imwrite(str(mask_dir / file_name), full_mask):
            raise OSError(f"Failed to write mask: {mask_dir / file_name}")
        counts = np.bincount(full_mask.ravel(), minlength=3)
        for c in range(3):
            totals[c] += int(counts[c])
        total_px = int(counts.sum())
        manifest_entries.append(
            {
                "frame_index": frame_index,
                "camera_timestamp_ns": ts_ns,
                "mask_file": f"masks/{file_name}",
                "valid": 1,
                "unknown_pixels": int(counts[0]),
                "static_pixels": int(counts[1]),
                "dynamic_pixels": int(counts[2]),
                "dynamic_ratio": f"{int(counts[2]) / max(total_px, 1):.12g}",
            }
        )
        if args.progress_every > 0 and (idx + 1) % args.progress_every == 0:
            print(f"[FlowMask] {idx + 1}/{len(manifest_rows)}", flush=True)

    with (output_dir / "mask_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest_entries[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_entries)

    elapsed_s = time.perf_counter() - t0
    meta = {
        "schema": "flow_foe_slam_mask_v1",
        "dataset": str(dataset),
        "frame_count": len(manifest_entries),
        "flow_scale": scale,
        "flow_size_wh": [fw, fh],
        "max_abs_yaw_rad": args.max_abs_yaw_rad,
        "dynamic_threshold": args.dynamic_threshold,
        "min_mag_px": args.min_mag_px,
        "status_counts": status_counts,
        "unknown_ratio": totals[0] / max(sum(totals), 1),
        "static_ratio": totals[1] / max(sum(totals), 1),
        "dynamic_ratio": totals[2] / max(sum(totals), 1),
        "total_elapsed_s": elapsed_s,
        "farneback_compute_s": flow_time_s,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[完成] FlowMask={len(manifest_entries)} dyn={meta['dynamic_ratio']*100:.2f}% "
        f"elapsed={elapsed_s:.1f}s farneback={flow_time_s:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

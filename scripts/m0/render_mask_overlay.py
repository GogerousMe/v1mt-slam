#!/usr/bin/env python3
"""Render an M0 three-state mask directly over the 80x80 V1-MT input."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from m0_common import ensure_output_files_available, read_manifest


CLASS_UNKNOWN = 0
CLASS_STATIC = 1
CLASS_DYNAMIC = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render dynamic-focused overlays and four-view diagnostic panels."
    )
    parser.add_argument("motion_residual", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--render-step", type=int, default=5)
    parser.add_argument("--dynamic-alpha", type=float, default=0.65)
    parser.add_argument("--static-alpha", type=float, default=0.12)
    parser.add_argument("--overlay-size", type=int, default=640)
    parser.add_argument("--panel-cell-size", type=int, default=320)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def blend_class(image, class_mask, class_value, color_bgr, alpha, np):
    selected = class_mask == class_value
    if not selected.any() or alpha <= 0:
        return
    color = np.asarray(color_bgr, dtype=np.float32)
    pixels = image[selected].astype(np.float32)
    image[selected] = np.clip((1.0 - alpha) * pixels + alpha * color, 0, 255).astype(
        np.uint8
    )


def add_title(image, title: str, cv2, np):
    title_height = 28
    canvas = np.zeros((image.shape[0] + title_height, image.shape[1], 3), dtype=np.uint8)
    canvas[title_height:] = image
    cv2.putText(
        canvas,
        title,
        (7, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def main() -> int:
    args = parse_args()
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        print(f"[错误] 缺少NumPy或OpenCV: {error}", file=sys.stderr)
        return 2

    if args.render_step <= 0:
        print("[错误] render-step必须为正整数", file=sys.stderr)
        return 2
    if not 0 <= args.dynamic_alpha <= 1 or not 0 <= args.static_alpha <= 1:
        print("[错误] alpha必须位于[0,1]", file=sys.stderr)
        return 2
    if args.overlay_size < 80 or args.panel_cell_size < 80:
        print("[错误] 输出尺寸不能小于80", file=sys.stderr)
        return 2

    residual_path = args.motion_residual.resolve()
    manifest_path = args.manifest.resolve()
    output_dir = args.output_dir.resolve()
    metadata_path = output_dir / "metadata.json"
    try:
        ensure_output_files_available([metadata_path], args.overwrite)
        manifest = {
            int(row["frame_index"]): row for row in read_manifest(manifest_path)
        }
        with np.load(residual_path) as archive:
            frame_indices = archive["frame_index"]
            class_masks = archive["class_mask"]
            selected_residuals = archive["selected_residual"]
    except (OSError, ValueError, FileExistsError, KeyError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    if class_masks.shape != selected_residuals.shape:
        print("[错误] class_mask与selected_residual尺寸不一致", file=sys.stderr)
        return 2
    if class_masks.shape[0] != frame_indices.size:
        print("[错误] frame_index与Mask数量不一致", file=sys.stderr)
        return 2

    overlay_dir = output_dir / "overlay_dynamic"
    panel_dir = output_dir / "panel"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    panel_dir.mkdir(parents=True, exist_ok=True)
    rendered_count = 0
    missing_images = 0

    for local_index, frame_value in enumerate(frame_indices.tolist()):
        if local_index % args.render_step != 0:
            continue
        frame_index = int(frame_value)
        manifest_row = manifest.get(frame_index)
        if manifest_row is None:
            print(f"[警告] manifest缺少frame_index={frame_index}", file=sys.stderr)
            missing_images += 1
            continue
        image_path = manifest_path.parent / manifest_row["input_file"]
        source = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if source is None:
            print(f"[警告] 无法读取图像: {image_path}", file=sys.stderr)
            missing_images += 1
            continue

        class_mask = class_masks[local_index].astype(np.uint8)
        residual = selected_residuals[local_index].astype(np.float32)
        source_bgr = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)

        overlay = cv2.resize(
            source_bgr,
            (args.overlay_size, args.overlay_size),
            interpolation=cv2.INTER_NEAREST,
        )
        overlay_mask = cv2.resize(
            class_mask,
            (args.overlay_size, args.overlay_size),
            interpolation=cv2.INTER_NEAREST,
        )
        # UNKNOWN intentionally leaves the source untouched.  Static evidence is
        # faint green; dynamic evidence is strong red with a yellow boundary.
        blend_class(
            overlay,
            overlay_mask,
            CLASS_STATIC,
            (0, 210, 0),
            args.static_alpha,
            np,
        )
        blend_class(
            overlay,
            overlay_mask,
            CLASS_DYNAMIC,
            (0, 0, 255),
            args.dynamic_alpha,
            np,
        )
        dynamic_binary = np.where(
            overlay_mask == CLASS_DYNAMIC, 255, 0
        ).astype(np.uint8)
        contours, _ = cv2.findContours(
            dynamic_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)
        cv2.putText(
            overlay,
            f"frame={frame_index} red=DYNAMIC green=STATIC",
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        cell_size = args.panel_cell_size
        original_cell = cv2.resize(
            source_bgr, (cell_size, cell_size), interpolation=cv2.INTER_NEAREST
        )
        residual_u8 = np.clip(np.nan_to_num(residual) / 2.0 * 255.0, 0, 255).astype(
            np.uint8
        )
        residual_cell = cv2.applyColorMap(
            cv2.resize(
                residual_u8,
                (cell_size, cell_size),
                interpolation=cv2.INTER_NEAREST,
            ),
            cv2.COLORMAP_TURBO,
        )
        valid_residual = cv2.resize(
            np.isfinite(residual).astype(np.uint8),
            (cell_size, cell_size),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        residual_cell[~valid_residual] = 0
        mask_cell_values = cv2.resize(
            class_mask,
            (cell_size, cell_size),
            interpolation=cv2.INTER_NEAREST,
        )
        mask_cell = np.zeros((cell_size, cell_size, 3), dtype=np.uint8)
        mask_cell[mask_cell_values == CLASS_UNKNOWN] = (90, 90, 90)
        mask_cell[mask_cell_values == CLASS_STATIC] = (0, 180, 0)
        mask_cell[mask_cell_values == CLASS_DYNAMIC] = (0, 0, 255)
        overlay_cell = cv2.resize(
            overlay, (cell_size, cell_size), interpolation=cv2.INTER_NEAREST
        )
        panel = np.concatenate(
            [
                add_title(original_cell, "V1-MT input", cv2, np),
                add_title(residual_cell, "direction residual 0..2", cv2, np),
                add_title(mask_cell, "three-state mask", cv2, np),
                add_title(overlay_cell, "mask + input", cv2, np),
            ],
            axis=1,
        )
        cv2.putText(
            panel,
            f"frame={frame_index}",
            (panel.shape[1] - 105, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        name = f"frame_{frame_index:05d}.png"
        cv2.imwrite(str(overlay_dir / name), overlay)
        cv2.imwrite(str(panel_dir / name), panel)
        rendered_count += 1

    metadata = {
        "schema": "m0_mask_overlay_v1",
        "motion_residual": str(residual_path),
        "manifest": str(manifest_path),
        "frame_count_in_archive": int(frame_indices.size),
        "render_step": args.render_step,
        "rendered_images": rendered_count,
        "missing_images": missing_images,
        "dynamic_alpha": args.dynamic_alpha,
        "static_alpha": args.static_alpha,
        "colors_bgr": {
            "UNKNOWN_mask_only": [90, 90, 90],
            "STATIC": [0, 180, 0],
            "DYNAMIC": [0, 0, 255],
            "DYNAMIC_boundary": [0, 255, 255],
        },
        "overlay_note": "UNKNOWN does not cover the source image",
    }
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(
        f"[完成] 融合图={rendered_count} 缺失图像={missing_images} 输出={output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

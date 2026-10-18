#!/usr/bin/env python3
"""Audit two dynamic Masks on one identical set of image feature candidates.

For every frame, Shi-Tomasi corners are detected once on the original KAIST
image.  The exact same coordinates are then queried in a baseline Mask (C0)
and a candidate Mask (for example C3.2).  This isolates Mask-classification
impact from changes in KLT history or EKF state.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from m0_common import ensure_output_files_available, read_manifest
from prepare_kaist_v1mt import to_gray_u8
from visualize_dual_branch_fusion import parse_frame_spec


CLASS_UNKNOWN = 0
CLASS_STATIC = 1
CLASS_DYNAMIC = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="KAIST sequence root")
    parser.add_argument("frame_manifest", type=Path)
    parser.add_argument("baseline_mask_manifest", type=Path)
    parser.add_argument("candidate_mask_manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, help="Inclusive; defaults to manifest end")
    parser.add_argument("--max-corners", type=int, default=200)
    parser.add_argument("--quality-level", type=float, default=0.01)
    parser.add_argument("--min-distance", type=float, default=40.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--frames", default="")
    parser.add_argument("--panel-width", type=int, default=480)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_keyed_csv(path: Path) -> dict[int, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or "frame_index" not in rows[0]:
        raise ValueError(f"{path}为空或缺少frame_index")
    keyed: dict[int, dict[str, str]] = {}
    for row in rows:
        frame = int(row["frame_index"])
        if frame in keyed:
            raise ValueError(f"{path}存在重复frame_index={frame}")
        keyed[frame] = row
    return keyed


def select_frames(rows: dict[int, dict[str, object]], top_k: int, explicit: list[int]) -> list[int]:
    if top_k < 0:
        raise ValueError("top-k不能为负数")
    ranked = sorted(
        rows,
        key=lambda frame: (-int(rows[frame]["candidate_added_dynamic"]), frame),
    )
    selected = set(ranked[:top_k])
    selected.update(explicit)
    missing = sorted(selected.difference(rows))
    if missing:
        raise ValueError(f"选择的帧不在处理范围: {missing[:20]}")
    return sorted(selected)


def validate_parameters(args: argparse.Namespace) -> None:
    if args.start_frame < 0:
        raise ValueError("start-frame不能为负数")
    if args.end_frame is not None and args.end_frame < args.start_frame:
        raise ValueError("end-frame不能小于start-frame")
    if args.max_corners <= 0:
        raise ValueError("max-corners必须大于0")
    if not 0.0 < args.quality_level <= 1.0:
        raise ValueError("quality-level必须位于(0,1]")
    if args.min_distance < 0.0:
        raise ValueError("min-distance不能为负数")
    if args.panel_width < 200:
        raise ValueError("panel-width必须不小于200")


def read_mask(manifest_path: Path, row: dict[str, str], image_shape, cv2, np):
    if row.get("valid", "1") != "1":
        return np.zeros(image_shape, dtype=np.uint8)
    path = manifest_path.parent / row["mask_file"]
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"无法读取Mask: {path}")
    if mask.shape != image_shape:
        mask = cv2.resize(
            mask, (image_shape[1], image_shape[0]), interpolation=cv2.INTER_NEAREST
        )
    classes = set(int(value) for value in np.unique(mask))
    if not classes.issubset({CLASS_UNKNOWN, CLASS_STATIC, CLASS_DYNAMIC}):
        raise ValueError(f"Mask含未知类别{sorted(classes)}: {path}")
    return mask


def load_gray(dataset: Path, frame_root: Path, row: dict[str, str], cv2):
    relative = row.get("source_image", "")
    path = dataset / relative if relative else frame_root / row["input_file"]
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"无法读取图像: {path}")
    return to_gray_u8(raw, cv2), path


def detect_candidates(gray, max_corners: int, quality_level: float, min_distance: float, cv2):
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
    )
    if corners is None:
        return []
    return [(float(point[0][0]), float(point[0][1])) for point in corners]


def class_at(mask, x: float, y: float) -> int:
    # Image coordinates are non-negative; +0.5 matches C++ std::lround here.
    px = int(x + 0.5)
    py = int(y + 0.5)
    if px < 0 or px >= mask.shape[1] or py < 0 or py >= mask.shape[0]:
        return CLASS_UNKNOWN
    return int(mask[py, px])


def vertical_band(y: float, height: int) -> str:
    index = min(2, max(0, int(y * 3 / max(height, 1))))
    return ("top", "middle", "bottom")[index]


def draw_points(gray, point_rows, mode: str, cv2):
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for row in point_rows:
        x, y = int(float(row["x"]) + 0.5), int(float(row["y"]) + 0.5)
        baseline = int(row["baseline_class"])
        candidate = int(row["candidate_class"])
        if mode == "input":
            color = (255, 220, 0)
        elif mode == "baseline":
            color = {CLASS_UNKNOWN: (0, 220, 255), CLASS_STATIC: (80, 220, 80), CLASS_DYNAMIC: (40, 40, 255)}[baseline]
        elif candidate == CLASS_DYNAMIC and baseline != CLASS_DYNAMIC:
            color = (255, 0, 255)
        else:
            color = {CLASS_UNKNOWN: (0, 220, 255), CLASS_STATIC: (80, 220, 80), CLASS_DYNAMIC: (40, 40, 255)}[candidate]
        cv2.circle(image, (x, y), 5, color, 2, cv2.LINE_AA)
    return image


def titled(image, title: str, subtitle: str, width: int, cv2, np):
    height = max(1, int(round(image.shape[0] * width / image.shape[1])))
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    header = np.full((58, width, 3), 247, dtype=np.uint8)
    cv2.putText(header, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (35, 35, 35), 1, cv2.LINE_AA)
    cv2.putText(header, subtitle, (12, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (75, 75, 75), 1, cv2.LINE_AA)
    return np.concatenate([header, resized], axis=0)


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
        dataset = args.dataset.resolve()
        frame_manifest_path = args.frame_manifest.resolve()
        baseline_manifest_path = args.baseline_mask_manifest.resolve()
        candidate_manifest_path = args.candidate_mask_manifest.resolve()
        manifest_list = read_manifest(frame_manifest_path)
        manifest = {int(row["frame_index"]): row for row in manifest_list}
        baseline_rows = read_keyed_csv(baseline_manifest_path)
        candidate_rows = read_keyed_csv(candidate_manifest_path)
        end = args.end_frame if args.end_frame is not None else max(manifest)
        requested = list(range(args.start_frame, end + 1))
        missing = [frame for frame in requested if frame not in manifest or frame not in baseline_rows or frame not in candidate_rows]
        if missing:
            raise ValueError(f"输入缺少帧: {missing[:20]}")
        for frame in requested:
            expected = int(manifest[frame]["camera_timestamp_ns"])
            if int(baseline_rows[frame]["camera_timestamp_ns"]) != expected or int(candidate_rows[frame]["camera_timestamp_ns"]) != expected:
                raise ValueError(f"frame={frame}的时间戳不一致")
        explicit = parse_frame_spec(args.frames)
    except (OSError, ValueError, KeyError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    output_dir = args.output_dir.resolve()
    frame_csv = output_dir / "frames.csv"
    feature_csv = output_dir / "features.csv"
    summary_path = output_dir / "summary.json"
    panel_dir = output_dir / "panels"
    try:
        ensure_output_files_available([frame_csv, feature_csv, summary_path], args.overwrite)
    except FileExistsError as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2
    output_dir.mkdir(parents=True, exist_ok=True)
    panel_dir.mkdir(parents=True, exist_ok=True)

    frame_fields = [
        "frame_index", "camera_timestamp_ns", "candidate_features",
        "baseline_dynamic", "candidate_dynamic", "candidate_added_dynamic",
        "added_top", "added_middle", "added_bottom", "source_image",
    ]
    feature_fields = [
        "frame_index", "camera_timestamp_ns", "feature_index", "x", "y",
        "vertical_band", "baseline_class", "candidate_class", "candidate_added_dynamic",
    ]
    frame_records: dict[int, dict[str, object]] = {}
    features_by_frame: dict[int, list[dict[str, object]]] = {}
    totals = {field: 0 for field in frame_fields[2:9]}
    try:
        with feature_csv.open("w", encoding="utf-8", newline="") as feature_stream:
            feature_writer = csv.DictWriter(feature_stream, fieldnames=feature_fields)
            feature_writer.writeheader()
            for number, frame in enumerate(requested, 1):
                row = manifest[frame]
                gray, image_path = load_gray(dataset, frame_manifest_path.parent, row, cv2)
                baseline = read_mask(baseline_manifest_path, baseline_rows[frame], gray.shape, cv2, np)
                candidate = read_mask(candidate_manifest_path, candidate_rows[frame], gray.shape, cv2, np)
                if np.any((baseline == CLASS_DYNAMIC) & (candidate != CLASS_DYNAMIC)):
                    raise ValueError(f"frame={frame}的候选Mask抑制了基线动态区域")
                points = detect_candidates(gray, args.max_corners, args.quality_level, args.min_distance, cv2)
                point_rows: list[dict[str, object]] = []
                baseline_dynamic = 0
                candidate_dynamic = 0
                added_counts = {"top": 0, "middle": 0, "bottom": 0}
                for feature_index, (x, y) in enumerate(points):
                    baseline_class = class_at(baseline, x, y)
                    candidate_class = class_at(candidate, x, y)
                    added = candidate_class == CLASS_DYNAMIC and baseline_class != CLASS_DYNAMIC
                    band = vertical_band(y, gray.shape[0])
                    baseline_dynamic += baseline_class == CLASS_DYNAMIC
                    candidate_dynamic += candidate_class == CLASS_DYNAMIC
                    if added:
                        added_counts[band] += 1
                    point_row = {
                        "frame_index": frame,
                        "camera_timestamp_ns": row["camera_timestamp_ns"],
                        "feature_index": feature_index,
                        "x": f"{x:.6f}", "y": f"{y:.6f}",
                        "vertical_band": band,
                        "baseline_class": baseline_class,
                        "candidate_class": candidate_class,
                        "candidate_added_dynamic": int(added),
                    }
                    point_rows.append(point_row)
                    feature_writer.writerow(point_row)
                record = {
                    "frame_index": frame,
                    "camera_timestamp_ns": row["camera_timestamp_ns"],
                    "candidate_features": len(points),
                    "baseline_dynamic": baseline_dynamic,
                    "candidate_dynamic": candidate_dynamic,
                    "candidate_added_dynamic": candidate_dynamic - baseline_dynamic,
                    "added_top": added_counts["top"],
                    "added_middle": added_counts["middle"],
                    "added_bottom": added_counts["bottom"],
                    "source_image": str(image_path),
                }
                frame_records[frame] = record
                features_by_frame[frame] = point_rows
                for field in totals:
                    totals[field] += int(record[field])
                if args.progress_every > 0 and number % args.progress_every == 0:
                    print(f"[进度] {number}/{len(requested)}")
    except (OSError, ValueError, KeyError) as error:
        print(f"[错误] 特征审计失败: {error}", file=sys.stderr)
        return 2

    with frame_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=frame_fields)
        writer.writeheader()
        writer.writerows(frame_records[frame] for frame in requested)

    try:
        selected = select_frames(frame_records, args.top_k, explicit)
        for frame in selected:
            gray, _ = load_gray(dataset, frame_manifest_path.parent, manifest[frame], cv2)
            points = features_by_frame[frame]
            added = int(frame_records[frame]["candidate_added_dynamic"])
            cells = [
                titled(draw_points(gray, points, "input", cv2), "Same feature candidates", f"frame {frame}, points {len(points)}", args.panel_width, cv2, np),
                titled(draw_points(gray, points, "baseline", cv2), "C0 classification", f"dynamic feature hits {frame_records[frame]['baseline_dynamic']}", args.panel_width, cv2, np),
                titled(draw_points(gray, points, "candidate", cv2), "C3.2 classification", f"magenta=new dynamic {added}", args.panel_width, cv2, np),
            ]
            panel = np.concatenate(cells, axis=1)
            if not cv2.imwrite(str(panel_dir / f"frame_{frame:05d}.png"), panel):
                raise OSError(f"无法写入frame={frame}面板")
    except (OSError, ValueError) as error:
        print(f"[错误] 可视化失败: {error}", file=sys.stderr)
        return 2

    total_features = totals["candidate_features"]
    added_features = totals["candidate_added_dynamic"]
    summary = {
        "schema": "mask_feature_impact_audit_v1",
        "dataset": str(dataset),
        "frame_manifest": str(frame_manifest_path),
        "baseline_mask_manifest": str(baseline_manifest_path),
        "candidate_mask_manifest": str(candidate_manifest_path),
        "start_frame": requested[0],
        "end_frame_inclusive": requested[-1],
        "frame_count": len(requested),
        "detector": {
            "type": "cv2.goodFeaturesToTrack",
            "max_corners": args.max_corners,
            "quality_level": args.quality_level,
            "min_distance": args.min_distance,
            "independent_per_frame": True,
        },
        "totals": totals,
        "ratios": {
            "baseline_dynamic_per_candidate": totals["baseline_dynamic"] / max(total_features, 1),
            "candidate_dynamic_per_candidate": totals["candidate_dynamic"] / max(total_features, 1),
            "added_dynamic_per_candidate": added_features / max(total_features, 1),
            "frames_with_added_dynamic": sum(int(frame_records[frame]["candidate_added_dynamic"]) > 0 for frame in requested) / len(requested),
        },
        "selected_frames": selected,
        "legend": {
            "green": "STATIC feature",
            "yellow": "UNKNOWN feature",
            "red": "already DYNAMIC in the displayed Mask",
            "magenta": "C3.2-added DYNAMIC relative to C0",
        },
        "limitation": "Per-frame Shi-Tomasi candidates isolate Mask impact but do not reproduce stateful KLT history or EKF feedback.",
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[完成] 帧={len(requested)} 候选特征={total_features} C0动态命中={totals['baseline_dynamic']} C3.2动态命中={totals['candidate_dynamic']} 新增删除={added_features}")
    print(f"[完成] 输出={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

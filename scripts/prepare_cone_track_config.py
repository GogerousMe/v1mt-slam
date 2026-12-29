#!/usr/bin/env python3
"""Create a KAIST SLAM config with dynamic Mask + track-level confirmation."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def yaml_string(path: Path) -> str:
    return '"{}"'.format(str(path.resolve()).replace("\\", "/").replace('"', '\\"'))


def set_scalar(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"^(\s*{re.escape(key)}\s*:\s*).*$", re.MULTILINE)
    updated, count = pattern.subn(lambda match: match.group(1) + value, text)
    if count > 1:
        raise ValueError(f"配置字段 {key} 应至多出现一次，实际出现 {count} 次")
    if count == 1:
        return updated
    suffix = "" if text.endswith("\n") else "\n"
    return text + suffix + f"{key}: {value}\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_config", type=Path)
    parser.add_argument("mask_manifest", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--track-protect-min-age", type=int, default=3)
    parser.add_argument("--track-confirm-min-hits", type=int, default=2)
    parser.add_argument("--enable-feature-trace", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.track_protect_min_age < 0 or args.track_confirm_min_hits <= 0:
        print("[错误] 轨迹保护参数无效", file=sys.stderr)
        return 2
    for path in (args.base_config, args.mask_manifest):
        if not path.is_file():
            print(f"[错误] 输入文件不存在: {path}", file=sys.stderr)
            return 2

    run_dir = args.run_dir.resolve()
    config_path = run_dir / "config.yaml"
    meta_path = run_dir / "run_config.json"
    if not args.overwrite and (config_path.exists() or meta_path.exists()):
        print("[错误] 输出已存在；请使用新 run 目录或 --overwrite", file=sys.stderr)
        return 2

    frontend_csv = run_dir / "frontend_stats.csv"
    feature_trace_csv = run_dir / "feature_trace.csv"
    text = args.base_config.read_text(encoding="utf-8")
    replacements = {
        "sys_config.enable_visual_update": "1",
        "sys_config.enable_plane_update": "1",
        "sys_config.enable_dynamic_mask": "1",
        "dynamic_mask.manifest": yaml_string(args.mask_manifest),
        "dynamic_mask.reference_manifest": '""',
        "dynamic_mask.supplement_policy": '"all"',
        "dynamic_mask.track_protect_min_age": str(args.track_protect_min_age),
        "dynamic_mask.track_confirm_min_hits": str(args.track_confirm_min_hits),
        "diagnostics.enable_frontend_csv": "1",
        "diagnostics.frontend_csv": yaml_string(frontend_csv),
        "diagnostics.enable_feature_trace_csv": "1" if args.enable_feature_trace else "0",
        "diagnostics.feature_trace_csv": yaml_string(feature_trace_csv),
    }
    for key, value in replacements.items():
        text = set_scalar(text, key, value)

    run_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(text, encoding="utf-8")
    meta = {
        "schema": "cone_track_filtered_config_v1",
        "base_config": str(args.base_config.resolve()),
        "mask_manifest": str(args.mask_manifest.resolve()),
        "track_protect_min_age": args.track_protect_min_age,
        "track_confirm_min_hits": args.track_confirm_min_hits,
        "frontend_csv": str(frontend_csv),
        "feature_trace_csv": str(feature_trace_csv) if args.enable_feature_trace else "",
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[完成] 配置={config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

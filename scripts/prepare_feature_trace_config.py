#!/usr/bin/env python3
"""Create a read-only KLT feature-trace config from a completed C3.2 config."""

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
        raise ValueError(f"配置字段{key}应至多出现1次，实际{count}次")
    if count == 1:
        return updated
    suffix = "" if text.endswith("\n") else "\n"
    return text + suffix + f"{key}: {value}\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_config", type=Path)
    parser.add_argument("candidate_mask_manifest", type=Path)
    parser.add_argument("reference_mask_manifest", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--source-image-limit", type=int, default=9580)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.source_image_limit <= 0:
        print("[错误] source-image-limit必须为正数", file=sys.stderr)
        return 2
    missing = [str(path) for path in (
        args.base_config, args.candidate_mask_manifest, args.reference_mask_manifest
    ) if not path.is_file()]
    if missing:
        print("[错误] 输入不存在:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 2
    run_dir = args.run_dir.resolve()
    config_path = run_dir / "config.yaml"
    metadata_path = run_dir / "run_config.json"
    if not args.overwrite and (config_path.exists() or metadata_path.exists()):
        print("[错误] 输出已存在；请使用--overwrite或新目录", file=sys.stderr)
        return 2
    try:
        text = args.base_config.read_text(encoding="utf-8")
        frontend_csv = run_dir / "frontend_stats.csv"
        feature_trace_csv = run_dir / "feature_trace.csv"
        replacements = {
            "sys_config.enable_dynamic_mask": "1",
            "dynamic_mask.manifest": yaml_string(args.candidate_mask_manifest),
            "diagnostics.enable_frontend_csv": "1",
            "diagnostics.frontend_csv": yaml_string(frontend_csv),
            "diagnostics.enable_feature_trace_csv": "1",
            "diagnostics.feature_trace_csv": yaml_string(feature_trace_csv),
            "diagnostics.reference_mask_manifest": yaml_string(
                args.reference_mask_manifest
            ),
        }
        for key, value in replacements.items():
            text = set_scalar(text, key, value)
        run_dir.mkdir(parents=True, exist_ok=True)
        config_path.write_text(text, encoding="utf-8")
        metadata = {
            "schema": "klt_feature_trace_config_v1",
            "base_config": str(args.base_config.resolve()),
            "candidate_mask_manifest": str(args.candidate_mask_manifest.resolve()),
            "reference_mask_manifest": str(args.reference_mask_manifest.resolve()),
            "frontend_csv": str(frontend_csv),
            "feature_trace_csv": str(feature_trace_csv),
            "source_image_limit": args.source_image_limit,
            "expected_visual_rows": max(args.source_image_limit - 2, 0),
            "invariant": "reference Mask is diagnostics-only and cannot change filtering",
        }
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError) as error:
        print(f"[错误] 无法生成配置: {error}", file=sys.stderr)
        return 2
    print(f"[完成] 配置={config_path}")
    print(f"[完成] 特征日志={feature_trace_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

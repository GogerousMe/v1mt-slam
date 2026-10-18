#!/usr/bin/env python3
"""Create a C3.3 config that confirms C3 supplements on a real KLT history track."""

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


def build_config(
    base_text: str,
    candidate_manifest: Path,
    reference_manifest: Path,
    frontend_csv: Path,
    feature_trace_csv: Path,
) -> str:
    replacements = {
        "sys_config.enable_dynamic_mask": "1",
        "dynamic_mask.manifest": yaml_string(candidate_manifest),
        "dynamic_mask.reference_manifest": yaml_string(reference_manifest),
        "dynamic_mask.supplement_policy": '"history_confirmed"',
        "diagnostics.enable_frontend_csv": "1",
        "diagnostics.frontend_csv": yaml_string(frontend_csv),
        "diagnostics.enable_feature_trace_csv": "1",
        "diagnostics.feature_trace_csv": yaml_string(feature_trace_csv),
        "diagnostics.reference_mask_manifest": yaml_string(reference_manifest),
    }
    text = base_text
    for key, value in replacements.items():
        text = set_scalar(text, key, value)
    return text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_config", type=Path)
    parser.add_argument("candidate_mask_manifest", type=Path)
    parser.add_argument("reference_mask_manifest", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--source-image-limit", type=int, default=1000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.source_image_limit <= 0:
        print("[错误] source-image-limit 必须为正整数", file=sys.stderr)
        return 2
    inputs = (
        args.base_config,
        args.candidate_mask_manifest,
        args.reference_mask_manifest,
    )
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        print("[错误] 输入文件不存在:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 2

    run_dir = args.run_dir.resolve()
    config_path = run_dir / "config.yaml"
    metadata_path = run_dir / "run_config.json"
    if not args.overwrite and (config_path.exists() or metadata_path.exists()):
        print("[错误] 输出已存在；请使用新 run 目录，或明确使用 --overwrite", file=sys.stderr)
        return 2

    try:
        candidate_manifest = args.candidate_mask_manifest.resolve()
        reference_manifest = args.reference_mask_manifest.resolve()
        frontend_csv = run_dir / "frontend_stats.csv"
        feature_trace_csv = run_dir / "feature_trace.csv"
        base_text = args.base_config.read_text(encoding="utf-8")
        config_text = build_config(
            base_text,
            candidate_manifest,
            reference_manifest,
            frontend_csv,
            feature_trace_csv,
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        config_path.write_text(config_text, encoding="utf-8")
        metadata = {
            "schema": "track_confirmed_supplement_config_v1",
            "method": "C3.3",
            "base_config": str(args.base_config.resolve()),
            "candidate_mask_manifest": str(candidate_manifest),
            "reference_mask_manifest": str(reference_manifest),
            "supplement_policy": "history_confirmed",
            "frontend_csv": str(frontend_csv),
            "feature_trace_csv": str(feature_trace_csv),
            "source_image_limit": args.source_image_limit,
            "expected_visual_rows": max(args.source_image_limit - 2, 0),
            "policy": {
                "c0_dynamic": "discard immediately",
                "c3_added_from_unknown_new": "keep for one observation",
                "c3_added_from_unknown_history": "discard",
                "c3_added_from_static": "keep; invariant conflict",
                "reference_missing": "fail open for the whole frame",
            },
        }
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError) as error:
        print(f"[错误] 无法生成配置: {error}", file=sys.stderr)
        return 2

    print(f"[完成] C3.3 配置={config_path}")
    print(f"[完成] 前端统计={frontend_csv}")
    print(f"[完成] 逐点日志={feature_trace_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

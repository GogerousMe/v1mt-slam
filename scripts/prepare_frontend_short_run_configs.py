#!/usr/bin/env python3
"""Create reproducible C0/C3.2 config snapshots for aligned short frontend runs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_config", type=Path)
    parser.add_argument("baseline_mask_manifest", type=Path)
    parser.add_argument("candidate_mask_manifest", type=Path)
    parser.add_argument("baseline_run_dir", type=Path)
    parser.add_argument("candidate_run_dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def yaml_string(value: Path) -> str:
    return '"{}"'.format(str(value.resolve()).replace("\\", "/").replace('"', '\\"'))


def replace_scalar(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"^(\s*{re.escape(key)}\s*:\s*).*$", re.MULTILINE)
    updated, count = pattern.subn(lambda match: match.group(1) + value, text)
    if count != 1:
        raise ValueError(f"配置字段{key}应出现1次，实际{count}次")
    return updated


def build_config(base_text: str, manifest: Path, frontend_csv: Path) -> str:
    text = replace_scalar(base_text, "sys_config.enable_dynamic_mask", "1")
    text = replace_scalar(text, "dynamic_mask.manifest", yaml_string(manifest))
    text = replace_scalar(text, "diagnostics.enable_frontend_csv", "1")
    text = replace_scalar(text, "diagnostics.frontend_csv", yaml_string(frontend_csv))
    return text


def main() -> int:
    args = parse_args()
    inputs = [args.base_config, args.baseline_mask_manifest, args.candidate_mask_manifest]
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        print("[错误] 输入不存在:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 2
    runs = [
        ("baseline_c0", args.baseline_mask_manifest, args.baseline_run_dir),
        ("candidate_c3_2", args.candidate_mask_manifest, args.candidate_run_dir),
    ]
    outputs = []
    for _, _, run_dir in runs:
        outputs.extend([run_dir / "config.yaml", run_dir / "run_config.json"])
    if not args.overwrite and any(path.exists() for path in outputs):
        print("[错误] 输出已存在；请使用--overwrite或新目录", file=sys.stderr)
        return 2
    try:
        base_text = args.base_config.read_text(encoding="utf-8")
        for label, manifest, run_dir in runs:
            run_dir = run_dir.resolve()
            run_dir.mkdir(parents=True, exist_ok=True)
            frontend_csv = run_dir / "frontend_stats.csv"
            config_path = run_dir / "config.yaml"
            config_path.write_text(
                build_config(base_text, manifest.resolve(), frontend_csv), encoding="utf-8"
            )
            metadata = {
                "schema": "frontend_short_run_config_v1",
                "label": label,
                "base_config": str(args.base_config.resolve()),
                "mask_manifest": str(manifest.resolve()),
                "frontend_csv": str(frontend_csv),
                "source_image_limit": 1000,
                "expected_frontend_rows": 998,
                "note": (
                    "With the current KAIST synchronization and visual initialization path, "
                    "1000 successfully loaded source images emit 998 visual-update rows."
                ),
            }
            (run_dir / "run_config.json").write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(f"[完成] {label}: {config_path}")
    except (OSError, ValueError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Validate experiments/registry.csv and referenced legacy/new run directories."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


REQUIRED_COLUMNS = [
    "run_id",
    "method_id",
    "pipeline_stage",
    "status",
    "parent_run_id",
    "dataset",
    "sequence",
    "variant",
    "evaluator",
    "ate_rmse_m",
    "yaw_rmse_deg",
    "adjacent_rpe_rmse_m",
    "rpe_1s_m",
    "rpe_10m_m",
    "mt_active_ratio",
    "mask_unknown_ratio",
    "mask_dynamic_ratio",
    "dynamic_features_removed",
    "artifact_completeness",
    "run_directory",
    "conclusion",
]

ALLOWED_STATUS = {
    "planned",
    "running",
    "completed",
    "failed",
    "invalid",
    "superseded",
}

ALLOWED_COMPLETENESS = {"complete", "partial", "incomplete"}

NUMERIC_COLUMNS = {
    "ate_rmse_m",
    "yaw_rmse_deg",
    "adjacent_rpe_rmse_m",
    "rpe_1s_m",
    "rpe_10m_m",
    "mt_active_ratio",
    "mask_unknown_ratio",
    "mask_dynamic_ratio",
    "dynamic_features_removed",
}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "registry",
        type=Path,
        nargs="?",
        default=root / "experiments" / "registry.csv",
    )
    parser.add_argument(
        "--experiments-root",
        type=Path,
        default=root / "experiments",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    registry = args.registry.resolve()
    experiments_root = args.experiments_root.resolve()
    errors: list[str] = []
    warnings: list[str] = []

    if not registry.is_file():
        print(f"[错误] registry不存在: {registry}", file=sys.stderr)
        return 2

    with registry.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != REQUIRED_COLUMNS:
            errors.append(
                "registry列不符合规范:\n"
                f"  expected={REQUIRED_COLUMNS}\n"
                f"  actual={reader.fieldnames}"
            )
        rows = list(reader)

    seen: set[str] = set()
    known_ids = {row.get("run_id", "").strip() for row in rows}
    for line_number, row in enumerate(rows, start=2):
        run_id = row.get("run_id", "").strip()
        prefix = f"line {line_number} run_id={run_id or '<empty>'}"
        if not run_id:
            errors.append(f"{prefix}: run_id为空")
        elif run_id in seen:
            errors.append(f"{prefix}: run_id重复")
        seen.add(run_id)

        for field in ("method_id", "pipeline_stage", "status", "dataset", "sequence", "variant"):
            if not row.get(field, "").strip():
                errors.append(f"{prefix}: {field}为空")

        status = row.get("status", "").strip()
        if status not in ALLOWED_STATUS:
            errors.append(f"{prefix}: 非法status={status}")
        completeness = row.get("artifact_completeness", "").strip()
        if completeness not in ALLOWED_COMPLETENESS:
            errors.append(f"{prefix}: 非法artifact_completeness={completeness}")

        parent = row.get("parent_run_id", "").strip()
        if parent and parent not in known_ids:
            warnings.append(f"{prefix}: parent_run_id未登记: {parent}")

        for field in NUMERIC_COLUMNS:
            value = row.get(field, "").strip()
            if not value:
                continue
            try:
                float(value)
            except ValueError:
                errors.append(f"{prefix}: {field}不是数值: {value}")

        relative_directory = row.get("run_directory", "").strip()
        if not relative_directory:
            errors.append(f"{prefix}: run_directory为空")
        elif not (experiments_root / relative_directory).is_dir():
            errors.append(f"{prefix}: run_directory不存在: {relative_directory}")

        if status in {"completed", "failed", "invalid", "superseded"} and not row.get(
            "conclusion", ""
        ).strip():
            errors.append(f"{prefix}: 结束状态必须填写conclusion")

    for warning in warnings:
        print(f"[警告] {warning}")
    for error in errors:
        print(f"[错误] {error}", file=sys.stderr)
    print(
        f"[检查] runs={len(rows)} errors={len(errors)} warnings={len(warnings)} "
        f"registry={registry}"
    )
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

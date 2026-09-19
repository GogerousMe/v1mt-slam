#!/usr/bin/env python3
"""Shared helpers for the offline M0 tools."""

from __future__ import annotations

import bisect
import csv
import re
from pathlib import Path
from typing import Iterable, Sequence


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"frame_index", "input_file", "camera_timestamp_ns"}
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"Manifest misses columns {sorted(missing)}: {path}")
    return rows


def read_numeric_csv(
    path: Path, value_columns: Sequence[int], min_columns: int
) -> tuple[list[int], list[list[float]], int]:
    """Read timestamped numeric CSV data, skipping its textual header."""
    records: list[tuple[int, list[float]]] = []
    skipped = 0
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as stream:
        for row in csv.reader(stream):
            if len(row) < min_columns:
                skipped += 1
                continue
            try:
                timestamp_ns = int(row[0].strip())
                values = [float(row[index]) for index in value_columns]
            except (ValueError, IndexError):
                skipped += 1
                continue
            records.append((timestamp_ns, values))

    if not records:
        raise ValueError(f"No numeric records found in {path}")

    records.sort(key=lambda item: item[0])
    deduplicated: list[tuple[int, list[float]]] = []
    for record in records:
        if deduplicated and record[0] == deduplicated[-1][0]:
            deduplicated[-1] = record
        else:
            deduplicated.append(record)

    timestamps = [record[0] for record in deduplicated]
    columns = [
        [record[1][column_index] for record in deduplicated]
        for column_index in range(len(value_columns))
    ]
    return timestamps, columns, skipped


def interpolate_scalar(
    timestamps_ns: Sequence[int], values: Sequence[float], query_ns: int
) -> float | None:
    if query_ns < timestamps_ns[0] or query_ns > timestamps_ns[-1]:
        return None
    index = bisect.bisect_left(timestamps_ns, query_ns)
    if index < len(timestamps_ns) and timestamps_ns[index] == query_ns:
        return float(values[index])
    if index == 0 or index == len(timestamps_ns):
        return None
    t0 = timestamps_ns[index - 1]
    t1 = timestamps_ns[index]
    ratio = (query_ns - t0) / float(t1 - t0)
    return float(values[index - 1] + ratio * (values[index] - values[index - 1]))


def cumulative_trapezoid(
    timestamps_ns: Sequence[int], values: Sequence[float]
) -> list[float]:
    if len(timestamps_ns) != len(values):
        raise ValueError("Timestamp and value lengths differ")
    cumulative = [0.0]
    for index in range(1, len(timestamps_ns)):
        dt_s = (timestamps_ns[index] - timestamps_ns[index - 1]) * 1e-9
        cumulative.append(
            cumulative[-1] + 0.5 * (values[index - 1] + values[index]) * dt_s
        )
    return cumulative


def read_opencv_scalar(path: Path, key: str) -> float:
    text = path.read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(
        rf"^\s*{re.escape(key)}\s*:\s*([-+0-9.eE]+)\s*(?:#.*)?$", re.MULTILINE
    )
    match = pattern.search(text)
    if not match:
        raise ValueError(f"Cannot find scalar '{key}' in {path}")
    return float(match.group(1))


def read_opencv_matrix(path: Path, key: str) -> list[list[float]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(
        rf"{re.escape(key)}\s*:\s*!!opencv-matrix\s*"
        rf"rows\s*:\s*(\d+)\s*cols\s*:\s*(\d+).*?"
        rf"data\s*:\s*\[([^\]]+)\]",
        re.DOTALL,
    )
    match = pattern.search(text)
    if not match:
        raise ValueError(f"Cannot find OpenCV matrix '{key}' in {path}")
    rows = int(match.group(1))
    cols = int(match.group(2))
    values = [float(value) for value in match.group(3).replace("\n", " ").split(",")]
    if len(values) != rows * cols:
        raise ValueError(
            f"Matrix '{key}' expects {rows * cols} values, found {len(values)}"
        )
    return [values[row * cols : (row + 1) * cols] for row in range(rows)]


def ensure_output_files_available(paths: Iterable[Path], overwrite: bool) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing and not overwrite:
        joined = "\n  ".join(existing)
        raise FileExistsError(
            "Output files already exist. Use --overwrite or a new directory:\n  " + joined
        )

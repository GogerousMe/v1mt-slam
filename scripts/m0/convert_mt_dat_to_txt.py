#!/usr/bin/env python3
"""Convert a CARLsim MT1CDS spike .dat file to the M0 dense TXT format.

The input parser intentionally follows scripts/test_spk_mt1cds.py:
CARLsim stores (time_ms, neuron_id) int32 pairs after a 20-byte header.
The output is one row per 50-ms bin, with 8*80*80 values in
direction-major, y-major, x-major order, which is the layout consumed by
index_mt_spikes.py and generate_full_slam_masks.py.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FILE_SIGNATURE = 206_661_989


@dataclass(frozen=True)
class SpikeHeader:
    endian: str
    version: float
    grid3d: tuple[int, int, int]
    header_bytes: int
    sim_dur_ms: int


def detect_endian(sig_bytes: bytes) -> str:
    if struct.unpack("<i", sig_bytes)[0] == FILE_SIGNATURE:
        return "<"
    if struct.unpack(">i", sig_bytes)[0] == FILE_SIGNATURE:
        return ">"
    raise ValueError("unknown CARLsim spike file signature")


def read_header(path: Path) -> SpikeHeader:
    # This is intentionally equivalent to the parser in test_spk_mt1cds.py,
    # but kept self-contained so the converter works when that test script is
    # not present on the server.
    with path.open("rb") as stream:
        first = stream.read(1)
        stream.seek(0, os.SEEK_SET)
        if first == b"#":
            raise ValueError("text spike files are not accepted; expected binary .dat")
        endian = detect_endian(stream.read(4))
        version = struct.unpack(endian + "f", stream.read(4))[0]
        grid3d = struct.unpack(endian + "3i", stream.read(12))
        header_bytes = stream.tell()
        if any(value <= 0 for value in grid3d):
            raise ValueError(f"invalid Grid3D in header: {grid3d}")
        stream.seek(-8, os.SEEK_END)
        sim_dur_ms = struct.unpack(endian + "i", stream.read(4))[0]
        if sim_dur_ms <= 0:
            raise ValueError(f"invalid simulation duration: {sim_dur_ms}")
    return SpikeHeader(endian, float(version), tuple(map(int, grid3d)), int(header_bytes), int(sim_dur_ms))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spike_dat", type=Path)
    parser.add_argument("output_txt", type=Path)
    parser.add_argument("--bin-ms", type=int, default=50)
    parser.add_argument("--frames", type=int, default=None,
                        help="Output rows; defaults to ceil(simDurMs/bin-ms).")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def write_row(stream, counts_xyz: np.ndarray) -> None:
    # test_spk_mt1cds.py visualizes (x,y,z) using Fortran order.  M0 expects
    # response.reshape(8, 80, 80), i.e. (direction,y,x).
    x, y, z = counts_xyz.shape
    response_zyx = counts_xyz.transpose(2, 1, 0)
    stream.write(" ".join(str(int(value)) for value in response_zyx.reshape(-1)))
    stream.write("\n")


def main() -> int:
    args = parse_args()
    if args.bin_ms <= 0:
        raise SystemExit("--bin-ms must be > 0")
    if not args.spike_dat.is_file():
        raise SystemExit(f"input does not exist: {args.spike_dat}")
    if args.output_txt.exists() and not args.overwrite:
        raise SystemExit(f"output exists; pass --overwrite: {args.output_txt}")

    header = read_header(args.spike_dat)
    if header.endian == "text":
        raise SystemExit("expected a binary CARLsim .dat file, got text")
    x, y, z = header.grid3d
    if (x, y, z) != (80, 80, 8):
        raise SystemExit(f"expected Grid3D=(80,80,8), got {header.grid3d}")
    if header.sim_dur_ms <= 0:
        raise SystemExit("CARLsim simulation duration is missing")
    frames = args.frames or int(math.ceil(header.sim_dur_ms / args.bin_ms))
    if frames <= 0:
        raise SystemExit("frame count must be positive")

    args.output_txt.parent.mkdir(parents=True, exist_ok=True)
    zero = np.zeros((x, y, z), dtype=np.int32)
    current_frame = 0
    current_counts = np.zeros_like(zero)
    previous_time = -1
    pair_dtype = np.dtype(header.endian + "i4")

    with args.spike_dat.open("rb") as source, args.output_txt.open("w", encoding="ascii", newline="\n") as target:
        source.seek(header.header_bytes)
        while True:
            block = np.fromfile(source, dtype=pair_dtype, count=2_000_000)
            if block.size == 0:
                break
            if block.size % 2:
                raise SystemExit("corrupt .dat: odd number of int32 values")
            times = block[0::2].astype(np.int64, copy=False)
            nids = block[1::2].astype(np.int64, copy=False)
            if times.size and int(times[0]) < previous_time:
                raise SystemExit("spike times are not sorted; streaming conversion is unsafe")
            if times.size:
                previous_time = int(times[-1])
            bins = times // args.bin_ms
            for frame in np.unique(bins):
                frame = int(frame)
                if frame < 0:
                    continue
                if frame >= frames:
                    continue
                if frame < current_frame:
                    raise SystemExit("spike bins moved backwards")
                while current_frame < frame:
                    write_row(target, current_counts)
                    current_counts = np.zeros_like(zero)
                    current_frame += 1
                selected = nids[bins == frame]
                if selected.size:
                    if int(selected.min()) < 0 or int(selected.max()) >= x * y * z:
                        raise SystemExit("neuron id is outside Grid3D range")
                    current_counts += np.bincount(selected, minlength=x * y * z).reshape(
                        (x, y, z), order="F"
                    )

        while current_frame < frames:
            write_row(target, current_counts)
            current_counts = np.zeros_like(zero)
            current_frame += 1

    print(f"[完成] {args.spike_dat} -> {args.output_txt}")
    print(f"[完成] Grid3D=({x},{y},{z}) bin_ms={args.bin_ms} frames={frames}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

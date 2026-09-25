"""
Quick test/visualization for V1MT MT1CDS spike output.

Default input:
  ../artifacts/legacy/unscoped_v1mt/spk_MT1CDS.dat

Examples:
  python test_spk_mt1cds.py
  python test_spk_mt1cds.py --frame 10 --bin 50 --show
  python test_spk_mt1cds.py --animate --fps 10
  python scripts/test_spk_mt1cds.py --spike-file artifacts/legacy/unscoped_v1mt/spk_MT1CDS.dat --animate
"""

from __future__ import annotations

import argparse
import math
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


FILE_SIGNATURE = 206_661_989


@dataclass(frozen=True)
class SpikeHeader:
    endian: str  # "<", ">", or "text"
    version: float
    grid3d: tuple[int, int, int]
    header_bytes: int
    sim_dur_ms: int

    @property
    def num_neurons(self) -> int:
        x, y, z = self.grid3d
        return int(x * y * z)

    def num_frames(self, bin_ms: int) -> int:
        if self.sim_dur_ms <= 0:
            return 1
        return int(math.ceil(self.sim_dur_ms / float(bin_ms)))


def default_spike_file() -> Path:
    return Path(__file__).resolve().parents[1] / "results" / "spk_MT1CDS.dat"


def default_output_file(frame: int) -> Path:
    return Path(__file__).resolve().parents[1] / "results" / f"spk_MT1CDS_frame{frame:03d}.png"


def detect_endian(sig_bytes: bytes) -> str:
    if len(sig_bytes) != 4:
        raise ValueError("File too small: missing signature")
    if struct.unpack("<i", sig_bytes)[0] == FILE_SIGNATURE:
        return "<"
    if struct.unpack(">i", sig_bytes)[0] == FILE_SIGNATURE:
        return ">"
    raise ValueError("Unknown CARLsim spike file signature")


def read_header(path: Path) -> SpikeHeader:
    with path.open("rb") as f:
        first = f.read(1)
        f.seek(0, os.SEEK_SET)
        if first == b"#":
            return read_text_header(f)

        endian = detect_endian(f.read(4))
        version = struct.unpack(endian + "f", f.read(4))[0]
        grid3d = struct.unpack(endian + "3i", f.read(12))
        header_bytes = f.tell()
        if any(v <= 0 for v in grid3d):
            raise ValueError(f"Invalid Grid3D in header: {grid3d}")

        f.seek(-8, os.SEEK_END)
        sim_dur_ms = struct.unpack(endian + "i", f.read(4))[0]
        if sim_dur_ms <= 0:
            raise ValueError(f"Invalid simulation duration: {sim_dur_ms}")

    return SpikeHeader(
        endian=endian,
        version=float(version),
        grid3d=(int(grid3d[0]), int(grid3d[1]), int(grid3d[2])),
        header_bytes=int(header_bytes),
        sim_dur_ms=int(sim_dur_ms),
    )


def read_text_header(f) -> SpikeHeader:
    version = 0.0
    grid3d: tuple[int, int, int] | None = None

    while True:
        line = f.readline()
        if line == b"" or line in (b"\n", b"\r\n"):
            break
        text = line.decode("utf-8", errors="replace").strip()
        if text.startswith("# Version:"):
            version = float(text.split(":", 1)[1].strip())
        elif text.startswith("# Grid Dimensions:"):
            nums = [int(x) for x in re.findall(r"\d+", text)]
            if len(nums) >= 3:
                grid3d = (nums[0], nums[1], nums[2])

    if grid3d is None:
        raise ValueError("Text spike file header does not contain Grid Dimensions")

    return SpikeHeader(
        endian="text",
        version=version,
        grid3d=grid3d,
        header_bytes=int(f.tell()),
        sim_dur_ms=-1,
    )


def counts_to_heatmap(counts: np.ndarray, grid3d: tuple[int, int, int]) -> np.ndarray:
    x, y, z = grid3d
    cube_xyz = counts.reshape((x, y, z), order="F")
    cube_yxz = np.transpose(cube_xyz, (1, 0, 2))
    return np.concatenate([cube_yxz[:, :, zi] for zi in range(z)], axis=1)


def build_binned_counts(path: Path, header: SpikeHeader, bin_ms: int, frames: int) -> np.ndarray:
    counts = np.zeros((frames, header.num_neurons), dtype=np.int32)

    if header.endian == "text":
        with path.open("r", encoding="utf-8", errors="replace") as f:
            f.seek(header.header_bytes, os.SEEK_SET)
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                nid = int(parts[0])
                time = int(parts[1])
                frame0 = time // bin_ms
                if 0 <= frame0 < frames:
                    if nid < 0 or nid >= header.num_neurons:
                        raise ValueError("Neuron id out of Grid3D range")
                    counts[frame0, nid] += 1
        return counts

    dtype = np.dtype(header.endian + "i4")
    with path.open("rb") as f:
        f.seek(header.header_bytes, os.SEEK_SET)
        while True:
            block = np.fromfile(f, dtype=dtype, count=2_000_000)
            if block.size == 0:
                break
            if block.size % 2:
                raise ValueError("Corrupt spike file: odd number of int32 values")

            times = block[0::2]
            nids = block[1::2]
            frame0 = times // bin_ms
            valid = (frame0 >= 0) & (frame0 < frames)
            if not np.any(valid):
                continue

            selected_frames = frame0[valid]
            selected_nids = nids[valid]
            if int(selected_nids.min()) < 0 or int(selected_nids.max()) >= header.num_neurons:
                raise ValueError("Neuron id out of Grid3D range")
            np.add.at(counts, (selected_frames, selected_nids), 1)

    return counts


def read_frame_counts(path: Path, header: SpikeHeader, bin_ms: int, frame_1based: int) -> np.ndarray:
    if frame_1based < 1:
        raise ValueError("--frame must be >= 1")

    target_start = (frame_1based - 1) * bin_ms
    target_end = frame_1based * bin_ms
    counts = np.zeros(header.num_neurons, dtype=np.int32)

    if header.endian == "text":
        with path.open("r", encoding="utf-8", errors="replace") as f:
            f.seek(header.header_bytes, os.SEEK_SET)
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                nid = int(parts[0])
                time = int(parts[1])
                if target_start <= time < target_end:
                    if nid < 0 or nid >= header.num_neurons:
                        raise ValueError("Neuron id out of Grid3D range")
                    counts[nid] += 1
                elif time >= target_end:
                    break
        return counts

    dtype = np.dtype(header.endian + "i4")

    with path.open("rb") as f:
        f.seek(header.header_bytes, os.SEEK_SET)
        while True:
            block = np.fromfile(f, dtype=dtype, count=2_000_000)
            if block.size == 0:
                break
            if block.size % 2:
                raise ValueError("Corrupt spike file: odd number of int32 values")

            times = block[0::2]
            nids = block[1::2]
            mask = (times >= target_start) & (times < target_end)
            if not np.any(mask):
                if times.size and int(times[0]) >= target_end:
                    break
                continue

            selected = nids[mask]
            if selected.size:
                if int(selected.min()) < 0 or int(selected.max()) >= header.num_neurons:
                    raise ValueError("Neuron id out of Grid3D range")
                np.add.at(counts, selected, 1)

            if times.size and int(times[-1]) >= target_end:
                break

    return counts


def scan_stats(path: Path, header: SpikeHeader, bin_ms: int) -> dict[str, int | bool]:
    if header.endian == "text":
        return scan_text_stats(path, header, bin_ms)

    dtype = np.dtype(header.endian + "i4")
    total_spikes = 0
    first_time = -1
    last_time = -1
    min_nid = header.num_neurons
    max_nid = -1
    sorted_times = True
    previous_time = -1
    bin_counts = np.zeros(header.num_frames(bin_ms), dtype=np.int64)

    with path.open("rb") as f:
        f.seek(header.header_bytes, os.SEEK_SET)
        while True:
            block = np.fromfile(f, dtype=dtype, count=2_000_000)
            if block.size == 0:
                break
            if block.size % 2:
                raise ValueError("Corrupt spike file: odd number of int32 values")

            times = block[0::2]
            nids = block[1::2]
            if times.size == 0:
                continue

            if first_time < 0:
                first_time = int(times[0])
            if previous_time > int(times[0]) or bool(np.any(np.diff(times) < 0)):
                sorted_times = False
            previous_time = int(times[-1])
            last_time = int(times[-1])
            min_nid = min(min_nid, int(nids.min()))
            max_nid = max(max_nid, int(nids.max()))
            total_spikes += int(times.size)

            bins = times // bin_ms
            valid = (bins >= 0) & (bins < bin_counts.size)
            np.add.at(bin_counts, bins[valid], 1)

    return {
        "total_spikes": total_spikes,
        "first_time": first_time,
        "last_time": last_time,
        "min_nid": min_nid if total_spikes else -1,
        "max_nid": max_nid if total_spikes else -1,
        "max_spikes_per_bin": int(bin_counts.max()) if bin_counts.size else 0,
        "nonempty_bins": int(np.count_nonzero(bin_counts)),
        "sorted_times": sorted_times,
    }


def scan_text_stats(path: Path, header: SpikeHeader, bin_ms: int) -> dict[str, int | bool]:
    total_spikes = 0
    first_time = -1
    last_time = -1
    min_nid = header.num_neurons
    max_nid = -1
    sorted_times = True
    previous_time = -1
    bin_counts: dict[int, int] = {}

    with path.open("r", encoding="utf-8", errors="replace") as f:
        f.seek(header.header_bytes, os.SEEK_SET)
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            nid = int(parts[0])
            time = int(parts[1])

            if first_time < 0:
                first_time = time
            if previous_time > time:
                sorted_times = False
            previous_time = time
            last_time = time
            min_nid = min(min_nid, nid)
            max_nid = max(max_nid, nid)
            total_spikes += 1

            b = time // bin_ms
            bin_counts[b] = bin_counts.get(b, 0) + 1

    max_spikes_per_bin = max(bin_counts.values()) if bin_counts else 0
    return {
        "total_spikes": total_spikes,
        "first_time": first_time,
        "last_time": last_time,
        "min_nid": min_nid if total_spikes else -1,
        "max_nid": max_nid if total_spikes else -1,
        "max_spikes_per_bin": int(max_spikes_per_bin),
        "nonempty_bins": len(bin_counts),
        "sorted_times": sorted_times,
    }


def save_heatmap(
    heatmap: np.ndarray,
    output: Path,
    title: str,
    cmap: str,
    show: bool,
    save: bool = True,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(heatmap, cmap=cmap, interpolation="nearest", vmin=0)
    ax.set_xlabel("nrX")
    ax.set_ylabel("nrY")
    ax.set_title(title)
    ax.set_aspect("equal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    if save:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150)
        print(f"[test_spk_mt1cds] saved heatmap: {output}")
    if show:
        plt.show()
    plt.close(fig)


def animate_heatmaps(
    binned_counts: np.ndarray,
    grid3d: tuple[int, int, int],
    bin_ms: int,
    cmap: str,
    fps: float,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    x, y, z = grid3d
    frames = binned_counts.shape[0]
    first_heatmap = counts_to_heatmap(binned_counts[0], grid3d)
    vmax = max(int(binned_counts.max()), 1)

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(first_heatmap, cmap=cmap, interpolation="nearest", vmin=0, vmax=vmax)
    ax.set_xlabel("nrX")
    ax.set_ylabel("nrY")
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, x * z - 0.5)
    ax.set_ylim(y - 0.5, -0.5)
    if z > 1:
        for k in range(1, z):
            ax.axvline(x=k * x - 0.5, color="k", linewidth=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    def update(frame0: int):
        heatmap = counts_to_heatmap(binned_counts[frame0], grid3d)
        im.set_data(heatmap)
        ax.set_title(
            f"MT1CDS frame={frame0 + 1}/{frames}, bin={bin_ms} ms, max={int(binned_counts[frame0].max())}"
        )
        return (im,)

    update(0)
    interval = 1000.0 / max(float(fps), 1.0)
    anim = FuncAnimation(fig, update, frames=frames, interval=interval, repeat=True, blit=False)
    plt.show()
    _ = anim


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test and visualize a V1MT spike artifact")
    parser.add_argument("--spike-file", type=Path, default=default_spike_file())
    parser.add_argument("--bin", type=int, default=50, help="Time window in ms")
    parser.add_argument("--frame", type=int, default=1, help="1-based frame to save")
    parser.add_argument("--save", type=Path, default=None, help="Output PNG path")
    parser.add_argument("--no-save", action="store_true", help="Do not save a PNG in single-frame mode")
    parser.add_argument("--animate", action="store_true", help="Continuously animate all time bins")
    parser.add_argument("--fps", type=float, default=10.0, help="Animation frames per second")
    parser.add_argument("--cmap", default="coolwarm")
    parser.add_argument("--show", action="store_true", help="Open a matplotlib window")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    if args.bin <= 0:
        raise SystemExit("--bin must be > 0")
    if not args.spike_file.exists():
        raise SystemExit(f"Spike file does not exist: {args.spike_file}")

    header = read_header(args.spike_file)
    stats = scan_stats(args.spike_file, header, args.bin)
    x, y, z = header.grid3d
    sim_dur_ms = header.sim_dur_ms if header.sim_dur_ms > 0 else int(stats["last_time"])
    frames = max(1, int(math.ceil(sim_dur_ms / float(args.bin))))

    print(f"[test_spk_mt1cds] file={args.spike_file}")
    print(f"  format={header.endian} version={header.version:.3f}")
    print(f"  Grid3D=(X={x}, Y={y}, Z={z}) neurons={header.num_neurons}")
    print(f"  simDurMs={sim_dur_ms} binMs={args.bin} frames={frames}")
    print(
        "  spikes={total_spikes} time=[{first_time},{last_time}] "
        "neuronId=[{min_nid},{max_nid}]".format(**stats)
    )
    print(
        "  nonemptyBins={nonempty_bins} maxSpikesPerBin={max_spikes_per_bin} "
        "sortedTimes={sorted_times}".format(**stats)
    )

    if int(stats["min_nid"]) < 0 or int(stats["max_nid"]) >= header.num_neurons:
        raise SystemExit("FAILED: spike neuron id is outside Grid3D range")
    if not args.animate and args.frame > frames:
        raise SystemExit(f"FAILED: --frame must be in [1,{frames}]")
    if header.sim_dur_ms > 0 and int(stats["last_time"]) > header.sim_dur_ms:
        raise SystemExit("FAILED: spike time is larger than simulation duration")

    if args.animate:
        print("[test_spk_mt1cds] building binned heatmaps for animation...")
        binned_counts = build_binned_counts(args.spike_file, header, args.bin, frames)
        print("[test_spk_mt1cds] starting animation; close the window to exit")
        animate_heatmaps(binned_counts, header.grid3d, args.bin, args.cmap, args.fps)
        print("[test_spk_mt1cds] PASS")
        return 0

    counts = read_frame_counts(args.spike_file, header, args.bin, args.frame)
    heatmap = counts_to_heatmap(counts, header.grid3d)
    output = args.save if args.save is not None else default_output_file(args.frame)
    if args.no_save:
        if not args.show:
            print("[test_spk_mt1cds] --no-save used without --show; nothing to display or save")
        else:
            save_heatmap(
                heatmap,
                output,
                f"MT1CDS frame={args.frame}, bin={args.bin} ms, max={int(counts.max())}",
                args.cmap,
                True,
                save=False,
            )
    else:
        save_heatmap(
            heatmap,
            output,
            f"MT1CDS frame={args.frame}, bin={args.bin} ms, max={int(counts.max())}",
            args.cmap,
            args.show,
        )
    print("[test_spk_mt1cds] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

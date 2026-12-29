"""Isolated CARLsim LoadSimulation runs for C0 calibration or a KAIST manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

from convert_mt_dat_to_txt import FILE_SIGNATURE, read_header
from generate_full_slam_masks import DIRECTION_ANGLES_IMAGE_DEG
from m0_common import read_manifest


def stimuli(seed, full):
    texture = np.random.default_rng(seed).normal(128, 55, (180, 220))
    texture = (2 * texture + np.roll(texture, 1, 0) + np.roll(texture, 1, 1)) / 4
    yield "static", None, 0, texture
    for speed in ([0.5, 1, 2] if full else [1]):
        for channel in (range(8) if full else [0, 2]):
            yield f"mt{channel}_v{speed}", channel, speed, texture


def translate(texture, channel, speed):
    angle = np.deg2rad(DIRECTION_ANGLES_IMAGE_DEG[channel or 0])
    y, x = np.indices((35, 80))
    for frame in range(60):
        distance = speed * min(30, max(0, frame - 14))
        sx = x + 70 - distance * np.cos(angle)
        sy = y + 70 - distance * np.sin(angle)
        ix, iy = np.floor(sx).astype(int), np.floor(sy).astype(int)
        fx, fy = sx - ix, sy - iy
        top = texture[iy, ix] * (1 - fx) + texture[iy, ix + 1] * fx
        bottom = texture[iy + 1, ix] * (1 - fx) + texture[iy + 1, ix + 1] * fx
        image = np.zeros((80, 80), dtype=np.uint8)
        image[22:57] = np.clip(np.rint(top * (1 - fy) + bottom * fy), 0, 255)
        yield image


def kaist_frames(manifest, rows):
    import cv2

    for i, row in enumerate(rows):
        path = manifest.parent / row["input_file"]
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if int(row["frame_index"]) != i or image is None or image.shape != (80, 80):
            raise ValueError(f"Invalid frame {i}: {path}")
        yield image


def write_stimulus(path, frames, count):
    # CARLsim gray video v1, as in input/davis_paragliding_80x80x70.dat.
    with path.open("xb") as out:
        out.write(struct.pack("<ifiBiii", 0x117CC91B, 1.0, 4, 1, 80, 80, count))
        for image in frames:
            out.write(image.tobytes())
    if path.stat().st_size != 25 + count * 6400:
        raise ValueError(f"Unexpected input size: {path}")


def simulate(folder, binary, network, count):
    (folder / "results").mkdir()
    (folder / "v1toCDS1netwrok_80x80.dat").symlink_to(network)
    with (folder / "simulation.log").open("xb") as log:
        subprocess.run([str(binary)], cwd=folder, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    spike = folder / "results/spk_MT1CDS.dat"
    txt = folder / "response.txt"
    if not spike.is_file() or spike.stat().st_size < 20:
        raise ValueError(f"Missing spike header. Check {folder / 'simulation.log'}")
    if spike.stat().st_size == 20:
        signature, _, x, y, z = struct.unpack("<ifiii", spike.read_bytes())
        if signature != FILE_SIGNATURE or (x, y, z) != (80, 80, 8) or folder.name != "static":
            raise ValueError(f"Invalid empty MT monitor: {spike}")
        print(f"WARNING: header only; verify simulation completion in {folder}")
        with txt.open("x", encoding="ascii") as target:
            zero_row = "0 " * 51199 + "0\n"
            for _ in range(count):
                target.write(zero_row)
        return txt
    header = read_header(spike)
    # Last spike time is not a duration. Silent trailing frames are possible.
    if header.grid3d != (80, 80, 8) or header.sim_dur_ms >= count * 50:
        raise ValueError(f"Unexpected grid or spike time: {header}")
    if header.sim_dur_ms < (count - 1) * 50:
        print(f"WARNING: last spike at {header.sim_dur_ms} ms; verify silent tail in {folder}")
    converter = Path(__file__).with_name("convert_mt_dat_to_txt.py")
    subprocess.run([sys.executable, str(converter), str(spike), str(txt),
                    "--bin-ms", "50", "--frames", str(count)], check=True)
    return txt


def score(txt, channel):
    angles = np.deg2rad(DIRECTION_ANGLES_IMAGE_DEG)
    basis = np.exp(1j * angles)[:, None, None]
    totals = []
    with txt.open() as src, txt.with_name("frames.csv").open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["frame", "active_fraction", "reliable_fraction",
                         "projection", *[f"mt{i}" for i in range(8)]])
        for i, line in enumerate(src):
            response = np.fromstring(line, sep=" ").reshape(8, 80, 80)[:, 22:57]
            strength = response.sum(axis=0)
            vector = (response * basis).sum(axis=0)
            reliable = (strength >= 1) & (abs(vector) >= 0.6 * strength)
            projection = ""
            if channel is not None:
                projection = (vector.mean() * np.exp(-1j * angles[channel])).real
            counts = response.sum(axis=(1, 2))
            writer.writerow([i, (strength > 0).mean(), reliable.mean(), projection, *counts])
            totals.append(counts)
    if len(totals) != 60:
        raise ValueError(f"Expected 60 bins: {txt}")
    steady = np.sum(totals[25:45], axis=0)
    vector = steady @ np.exp(1j * angles)
    predicted = None if abs(vector) < 1e-8 else float(np.angle(vector, deg=True))
    return dict(expected=channel, dominant=int(steady.argmax()) if steady.any() else None,
                angle_deg=predicted, steady_counts=steady.tolist())


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory only")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="25 synthetic cases")
    mode.add_argument("--manifest", type=Path, help="prepare_kaist_v1mt.py frame_manifest.csv")
    parser.add_argument("--seed", type=int, default=42, help="texture seed only")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--network", type=Path)
    args = parser.parse_args()
    if bool(args.binary) != bool(args.network):
        parser.error("provide both --binary and --network, or neither for input-only mode")
    config = {"texture_seed": args.seed, "full": args.full, "bin_ms": 50}
    for path in (args.binary, args.network, args.manifest):
        if path:
            if not path.is_file() or not path.stat().st_size:
                parser.error(f"missing or empty file: {path}")
            config[str(path.resolve())] = digest(path)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "inputs.json").write_text(json.dumps(config, indent=2))
    if args.manifest:
        rows = read_manifest(args.manifest)
        cases = [("kaist", None, None, kaist_frames(args.manifest, rows), len(rows))]
    else:
        cases = ((name, channel, speed, translate(texture, channel, speed), 60)
                 for name, channel, speed, texture in stimuli(args.seed, args.full))
    summary = {}
    for name, channel, speed, frames, count in cases:
        folder = root / name
        (folder / "input").mkdir(parents=True)
        path = folder / "input/grating_3speed_object.dat"
        write_stimulus(path, frames, count)
        print(name, count, path, flush=True)
        result = dict(frames=count, speed=speed, input_sha256=digest(path))
        if args.binary:
            txt = simulate(folder, args.binary.resolve(), args.network.resolve(), count)
            result["monitor_bytes"] = (folder / "results/spk_MT1CDS.dat").stat().st_size
            result["response_sha256"] = digest(txt)
            if not args.manifest:
                result.update(score(txt, channel))
                print(result)
        summary[name] = result
    (root / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

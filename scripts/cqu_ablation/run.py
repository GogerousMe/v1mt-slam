#!/usr/bin/env python3
"""Unified headless CQU campus ablation runner (A0, B0, Flow, C0, C0-S3, Track-level)."""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = Path.cwd()
M0 = SRC / "scripts/m0"
WORK = SRC.parent
PY = sys.executable
MT = ROOT / ".c0-sm86.Smoiegyj/LoadSimulation"
CARL = Path.home() / "git/CARLsim6"
NET = CARL / "projects/v1mt_wyq/v1toCDS1netwrok_80x80.dat"


def check(ok: bool, msg: object) -> None:
    if not ok:
        raise RuntimeError(str(msg))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def run_cmd(*cmd, cwd: Path = WORK, env=None, log: Path | None = None) -> float:
    args = list(map(str, cmd))
    print("+", *args, flush=True)
    with (WORK / "commands.jsonl").open("a", encoding="utf-8") as f:
        print(json.dumps({"cwd": str(cwd), "args": args}), file=f)
    t0 = time.perf_counter()
    if log is not None:
        with log.open("w", encoding="utf-8") as stream:
            rc = subprocess.call(args, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if rc != 0:
            print(log.read_text(errors="replace")[-3000:], flush=True)
        check(rc == 0, f"Command failed (exit {rc}): {log}")
    else:
        subprocess.run(args, cwd=cwd, env=env, check=True)
    return time.perf_counter() - t0


def build_headless(jobs: int) -> Path:
    builddir = WORK / "build"
    run_cmd("cmake", "-S", SRC, "-B", builddir, "-DCMAKE_BUILD_TYPE=Release")
    run_cmd("cmake", "--build", builddir, "--parallel", jobs)
    binary = builddir / "RunCQUData"
    run_cmd("ldd", binary, log=WORK / "slam-ldd.txt")
    check("not found" not in (WORK / "slam-ldd.txt").read_text(), "RunCQUData missing shared lib")
    return binary


def mt_env(binary: Path) -> dict[str, str]:
    check(sha(binary) == "725417b9956c4c9b9dbc1ebb2dbe2f952f7b6407b0da6e71ab9f6c1be34a47e0", binary)
    check(sha(NET) == "4b5f28f58848e49ae09c7e10418576baa8901974ae59a438fe30f340fc93264f", NET)
    env = dict(
        os.environ,
        LD_LIBRARY_PATH=f"/usr/local/cuda-11.4/lib64:{CARL}:{CARL}/tools/visual_stimulus:/usr/local/lib",
    )
    run_cmd("ldd", binary, env=env, log=WORK / "mt-ldd.txt")
    libs = (WORK / "mt-ldd.txt").read_text()
    check(
        "not found" not in libs
        and all(
            any(x in line and y in line for line in libs.splitlines())
            for x, y in [
                ("libcudart", "/cuda-11.4/"),
                ("libcurand", "/cuda-11.4/"),
                ("libcarlsim.so", str(CARL)),
                ("libcarlsim-visual", str(CARL)),
            ]
        ),
        "Inspect mt-ldd.txt",
    )
    return env


def write_cqu_config(
    out_path: Path,
    *,
    visual_on: bool,
    mask_manifest: Path | None,
    protect_age: int = 0,
    confirm_hits: int = 1,
) -> None:
    text = (SRC / "config/CQU.yaml").read_text(encoding="utf-8")
    changes = {
        "sys_config.enable_visual_update": int(visual_on),
        "sys_config.enable_plane_update": 1,
        "sys_config.enable_dynamic_mask": int(mask_manifest is not None),
        "dynamic_mask.manifest": json.dumps(str(mask_manifest) if mask_manifest else "", ensure_ascii=False),
        "dynamic_mask.reference_manifest": '""',
        "dynamic_mask.supplement_policy": '"all"',
        "dynamic_mask.track_protect_min_age": int(protect_age),
        "dynamic_mask.track_confirm_min_hits": int(confirm_hits),
        "diagnostics.enable_frontend_csv": int(visual_on),
        "diagnostics.enable_feature_trace_csv": 0,
    }
    for key, val in changes.items():
        text, n = re.subn(
            "^" + re.escape(key) + ":.*$",
            lambda _m, k=key, v=val: f"{k}: {v}",
            text,
            flags=re.MULTILINE,
        )
        check(n == 1, f"Expected 1 occurrence of {key} in CQU.yaml, got {n}")
    out_path.write_text(text, encoding="utf-8")


def prepare_or_reuse_mt(
    batch_dir: Path,
    dataset: Path,
    frames_limit: int,
    reuse_run: Path | None,
    mt_binary: Path,
    timing: dict[str, float],
) -> tuple[Path, Path, Path, Path, int]:
    if reuse_run is not None:
        r = reuse_run.resolve()
        resp = r / "mt/kaist/response.txt"
        idx_dir = r / "prepared/mt_index"
        idx = idx_dir / "mt_index.csv"
        mf = r / "prepared/frame_manifest.csv"
        cm = r / "prepared/camera_motion.csv"
        for p in (resp, mf, cm):
            check(p.is_file(), f"Missing reusable artifact: {p}")
        if not idx.is_file():
            timing["mt_index_s"] = run_cmd(PY, M0 / "index_mt_spikes.py", resp, mf, idx_dir)
        n_frames = len(read_csv(mf))
        return resp, idx, mf, cm, n_frames

    shared = batch_dir / "shared_mt"
    prep = shared / "prepared"
    mf = prep / "frame_manifest.csv"
    idx_dir = prep / "mt_index"
    cm = prep / "camera_motion.csv"
    resp = shared / "mt/kaist/response.txt"
    cfg = SRC / "config/CQU.yaml"

    env = mt_env(mt_binary)
    prep_args = [PY, M0 / "prepare_cqu_v1mt.py", dataset, prep]
    if frames_limit > 0:
        prep_args.extend(["--max-frames", frames_limit])
    timing["prepare_input_s"] = run_cmd(*prep_args)
    n_frames = len(read_csv(mf))
    check(n_frames >= 20, f"Too few frames prepared: {n_frames}")

    timing["ego_motion_s"] = run_cmd(
        PY, M0 / "export_ego_motion.py", dataset, mf, prep / "odom_delta.csv",
        "--config", cfg, "--dataset-format", "cqu",
    )
    timing["camera_motion_s"] = run_cmd(
        PY, M0 / "build_camera_motion.py", prep / "odom_delta.csv", cm, "--config", cfg
    )
    timing["mt_simulation_s"] = run_cmd(
        PY, M0 / "c0_pilot.py", shared / "mt", "--manifest", mf, "--binary", mt_binary, "--network", NET, env=env
    )
    sim_log = (resp.parent / "simulation.log").read_text(errors="replace")
    m = re.search(r"Model Simulation Time\s*=\s*([\d.]+) sec", sim_log)
    expected_s = n_frames * 0.05
    check(m is not None and abs(float(m[1]) - expected_s) <= 1.0, f"Unexpected MT duration: {m} vs {expected_s:.2f}s")
    timing["mt_index_s"] = run_cmd(PY, M0 / "index_mt_spikes.py", resp, mf, idx_dir)
    return resp, idx_dir / "mt_index.csv", mf, cm, n_frames


def run_slam_group(
    binary: Path,
    group_dir: Path,
    dataset: Path,
    frames_arg: int,
    *,
    visual_on: bool,
    mask_manifest: Path | None,
    protect_age: int,
    confirm_hits: int,
) -> tuple[dict[str, object], float]:
    import numpy as np

    group_dir.mkdir(parents=True, exist_ok=True)
    (group_dir / "result").mkdir(exist_ok=True)
    cfg_path = group_dir / "CQU.yaml"
    write_cqu_config(
        cfg_path,
        visual_on=visual_on,
        mask_manifest=mask_manifest,
        protect_age=protect_age,
        confirm_hits=confirm_hits,
    )
    cmd = [binary, cfg_path, dataset]
    if frames_arg > 0:
        cmd.append(frames_arg)
    elapsed_s = run_cmd(*cmd, cwd=group_dir, log=group_dir / "run.log")

    text = (group_dir / "run.log").read_text(errors="replace")
    lines = [l for l in text.splitlines() if "[SystemSummary]" in l or "[RunSummary]" in l]
    stats: dict[str, object] = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)\b", " ".join(lines))}
    traj = group_dir / "result/trajectory.txt"
    arr = np.loadtxt(traj, ndmin=2)
    check(len(arr) > 1 and arr.shape[1] == 5 and np.isfinite(arr).all(), f"Invalid trajectory: {traj}")
    if mask_manifest is not None:
        check(
            stats.get("mask_missing_frames", 1) == 0
            and stats.get("mask_matched_frames", -1) == stats.get("visual_frames", -2),
            f"Mask matching failed in {group_dir.name}: {stats}",
        )

    eval_metrics = {}
    rtk_file = dataset / "rtk_data.csv"
    if rtk_file.is_file():
        eval_dir = group_dir / "evaluation"
        run_cmd(
            PY,
            SRC / "scripts/evaluate_cqu_rtk.py",
            traj,
            rtk_file,
            "--output-dir",
            eval_dir,
            log=group_dir / "evaluation.log",
        )
        eval_metrics = json.loads((eval_dir / "evaluation_metrics.json").read_text(encoding="utf-8"))

    row: dict[str, object] = {
        "group": group_dir.name,
        "visual": int(visual_on),
        "protect_age": protect_age,
        "confirm_hits": confirm_hits,
        "elapsed_s": round(elapsed_s, 2),
        "visual_frames": stats.get("visual_frames", 0),
        "ekf_updates": stats.get("visual_ekf_updates", 0),
        "discarded": stats.get("dynamic_discarded_features", 0),
        "track_protected": stats.get("dynamic_track_protected_features", 0),
        "fallback_frames": stats.get("mask_fallback_frames", 0),
    }
    if eval_metrics:
        rpe_t = eval_metrics.get("se2_rpe", {}).get("time", {})
        rpe_d = eval_metrics.get("se2_rpe", {}).get("distance", {})
        row.update(
            {
                "matched_rtk": eval_metrics.get("matched_samples", 0),
                "path_m": eval_metrics.get("rtk_stats", {}).get("rtk_path_length_m"),
                "ate_rmse_m": eval_metrics["ate_position_m"]["rmse"],
                "rpe_1s_m": rpe_t.get("1s", {}).get("translation_m", {}).get("rmse"),
                "rpe_5s_m": rpe_t.get("5s", {}).get("translation_m", {}).get("rmse"),
                "rpe_10s_m": rpe_t.get("10s", {}).get("translation_m", {}).get("rmse"),
                "rpe_10m_m": rpe_d.get("10m", {}).get("translation_m", {}).get("rmse"),
                "rpe_50m_m": rpe_d.get("50m", {}).get("translation_m", {}).get("rmse"),
                "rpe_100m_m": rpe_d.get("100m", {}).get("translation_m", {}).get("rmse"),
            }
        )
    (group_dir / "summary.json").write_text(
        json.dumps({"stats": stats, "summary": row}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return row, elapsed_s


def print_summary_table(seq_name: str, summary_rows: list[dict[str, object]]) -> None:
    print(f"\n=== CQU CAMPUS ABLATION SUMMARY ({seq_name}) ===", flush=True)
    header = (
        f"{'Group':22s} {'ATE(m)':>8s} {'1sRPE':>7s} {'10sRPE':>7s} "
        f"{'10mRPE':>7s} {'50mRPE':>7s} {'EKFUpd':>7s} {'Disc':>7s} {'Prot':>6s} {'Time(s)':>7s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for r in summary_rows:
        def fmt(k: str, w: int, d: int = 3) -> str:
            v = r.get(k)
            return f"{v:{w}.{d}f}" if isinstance(v, (int, float)) else f"{'N/A':>{w}s}"

        print(
            f"{str(r['group']):22s} {fmt('ate_rmse_m',8,3)} {fmt('rpe_1s_m',7,3)} "
            f"{fmt('rpe_10s_m',7,3)} {fmt('rpe_10m_m',7,3)} {fmt('rpe_50m_m',7,3)} "
            f"{int(r['ekf_updates']):7d} {int(r['discarded']):7d} {int(r['track_protected']):6d} "
            f"{float(r['elapsed_s']):7.1f}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, nargs="+", required=True)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--reuse-mt-run", type=Path, default=None)
    parser.add_argument("--skip-flow", action="store_true")
    parser.add_argument("--flow-scale", type=float, default=1.0, help="CQU is 640x480 so 1.0 is already fast")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--binary", type=Path, default=MT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    datasets = [p.expanduser().resolve() for p in args.datasets]
    for ds in datasets:
        check((ds / "data_stamp.csv").is_file() and (ds / "imagesave").is_dir(), f"Invalid CQU dir: {ds}")
    if len(datasets) > 1 and args.reuse_mt_run is not None:
        raise ValueError("--reuse-mt-run only supports a single dataset")

    t_build = time.perf_counter()
    slam_bin = build_headless(args.jobs)
    build_slam_s = time.perf_counter() - t_build

    all_rows: list[dict[str, object]] = []
    per_seq_zips: list[tuple[str, Path]] = []
    cfg = SRC / "config/CQU.yaml"

    for ds in datasets:
        seq_name = ds.name.lower()
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        tag = f"f{args.frames}" if args.frames > 0 else "core"
        batch_dir = ROOT / "experiments/runs" / f"{stamp}__cqu-{seq_name}__ablation-{tag}__{WORK.name}"
        batch_dir.mkdir(parents=True, exist_ok=False)
        print(f"\n================ [CQU {seq_name}] BATCH_DIR {batch_dir} ================", flush=True)

        timing: dict[str, float] = {"build_slam_s": build_slam_s}
        resp, idx_csv, mf_csv, cm_csv, _n_frames = prepare_or_reuse_mt(
            batch_dir, ds, args.frames, args.reuse_mt_run, args.binary.resolve(), timing
        )

        mask_c0 = batch_dir / "masks_c0"
        mask_s3 = batch_dir / "masks_c0_s3_t050"
        mask_s3_strict = batch_dir / "masks_c0_s3_t100"
        common_mask_args = [
            "--config", cfg, "--mask-residual", "direction", "--motion-frame-offset", 0,
            "--warmup-frames", 10, "--min-strength", 1, "--min-confidence", 0.6,
            "--max-abs-yaw-rad", 0.005, "--min-translation-m", 0.01, "--foe-radius-px", 1.5,
            "--motion-model", "foe_gated", "--progress-every", 500,
        ]
        timing["mask_c0_s"] = run_cmd(
            PY, M0 / "generate_full_slam_masks.py", resp, idx_csv, mf_csv, cm_csv, mask_c0,
            *common_mask_args, "--spatial-pool", 1, "--dynamic-threshold", 0.50,
        )
        timing["mask_c0_s3_t050_s"] = run_cmd(
            PY, M0 / "generate_full_slam_masks.py", resp, idx_csv, mf_csv, cm_csv, mask_s3,
            *common_mask_args, "--spatial-pool", 3, "--dynamic-threshold", 0.50,
        )
        timing["mask_c0_s3_t100_s"] = run_cmd(
            PY, M0 / "generate_full_slam_masks.py", resp, idx_csv, mf_csv, cm_csv, mask_s3_strict,
            *common_mask_args, "--spatial-pool", 3, "--dynamic-threshold", 1.00,
        )

        mask_flow = None
        if not args.skip_flow:
            mask_flow = batch_dir / "masks_flow_foe"
            timing["mask_flow_s"] = run_cmd(
                PY, M0 / "generate_flow_slam_masks.py", ds, mf_csv, cm_csv, mask_flow,
                "--config", cfg, "--warmup-frames", 10, "--max-abs-yaw-rad", 0.005,
                "--dynamic-threshold", 0.50, "--min-translation-m", 0.01,
                "--foe-radius-grid-px", 1.5, "--flow-scale", args.flow_scale,
                "--progress-every", 500,
            )

        frames_arg = args.frames if args.frames > 0 else 0
        groups: list[tuple[str, bool, Path | None, int, int]] = [
            ("A0_wheel_imu", False, None, 0, 1),
            ("B0_no_mask", True, None, 0, 1),
        ]
        if mask_flow is not None:
            groups.append(("Flow_FOE", True, mask_flow / "mask_manifest.csv", 0, 1))
        groups.extend(
            [
                ("C0_orig", True, mask_c0 / "mask_manifest.csv", 0, 1),
                ("C0_s3_t050", True, mask_s3 / "mask_manifest.csv", 0, 1),
                ("C0_s3_t100_track_a3h2", True, mask_s3_strict / "mask_manifest.csv", 3, 2),
            ]
        )

        seq_rows = []
        for name, vis_on, manifest_p, p_age, c_hits in groups:
            row, sec = run_slam_group(
                slam_bin,
                batch_dir / "slam" / name,
                ds,
                frames_arg,
                visual_on=vis_on,
                mask_manifest=manifest_p,
                protect_age=p_age,
                confirm_hits=c_hits,
            )
            row["sequence"] = seq_name
            timing[f"slam_{name}_s"] = sec
            seq_rows.append(row)

        csv_path = batch_dir / "comparison_summary.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(seq_rows[0].keys()))
            writer.writeheader()
            writer.writerows(seq_rows)
        (batch_dir / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
        print_summary_table(seq_name, seq_rows)

        seq_zip = WORK / f"return_{seq_name}.zip"
        with zipfile.ZipFile(seq_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(csv_path, "comparison_summary.csv")
            zf.write(batch_dir / "timing.json", "timing.json")
            for p in (batch_dir / "slam").rglob("*"):
                if p.is_file() and p.suffix in (".json", ".log", ".yaml"):
                    zf.write(p, p.relative_to(batch_dir).as_posix())
            for mask_meta in batch_dir.glob("masks_*/metadata.json"):
                zf.write(mask_meta, mask_meta.relative_to(batch_dir).as_posix())
        print(f"SEQ DONE ({seq_name}) - RETURN", seq_zip.resolve(), flush=True)
        all_rows.extend(seq_rows)
        per_seq_zips.append((seq_name, seq_zip))

    combined_csv = WORK / "multi_sequence_summary.csv"
    with combined_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    ret_zip = WORK / "return.zip"
    with zipfile.ZipFile(ret_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(combined_csv, "multi_sequence_summary.csv")
        for seq_name, sz in per_seq_zips:
            zf.write(sz, f"{seq_name}/{sz.name}")
    print("\nALL DONE - RETURN", ret_zip.resolve(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Audit full C0 synthetic runs and export pooled and per-texture statistics."""
import argparse
import csv
import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np

Z = np.exp(1j * np.deg2rad([0, -45, -90, -135, 180, 135, 90, 45]))
S = slice(25, 45)
SPEEDS = (0.5, 1, 2)


def check(ok, path):
    if not ok:
        raise ValueError("Inconsistent or incomplete data: " + str(path))


def save(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def delay(a):
    return next((i for i in range(len(a)-2) if a[i:i+3].all()), None)


def read_case(folder, info, k, speed):
    log = (folder / "simulation.log").read_text(errors="replace")
    check(re.search(r"Model Simulation Time = 3(?:\.0+)? sec", log), folder)
    seed = int(re.search(r"Random Seed:\s+(\d+)", log)[1])
    seconds = float(re.search(r"Actual Execution Time = ([\d.]+) sec", log)[1])
    check(info["expected"] == k and info["speed"] == speed and info["frames"] == 60, folder)
    for name, key in [("input/grating_3speed_object.dat", "input"), ("response.txt", "response")]:
        data = (folder / name).read_bytes()
        check(hashlib.sha256(data).hexdigest() == info[key+"_sha256"], folder / name)
        if key == "input":
            check(len(data) == 384025 and data[:25] == struct.pack("<ifiBiii", 0x117CC91B, 1., 4, 1, 80, 80, 60), folder)
    raw = (folder / "results/spk_MT1CDS.dat").read_bytes()
    sig, version, x, y, d = struct.unpack("<ifiii", raw[:20])
    check(len(raw) == info["monitor_bytes"] and sig == 206661989 and (x,y,d) == (80,80,8), folder)
    t, n = np.frombuffer(raw, "<i4", offset=20).reshape(-1, 2).T
    check(((t >= 0) & (t < 3000) & (n >= 0) & (n < 51200)).all(), folder)
    counts = np.bincount(t//50 * 51200 + n, minlength=60*51200).reshape(60, 51200)
    lines = data.splitlines()
    check(len(lines) == 60, folder)
    for line, row in zip(lines, counts):
        check(np.array_equal(np.fromstring(line, sep=" "), row), folder)
    a = counts.reshape(60,8,80,80)[:,:,22:57].astype(float)
    totals = a.sum((2,3))
    strength = a.sum(1)
    vec = (a * Z[None,:,None,None]).sum(1)
    margin = abs(vec) - 0.6 * strength
    valid = (strength >= 1) & (margin >= -1e-12)
    strict = margin > 1e-12
    frames = np.genfromtxt(folder / "frames.csv", delimiter=",", skip_header=1)
    check(np.array_equal(frames[:,0], np.arange(60)) and np.array_equal(totals, frames[:,4:]), folder)
    check(np.allclose(frames[:,1], (strength > 0).mean((1,2))) and
          (frames[:,2] >= strict.mean((1,2))-1e-12).all() and
          (frames[:,2] <= valid.mean((1,2))+1e-12).all(), folder)
    steady = totals[S].sum(0)
    check(np.array_equal(steady, info["steady_counts"]), folder)
    if k is not None:
        check(np.allclose(frames[:,3], (vec.mean((1,2))*Z[k].conjugate()).real), folder)
        check(steady.argmax() == info["dominant"] and np.isclose(np.angle(steady@Z, deg=True), info["angle_deg"]), folder)
    audit = dict(network_seed=seed, seconds=seconds, version=version, spikes=len(t),
                 last_ms=int(t.max()) if len(t) else None, zero_bins=int((counts.sum(1)==0).sum()),
                 spike_sha256=hashlib.sha256(raw).hexdigest(), input_sha256=info["input_sha256"],
                 response_sha256=info["response_sha256"])
    return vec, valid, totals, audit


def metrics(errors, size):
    return dict(coverage=len(errors)/size, median_deg=np.median(errors), p90_deg=np.percentile(errors,90),
                within22=float(np.mean(errors <= 22.5+1e-10)), correct_all=float(np.sum(errors <= 22.5+1e-10)/size),
                over60=float(np.mean(errors >= 60-1e-10)))


def sector(v, valid):
    return np.where(valid, np.rint(-np.angle(v, deg=True)/45).astype(int)%8, 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    cases, audits, curves, confusion, table, static = [], [], [], [], [], []
    configs, pool = {}, []
    for run in args.runs:
        cfg = json.loads((run/"inputs.json").read_text())
        seed = cfg.pop("texture_seed")
        check(cfg["full"] and cfg["bin_ms"] == 50 and seed not in configs, run)
        if configs:
            check(cfg == next(iter(configs.values()))["config"], run)
        configs[seed] = dict(run=run.name, config=cfg)
        summary = json.loads((run/"summary.json").read_text())
        check(len(summary) == 25, run)
        for k, speed in [(None,0)] + [(k,v) for v in SPEEDS for k in range(8)]:
            name = "static" if k is None else f"mt{k}_v{speed}"
            vec, valid, totals, audit = read_case(run/name, summary[name], k, speed)
            audits.append(dict(seed=seed, case=name, **audit))
            group = totals @ Z
            if k is None:
                base = group / 2800
                for start, end in [(0,10),(10,60),(25,45)]:
                    sl = slice(start,end)
                    static.append(dict(seed=seed, start=start, end_exclusive=end,
                                       active=np.mean(np.genfromtxt(run/name/'frames.csv', delimiter=',', skip_header=1)[sl,1]), reliable=valid[sl].mean(),
                                       spikes_per_cell=totals[sl].sum()/valid[sl].size))
                continue
            key = dict(seed=seed, speed=speed, mt=k)
            err = abs(np.angle(vec[S][valid[S]]/Z[k], deg=True))
            pred = sector(group[S], abs(group[S]) > 1e-8)
            for level, labels in [("frame",pred), ("grid",sector(vec[S], valid[S]))]:
                hist = np.bincount(labels.ravel(), minlength=9)
                confusion.append(dict(**key, level=level, **{f"mt{i}":hist[i] for i in range(8)}, unknown=hist[8]))
            proj = (group/2800/Z[k]).real
            ref = (base/Z[k]).real
            th = np.percentile(ref[10:],95)
            for i in range(60):
                curves.append(dict(**key, frame=i, projection=proj[i], static=ref[i], threshold=th))
            row = dict(**key, winner=totals[S].sum(0).argmax(),
                       group_error=abs(np.angle(group[S].sum()/Z[k],deg=True)),
                       frame_hits=int((pred==k).sum()), winner_hits=int((totals[S].argmax(1)==k).sum()),
                       **metrics(err,valid[S].size), onset=delay(proj[15:45]>th),
                       recovery=delay(proj[45:]<=th), peak=15+proj[15:45].argmax(),
                       steady_projection=proj[S].mean(), threshold=th)
            cases.append(row)
            pool.append((row,err,valid[S].size))
    for seed in list(configs)+(["all"] if len(configs)>1 else []):
        for v in SPEEDS:
            for kind in ("all","axis","diagonal"):
                selected = [(r,e,n) for r,e,n in pool if (seed=="all" or seed==r["seed"]) and r["speed"]==v
                            and (kind=="all" or r["mt"]%2==int(kind=="diagonal"))]
                rows, errors, sizes = zip(*selected)
                table.append(dict(seed=seed, speed=v, kind=kind, cases=len(rows),
                                  winners=sum(r["winner"]==r["mt"] for r in rows),
                                  group_hits=sum(r["group_error"]<=22.5 for r in rows),
                                  frame_hits=sum(r["frame_hits"] for r in rows),
                                  **metrics(np.concatenate(errors),sum(sizes))))
    repeats = []
    for v in SPEEDS:
        for kind in ("all","axis","diagonal"):
            subset = [r for r in table if r["speed"]==v and r["kind"]==kind and r["seed"]!="all"]
            for field in ("coverage","median_deg","p90_deg","within22","correct_all","over60"):
                values = [r[field] for r in subset]
                repeats.append(dict(speed=v,kind=kind,metric=field,n=len(values),mean=np.mean(values),
                                    sample_sd=np.std(values,ddof=1) if len(values)>1 else None))
        worst = min(range(8),key=lambda k: np.mean([r["correct_all"] for r in cases if r["speed"]==v and r["mt"]==k]))
        print("Speed",v,"lowest mean correct_all: MT",worst)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in dict(cases=cases,audit=audits,curves=curves,confusion=confusion,
                           speeds=table,static=static,repeats=repeats).items():
        save(args.out/(name+".csv"), rows)
    (args.out/"sources.json").write_text(json.dumps(configs,indent=2))
    print("Verified",len(audits),"cases.",args.out)


if __name__ == "__main__":
    main()

"""Run from the lxm2 project root. Write new C0 runs only, never replace old runs."""
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import traceback
import zipfile

import numpy as np
import c0_pilot as pilot
from analyze_c0_calibration import Z, check, delay, save

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
RUNS = ROOT / "experiments/runs"
REF = {s: RUNS / f"20261228_{t}__synthetic-motion__c0__rgb-25cases-seed{s}__r01"
       for s,t in [(42,1719),(43,1750),(44,1808)]}
DEFAULT_BIN = ROOT / ".c0-sm86.Smoiegyj/LoadSimulation"
CARL = Path.home() / "git/CARLsim6"
NET = CARL / "projects/v1mt_wyq/v1toCDS1netwrok_80x80.dat"
BINARY_SHA = "725417b9956c4c9b9dbc1ebb2dbe2f952f7b6407b0da6e71ab9f6c1be34a47e0"
NET_SHA = "4b5f28f58848e49ae09c7e10418576baa8901974ae59a438fe30f340fc93264f"


def now():
    return datetime.datetime.now().astimezone().isoformat()


def dump(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def load(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def patterns(seed):
    texture = next(pilot.stimuli(seed, False))[3]
    static = next(pilot.translate(texture, None, 0))
    yield "static", None, "static", [static]*80
    for k in (0,2):
        original = list(pilot.translate(texture,k,1))
        yield f"mt{k}_stop", k, "stop", original[:45] + [original[44]]*35
        # Frame 44 has displacement +30. Reverse from +29 through -5.
        reverse = original[43:13:-1]
        for d in range(-1,-6,-1):
            y = 70 + (d if k==2 else 0)
            x = 70 - (d if k==0 else 0)
            image = np.zeros_like(static)
            image[22:57] = np.clip(np.rint(texture[y:y+35,x:x+80]),0,255)
            reverse.append(image)
        yield f"mt{k}_reverse", k, "reverse", original[:45]+reverse


def preflight():
    for seed, ref in REF.items():
        cfg, info = load(ref/"inputs.json"), load(ref/"summary.json")
        check(cfg["full"] and cfg["texture_seed"]==seed and cfg["bin_ms"]==50
              and BINARY_SHA in cfg.values() and NET_SHA in cfg.values() and len(info)==25,ref)
        with tempfile.TemporaryDirectory() as tmp:
            for name,k,v,texture in pilot.stimuli(seed,True):
                path = Path(tmp)/name
                pilot.write_stimulus(path,pilot.translate(texture,k,v),60)
                check(pilot.digest(path)==info[name]["input_sha256"],path)
            for name,k,mode,frames in patterns(seed):
                path = Path(tmp)/(name+"80")
                pilot.write_stimulus(path,frames,80)
                base = (Path(tmp)/("static" if k is None else f"mt{k}_v1")).read_bytes()[25:]
                n = 45 if mode=="reverse" else 60
                check(path.read_bytes()[25:25+n*6400]==base[:n*6400],path)
                if mode=="reverse":
                    check(np.array_equal(frames[74],frames[0]),path)
    print("Input check OK: 75 original hashes and 15 extended sequences.",flush=True)


def verify80(folder, txt):
    log = (folder/"simulation.log").read_text(errors="replace")
    check(re.search(r"Model Simulation Time\s*=\s*4(?:\.0+)? sec",log),folder)
    raw = (folder/"results/spk_MT1CDS.dat").read_bytes()
    sig,version,x,y,d = struct.unpack("<ifiii",raw[:20])
    check(sig==206661989 and (x,y,d)==(80,80,8) and len(raw)>20,folder)
    t,n = np.frombuffer(raw,"<i4",offset=20).reshape(-1,2).T
    check(((t>=0)&(t<4000)&(n>=0)&(n<51200)).all(),folder)
    counts = np.bincount(t//50*51200+n,minlength=80*51200).reshape(80,51200)
    lines = txt.read_bytes().splitlines()
    check(len(lines)==80,txt)
    for line,row in zip(lines,counts):
        check(np.array_equal(np.fromstring(line,sep=" "),row),txt)
    a = counts.reshape(80,8,80,80)[:,:,22:57]
    totals = a.sum((2,3))
    vector = (a*Z[None,:,None,None]).sum(1)
    strength = a.sum(1)
    coverage = ((strength>0)&(abs(vector)>=0.6*strength-1e-12)).mean((1,2))
    return totals,coverage,dict(network_seed=int(re.search(r"Random Seed:\s+(\d+)",log)[1]),
        spikes=len(t), last_ms=int(t.max()),zero_bins=int((counts.sum(1)==0).sum()),
        spike_sha256=pilot.digest(folder/"results/spk_MT1CDS.dat"),response_sha256=pilot.digest(txt))


def timing(group,base,k,mode):
    p = (group/Z[k]).real
    ref = (base/Z[k]).real[10:]
    b = np.median(ref)
    amp = p[25:45].mean()-b
    check(amp>0,"non-positive steady projection")
    q = (p-b)/amp
    th = np.percentile(ref,95)
    result = dict(onset=delay(p[15:45]>th),threshold=float(th),steady=float(amp),
                  initial_hits=int((abs(np.angle(group[25:45]/Z[k],deg=True))<=22.5).sum()),
                  recovery=None,to50=None,to10=None,switch=None,reverse_hits=None)
    if mode=="stop":
        result.update(recovery=delay(p[45:]<=th),to50=delay(abs(q[45:])<=.5),
                      to10=delay(abs(q[45:])<=.1))
    else:
        hit = (abs(np.angle(group[45:]/(-Z[k]),deg=True))<=22.5)&(q[45:]<=-.5)
        result.update(switch=delay(hit),reverse_hits=int(hit[-20:].sum()))
    return result,q


def extended(run,binary):
    summary,metrics = {},[]
    for seed in REF:
        for name,k,mode,frames in patterns(seed):
            folder = run/str(seed)/name
            print("Timing",seed,name,flush=True)
            (folder/"input").mkdir(parents=True)
            stim = folder/"input/grating_3speed_object.dat"
            pilot.write_stimulus(stim,frames,80)
            txt = pilot.simulate(folder,binary,NET.resolve(),80)
            totals,coverage,audit = verify80(folder,txt)
            group = totals@Z/2800
            if k is None:
                base = group
                q = [None]*80
            else:
                m,q = timing(group,base,k,mode)
                metrics.append(dict(texture=seed,mt=k,mode=mode,**m))
            save(folder/"frames.csv",[dict(frame=i,vx=g.real,vy=g.imag,coverage=coverage[i],
                 normalized=q[i],**{f"mt{j}":int(v) for j,v in enumerate(totals[i])})
                 for i,g in enumerate(group)])
            summary[f"{seed}/{name}"] = dict(frames=80,input_sha256=pilot.digest(stim),**audit)
    save(run/"timing.csv",metrics)
    dump(run/"summary.json",summary)


def repeat(run,binary):
    subprocess.run([sys.executable,str(HERE/"c0_pilot.py"),str(run),"--binary",str(binary),
                    "--network",str(NET),"--full","--seed","42"],check=True)
    info,base = load(run/"summary.json"),load(REF[42]/"summary.json")
    check(set(info)==set(base) and all(x["input_sha256"]==base[n]["input_sha256"]
          for n,x in info.items()),"different input")
    subprocess.run([sys.executable,str(HERE/"analyze_c0_calibration.py"),str(run),
                    "--out",str(run/"metrics")],check=True)


def combine(batch,runs):
    files = [batch/"baseline"]+[r/"metrics" for r in runs[:2]]
    stats = []
    for f in files:
        stats.append({r["speed"]:r for r in rows(f/"speeds.csv") if r["kind"]=="all"})
    seeds = [{r["case"]:r["network_seed"] for r in rows(f/"audit.csv")} for f in files]
    results = []
    for v in stats[0]:
        for field in ("coverage","within22","correct_all","median_deg","p90_deg","over60","frame_hits"):
            a,b,c = [float(s[v][field]) for s in stats]
            results.append(dict(speed=v,metric=field,r01=a,r02=b,r03=c,
                                mean=np.mean([a,b,c]),sample_sd=np.std([a,b,c],ddof=1)))
    save(batch/"repeat_comparison.csv",results)
    return [name for name in seeds[0] if len({x[name] for x in seeds})<3]


def execute(binary):
    os.environ["LD_LIBRARY_PATH"] = f"/usr/local/cuda-11.4/lib64:{CARL}:{CARL}/tools/visual_stimulus:/usr/local/lib"
    check(pilot.digest(binary)==BINARY_SHA and pilot.digest(NET)==NET_SHA,"binary/network SHA")
    ldd = subprocess.check_output(["ldd",str(binary)],text=True)
    check("not found" not in ldd and all(any(x in line and "/usr/local/cuda-11.4/lib64/" in line
          for line in ldd.splitlines()) for x in ("libcudart.so","libcurand.so")),"ldd CUDA selection")
    for path,sha in [(CARL/"libcarlsim.so.6.1.0","2ba413ce1f798cd8cd061ba8eca05249f13d6dd565ef4c2f5390ec2bb6945c3c"),
                     (CARL/"tools/visual_stimulus/libcarlsim-visual-stimulus.so","aa603d0fa5487765411139b973234d4ee1b5641152f37794feee15aa8285f3b4")]:
        check(pilot.digest(path)==sha and any(str(path.resolve())==str(Path(line.split("=>")[1].split()[0]).resolve())
              for line in ldd.splitlines() if "libcarlsim" in line and "=>" in line),path)
    check(shutil.disk_usage(RUNS).free>2*1024**3,"less than 2 GiB free")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    batch = ROOT/"output/v1mt_submission"/("stage1-"+stamp+"-"+str(os.getpid()))
    batch.mkdir(parents=True)
    print("BATCH",batch,flush=True)
    (batch/"ldd.txt").write_text(ldd)
    gpu = subprocess.check_output(["nvidia-smi"],text=True)
    (batch/"gpu.txt").write_text(gpu)
    dump(batch/"environment.json",dict(host=socket.gethostname(),python=sys.version,numpy=np.__version__,
         command=sys.argv,cwd=str(ROOT),ld_library_path=os.environ["LD_LIBRARY_PATH"],
         scripts={f.name:pilot.digest(f) for f in HERE.glob("*.py")}))
    subprocess.run([sys.executable,str(HERE/"analyze_c0_calibration.py"),str(REF[42]),
                    "--out",str(batch/"baseline")],check=True)
    runs = []
    for label,num in [("rgb-25cases-seed42",2),("rgb-25cases-seed42",3),("rgb-stop-reverse-80",1)]:
        run = RUNS/f"{stamp}__synthetic-motion__c0__{label}__r{num:02}"
        check(not run.exists(),run)
        start = now()
        print("START",run,flush=True)
        is_timing = num==1
        try:
            if is_timing:
                run.mkdir()
                extended(run,binary)
            else:
                repeat(run,binary)
        except BaseException:
            (batch/f"failed-{num}.txt").write_text(traceback.format_exc())
            raise
        manifest = dict(run_id=run.name,method_id="C0",pipeline_stage="P1_m0_offline",
            parent_run_id=REF[42].name,source_runs=[p.name for p in REF.values()] if is_timing else [REF[42].name],
            status="completed",start=start,end=now(),host=socket.gethostname(),operator=os.getenv("USER"),
            changed_factors="motion after frame 44, paired within texture and direction" if is_timing else "network rerun",
            controlled_factors="same loader, weights, grid and 50 ms bins",batch=str(batch),
            binary=str(binary),binary_sha256=BINARY_SHA,network=str(NET),network_sha256=NET_SHA,
            frames_per_case=80 if is_timing else 60,bin_ms=50,layout="direction,y,x;8x80x80",
            acceptance="DAT/TXT equal, complete duration; report missing timing events and direction errors",
            exit_code=0)
        dump(run/"manifest.yaml",manifest)
        save(run/"artifacts.csv",[dict(file=str(p.relative_to(run)),bytes=p.stat().st_size,sha256=pilot.digest(p))
             for p in run.rglob("*") if not p.is_symlink() and p.is_file() and p.name in
             ("grating_3speed_object.dat","response.txt","spk_MT1CDS.dat")])
        runs.append(run)
    duplicates = combine(batch,runs)
    dump(batch/"complete.json",dict(runs=list(map(str,runs)),new_cases=65,new_frames=4200,
                                    same_case_network_seed_collisions=duplicates))
    archive = batch.with_suffix(".zip")
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for root in [batch]+runs:
            for path in root.rglob("*"):
                if not path.is_symlink() and path.is_file() and path.suffix in (".csv",".json",".yaml",".log",".txt") and path.name!="response.txt":
                    z.write(path,str(path.relative_to(ROOT)))
    print("CHECK SEED COLLISIONS",duplicates,flush=True)
    print("DONE: 65 cases, 4200 frames. RETURN",archive,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binary",type=Path,default=DEFAULT_BIN)
    cli.add_argument("--check-inputs",action="store_true")
    args = cli.parse_args()
    preflight()
    if not args.check_inputs:
        execute(args.binary.resolve())

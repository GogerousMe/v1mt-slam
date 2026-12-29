"""C0 E2 pilot for KAIST. Run the bundled pyz from the project root."""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile
from collections import Counter

SRC = Path(__file__).resolve().parent
ROOT = Path.cwd()
M0 = SRC/"scripts/m0"
WORK = SRC.parent
PY = sys.executable
MT = ROOT/".c0-sm86.Smoiegyj/LoadSimulation"
CARL = Path.home()/"git/CARLsim6"
NET = CARL/"projects/v1mt_wyq/v1toCDS1netwrok_80x80.dat"
PACKAGES = "build-essential cmake pkg-config libeigen3-dev libgoogle-glog-dev libgflags-dev libceres-dev libopencv-dev python3-numpy python3-opencv".split()


def check(ok, msg):
    if not ok:
        raise RuntimeError(str(msg))


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for s in iter(lambda:f.read(1024*1024),b""):
            h.update(s)
    return h.hexdigest()


def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(p, rows):
    with p.open("x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dump(p, data):
    with p.open("x") as f:
        json.dump(data,f,indent=2,ensure_ascii=False)


def run(*cmd,cwd=WORK,env=None,log=None):
    cmd = list(map(str,cmd))
    print("+",*cmd,flush=True)
    with (WORK/"commands.jsonl").open("a") as f:
        print(json.dumps(dict(cwd=str(cwd),args=cmd)),file=f)
    if log:
        with log.open("x") as stream:
            rc=subprocess.call(cmd,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if rc:
            print(log.read_text(errors="replace")[-2400:])
        check(rc==0,f"exit {rc}: {log}")
    else:
        subprocess.run(cmd,cwd=cwd,env=env,check=True)


def configure(path,mask=None):
    text = (SRC/"config/KAIST.yaml").read_text(encoding="utf8")
    changes={"sys_config.enable_visual_update":1,"sys_config.enable_plane_update":1,
             "sys_config.enable_dynamic_mask":int(mask is not None),
             "diagnostics.enable_frontend_csv":1,"diagnostics.enable_feature_trace_csv":1,
             "dynamic_mask.manifest":json.dumps(str(mask) if mask else "",ensure_ascii=False)}
    for key,value in changes.items():
        text,n = re.subn("^"+re.escape(key)+":.*$",lambda m:key+": "+str(value),text,flags=re.M)
        check(n==1,key)
    path.write_text(text,encoding="utf8")


def build(jobs):
    builddir=WORK/"build"
    run("cmake","-S",SRC,"-B",builddir,"-DCMAKE_BUILD_TYPE=Release")
    run("cmake","--build",builddir,"--parallel",jobs)
    binary=builddir/"RunKAISATData"
    run("ldd",binary,log=WORK/"slam-ldd.txt")
    check("not found" not in (WORK/"slam-ldd.txt").read_text(),"SLAM missing library")
    return binary


def find_data(arg):
    if arg:
        p=Path(arg).expanduser().resolve()
    else:
        found=set()
        for base in [ROOT,ROOT.parent,ROOT.parent/"data",Path("/data"),Path("/media/superuser/LXM1"),Path.home()]:
            for suffix in ("urban31-gangnam","urban31/urban31-gangnam","KAIST/urban31/urban31-gangnam",
                           "SLAM数据/KAIST/urban31/urban31-gangnam","datasets/KAIST/urban31/urban31-gangnam"):
                if (base/suffix/"sensor_data/data_stamp.csv").is_file():
                    found.add((base/suffix).resolve())
        print("KAIST candidates:",list(map(str,found)))
        check(len(found)==1,"Specify --dataset /absolute/path/to/urban31-gangnam (KAIST sequence root)")
        p=found.pop()
    for name in ["encoder","xsens_imu","gps","data_stamp"]:
        f=p/"sensor_data"/(name+".csv")
        check(f.is_file() and f.stat().st_size>0,f)
    check((p/"image/stereo_left").is_dir(),p/"image/stereo_left")
    return p


def mt_environment(binary):
    check(sha(binary)=="725417b9956c4c9b9dbc1ebb2dbe2f952f7b6407b0da6e71ab9f6c1be34a47e0",binary)
    check(sha(NET)=="4b5f28f58848e49ae09c7e10418576baa8901974ae59a438fe30f340fc93264f",NET)
    env=dict(os.environ,LD_LIBRARY_PATH=f"/usr/local/cuda-11.4/lib64:{CARL}:{CARL}/tools/visual_stimulus:/usr/local/lib")
    run("ldd",binary,env=env,log=WORK/"mt-ldd.txt")
    libs=(WORK/"mt-ldd.txt").read_text()
    check("not found" not in libs and all(any(x in l and y in l for l in libs.splitlines())
          for x,y in [("libcudart","/cuda-11.4/"),("libcurand","/cuda-11.4/"),("libcarlsim.so",str(CARL)),("libcarlsim-visual",str(CARL))]),"Inspect mt-ldd.txt")
    return env


def slam(binary,folder,dataset,n,enabled):
    import numpy as np
    (folder/"result").mkdir()
    log=folder/"run.log"
    run(binary,folder/"KAIST.yaml",dataset,n,cwd=folder,log=log)
    text=log.read_text(errors="replace")
    check("visual_update=ON plane_update=ON dynamic_mask="+("ON" if enabled else "OFF") in text,log)
    lines=[l for l in text.splitlines() if "[SystemSummary]" in l or "[RunSummary]" in l]
    stats={k:int(v) for k,v in re.findall(r"(\w+)=(\d+)\b"," ".join(lines))}
    print(folder.name,stats)
    check(stats["loaded_images"]==n and stats["initialized"]==1 and stats["visual_frames"]>0,log)
    traj=folder/"result/trajectory.txt"
    a=np.loadtxt(traj,ndmin=2)
    check(len(a)>1 and a.shape[1]==5 and np.isfinite(a).all(),traj)
    ft=read(folder/"result/frontend_stats.csv")
    check(len(ft)==stats["visual_frames"] and (folder/"result/feature_trace.csv").stat().st_size>150,log)
    if enabled:
        check(stats["mask_missing_frames"]==0 and stats["mask_matched_frames"]==len(ft),log)
    if (dataset/"global_pose.csv").is_file():
        try:
            run(PY,SRC/"scripts/evaluate_trajectory.py",traj,dataset/"global_pose.csv","--output-dir",folder/"evaluation",log=folder/"evaluation.log")
        except RuntimeError:
            print("Reference evaluation unavailable, inspect evaluation.log")
    dump(folder/"diagnostics.json",stats)
    return [r["timestamp"] for r in ft],stats


def masks(folder,dataset,config,n,mt,env):
    prep=folder/"prepared"
    mf=prep/"frame_manifest.csv"
    idx=prep/"mt_index"
    mask=folder/"mask"
    response=folder/"mt/kaist/response.txt"
    def call(script,*args,**kw):
        run(PY,M0/(script+".py"),*args,**kw)
    call("prepare_kaist_v1mt",dataset,prep,"--max-frames",n)
    frames=read(mf)
    ts=[int(r["camera_timestamp_ns"]) for r in frames]
    check(len(frames)==n and ts==sorted(set(ts)),mf)
    call("export_ego_motion",dataset,mf,prep/"odom_delta.csv","--config",config)
    call("build_camera_motion",prep/"odom_delta.csv",prep/"camera_motion.csv","--config",config)
    call("c0_pilot",folder/"mt","--manifest",mf,"--binary",mt,"--network",NET,env=env)
    sim=(response.parent/"simulation.log").read_text(errors="replace")
    duration=re.search(r"Model Simulation Time\s*=\s*([\d.]+) sec",sim)
    check(duration and abs(float(duration[1])-n*.05)<.001,"Unexpected MT simulated duration")
    call("index_mt_spikes",response,mf,idx)
    audit=json.loads((idx/"mt_index_summary.json").read_text())
    check(audit["frame_count_match"] and audit["invalid_rows"]==0,audit)
    call("generate_full_slam_masks",response,idx/"mt_index.csv",mf,prep/"camera_motion.csv",mask,
         "--config",config,"--mask-residual","direction","--motion-frame-offset",0,
         "--warmup-frames",10,"--min-strength",1,"--min-confidence",.6,
         "--max-abs-yaw-rad",.005,"--dynamic-threshold",.5,"--min-translation-m",.01,"--foe-radius-px",1.5)
    manifest=mask/"mask_manifest.csv"
    entries=read(manifest)
    check([int(r["camera_timestamp_ns"]) for r in entries]==ts,manifest)
    save(folder/"mask_hashes.csv",[dict(timestamp=r["camera_timestamp_ns"],file=r["mask_file"],
         sha256=sha(mask/r["mask_file"])) for r in entries])
    return frames,entries


def annotate(folder,dataset,frames,entries,start):
    import cv2
    import numpy as np
    out=folder/"pilot"
    for d in ("context","images","predictions"):
        (out/d).mkdir(parents=True)
    labels=[]
    chosen={start+i*100//30 for i in range(30)}
    for i in range(start-10,start+110):
        r=frames[i]
        ts=r["camera_timestamp_ns"]
        raw=cv2.imread(str(dataset/r["source_image"]),cv2.IMREAD_UNCHANGED)
        check(raw is not None and raw.shape==(560,1280) and raw.dtype==np.uint8,r)
        bgr=cv2.cvtColor(raw,cv2.COLOR_BayerRG2BGR)
        check(cv2.imwrite(str(out/"context"/f"{i:05d}.jpg"),cv2.resize(bgr,(800,350))),ts)
        if i in chosen:
            name=ts+".png"
            check(cv2.imwrite(str(out/"images"/name),bgr),ts)
            prediction=folder/"mask"/entries[i]["mask_file"]
            shutil.copyfile(prediction,out/"predictions"/name)
            labels.append(dict(sequence=dataset.name,split="dev",frame_index=i,camera_timestamp_ns=ts,
                  source=r["source_image"],file=name,sha256=sha(out/"images"/name),label_version="v1"))
    save(out/"frames.csv",labels)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--install",action="store_true",help="Install missing Ubuntu build dependencies with apt")
    cli.add_argument("--build-only",action="store_true")
    cli.add_argument("--dataset",default=os.getenv("KAIST_DATASET"))
    cli.add_argument("--frames",type=int,default=400)
    cli.add_argument("--start",type=int,default=None)
    cli.add_argument("--jobs",type=int,default=2)
    cli.add_argument("--binary",type=Path,default=MT)
    args=cli.parse_args()
    check(args.jobs>0 and args.frames>=140 and args.frames%20==0,"frames >=140, multiple of 20")
    start=args.start if args.start is not None else args.frames-110
    check(20<=start<=args.frames-110,"start needs ten context frames each side and warmup")
    if args.install:
        missing=[p for p in PACKAGES if subprocess.run(["dpkg-query","-W","-f="+chr(36)+"{Status}",p],
             stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True).stdout.strip()!="install ok installed"]
        if missing:
            print("Ubuntu packages to install:",missing)
            prefix=["sudo"] if os.geteuid()!=0 else []
            run(*prefix,"apt-get","update")
            run(*prefix,"apt-get","install","--no-install-recommends","--no-remove",*missing)
    if args.build_only:
        print("Built",build(args.jobs))
        return
    import cv2
    import numpy as np
    data=find_data(args.dataset)
    mt=args.binary.resolve()
    env=mt_environment(mt)
    check(shutil.disk_usage(ROOT).free>3*1024**3+args.frames*300000,"Insufficient free space")
    binary=build(args.jobs)
    stamp=datetime.datetime.now().strftime("%Y%m%d_%H%M")
    group=WORK.name.lower().replace("_","-")
    b,c=[ROOT/"experiments/runs"/f"{stamp}__kaist-urban31__{key}__{group}__r01" for key in ("b0","c0")]
    b.mkdir(parents=True)
    c.mkdir(parents=True)
    configure(b/"KAIST.yaml")
    t1,s1=slam(binary,b,data,args.frames,False)
    frames,entries=masks(c,data,b/"KAIST.yaml",args.frames,mt,env)
    configure(c/"KAIST.yaml",c/"mask/mask_manifest.csv")
    t2,s2=slam(binary,c,data,args.frames,True)
    check(t1==t2,"B0/C0 timestamps differ")
    annotate(c,data,frames,entries,start)
    stats=Counter(r["status"] for r in read(c/"mask/frames.csv"))
    sampled=[entries[int(r["frame_index"])] for r in read(c/"pilot/frames.csv")]
    usable=sum(int(r["static_pixels"])+int(r["dynamic_pixels"])>0 for r in sampled)
    active=sum(int(r["dynamic_pixels"])>0 for r in sampled)
    alerts=[]
    if not stats["ok"]: alerts.append("no usable motion frames")
    if not usable: alerts.append("all annotation samples UNKNOWN; check motion gates")
    if not active: alerts.append("no predicted motion on annotation samples; retain for review")
    if not s2["dynamic_discarded_features"]: alerts.append("no actual feature removals")
    if not min(s1["visual_ekf_updates"],s2["visual_ekf_updates"]): alerts.append("no visual updates in at least one run")
    if s1["missing_images"] or s2["missing_images"]: alerts.append("incomplete source sequence")
    summary=dict(dataset=str(data),B0=s1,C0=s2,frames=args.frames,annotation_start=start,
                 mask_status=stats,samples_with_classification=usable,samples_with_predicted_motion=active,
                 warnings=alerts,python=sys.version,opencv=cv2.__version__,numpy=np.__version__,
                 binary_sha256=sha(binary),mt_sha256=sha(mt),network_sha256=sha(NET),args=sys.argv,
                 source_sha256={str(f.relative_to(SRC)):sha(f) for f in SRC.rglob("*") if f.is_file() and f.suffix!=".pyc"})
    dump(WORK/"summary.json",summary)
    for folder,key,parent in [(b,"B0",None),(c,"C0",b.name)]:
        dump(folder/"manifest.yaml",dict(run_id=folder.name,parent_run_id=parent,method_id=key,
             status="completed",pipeline_stage="P3_frontend",batch=str(WORK),dataset=str(data),
             changed_factors="mask enabled" if parent else "baseline",config_sha256=sha(folder/"KAIST.yaml"),
             frames=args.frames,split="dev",warnings=alerts))
    ret=WORK/"return.zip"
    with zipfile.ZipFile(ret,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for f in WORK.iterdir():
            if f.is_file() and f!=ret:
                z.write(f,f.name)
        for root,prefix in [(b,"B0"),(c,"C0")]:
            for p in root.rglob("*"):
                if p.is_symlink() or not p.is_file(): continue
                rel=p.relative_to(root)
                if rel.parts[0]=="pilot" or (p.suffix in (".csv",".json",".yaml",".log",".txt") and p.name!="response.txt"):
                    z.write(p,prefix+"/"+rel.as_posix())
    print("MASK STATUS",stats,"REVIEW",alerts)
    print("DONE - RETURN",ret)


if __name__=="__main__":
    main()

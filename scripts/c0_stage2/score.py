"""Score an unpacked E2 pilot against independently annotated 0,1,2 PNGs."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np


def png(p):
    try:
        from PIL import Image
        a=np.array(Image.open(p))
    except ImportError:
        import cv2
        a=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
    if a is None or a.ndim!=2 or not np.isin(a,[0,1,2]).all():
        raise ValueError(f"Expected 0/1/2 PNG: {p}")
    return a


def table(y,p):
    return np.bincount(3*y+p,minlength=9).reshape(3,3)


def metrics(t):
    tp,fp,fn,tn=map(int,[t[2,2],t[1,2],t[2,:2].sum(),t[1,:2].sum()])
    def ratio(a,b):
        return float(a/b) if b else None
    valid=tp+fp+fn+tn
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,ignored=int(t[0].sum()),valid=valid,
                precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),
                iou=ratio(tp,tp+fp+fn),static_false_positive=ratio(fp,fp+tn),
                unknown=ratio(t[1:,0].sum(),valid),coverage=ratio(t[1:,1:].sum(),valid))


def score(root,labels):
    pilot=root/"C0/pilot"
    def read(p):
        with p.open(newline="",encoding="utf-8-sig") as f:
            yield from csv.DictReader(f)
    traces={}
    for method in ["B0","C0"]:
        groups=defaultdict(list)
        for r in read(root/method/"result/feature_trace.csv"):
            groups[round(float(r["timestamp"])*1e6)].append(r)
        traces[method]=groups
    totals=defaultdict(lambda:np.zeros((3,3),dtype=np.int64))
    report={}
    outside={"B0":0,"C0":0}
    for row in read(pilot/"frames.csv"):
        name=row["file"]
        y=png(labels/name)
        p=png(pilot/"predictions"/name)
        if y.shape!=p.shape or name in report:
            raise ValueError(name)
        count=table(y.ravel(),p.ravel())
        report[name]=metrics(count)
        totals["pixels"]+=count
        ts=int(row["camera_timestamp_ns"])/1000
        for method,groups in traces.items():
            keys=[k for k in groups if abs(ts-k)<=10]
            if len(keys)!=1:
                raise ValueError(f"{method} missing/ambiguous trace {name}")
            for r in groups[keys[0]]:
                x,v=[int(math.copysign(math.floor(abs(a)+.5),a)) for a in (float(r["x"]),float(r["y"]))]
                if not (0<=v<y.shape[0] and 0<=x<y.shape[1]):
                    outside[method]+=1
                    continue
                pred=p[v,x] if method=="B0" else (2 if r["decision"]=="discard_dynamic" else 1)
                group="fixed_B0_mask" if method=="B0" else "actual_C0_decision"
                for suffix in ("", "_new" if int(r["is_new"]) else "_history"):
                    totals[group+suffix][y[v,x],pred]+=1
    return dict(aggregate={k:metrics(t) for k,t in totals.items()},by_frame=report,
                outside_image_excluded=outside)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("labels",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    result=score(args.root,args.labels)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result["aggregate"],indent=2))

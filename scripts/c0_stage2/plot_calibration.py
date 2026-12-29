"""Render calibration summaries from the audited CSV files; no plotting dependency."""
from pathlib import Path
import csv
import io
import zipfile
import numpy as np

root=Path(__file__).resolve().parents[2]/"output/v1mt_submission"
data=root/"seed42_43_44_verified"
out=root/"stage1_final"
z=zipfile.ZipFile(root/"stage1-20261228_1834-391182.zip")
rows=list(csv.DictReader((data/"confusion.csv").open()))
speeds=[d for d in csv.DictReader((data/"speeds.csv").open()) if d["seed"]==d["kind"]=="all"]
ink="#16324a"
blue="#185c95"
green="#007d72"
orange="#b45309"


def begin(h):
    svg.clear()
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 {h}" width="1320" height="{h}"><rect width="100%" height="100%" fill="white"/>')


def text(x,y,s,size=16,color=ink,anchor="middle"):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-family="Arial,Microsoft YaHei,sans-serif">{s}</text>')


def line(pts,c,w=2):
    svg.append('<polyline points="'+' '.join(f"{x},{y}" for x,y in pts)+f'" stroke="{c}" fill="none" stroke-width="{w}"/>')


def finish(name):
    (out/name).write_text("\n".join(svg+["</svg>"]),encoding="utf8")


svg=[]
begin(850)
for b,lev in enumerate(["frame","grid"]):
    y=35+b*410
    text(35,y,["A   群体方向 · 每行 60 个稳态帧","B   逐格方向 · 每行 168,000 个格点时刻，含未判定"][b],22,ink,"start")
    for j,v in enumerate(["0.5","1","2"]):
        x=60+j*435
        text(x+180,y+36,v+" px / 帧",18)
        for i in range(8):
            group=[d for d in rows if d["level"]==lev and d["speed"]==v and int(d["mt"])==i]
            values=[sum(int(r[k]) for r in group) for k in ["mt"+str(k) for k in range(8)]+["unknown"]]
            text(x-17,y+92+i*36,i,15)
            for k,n in enumerate(values):
                a=x+k*40
                top=y+70+i*36
                if i==0: text(a+19,y+60,k if k<8 else "U",15)
                pct=n/sum(values)*100
                c=orange if k==8 else blue
                opacity=min(1,pct/(100 if b==0 else 30))
                svg.append(f'<rect x="{a}" y="{top}" width="39" height="35" fill="{c}" fill-opacity="{.04+.96*opacity}"/>')
                text(a+19,top+23,f"{pct:.1f}" if pct else "0",13,"white" if opacity>.65 else ink)
text(660,829,"行 = 真实 MT 编号，列 = 预测 MT 编号，U = 未判定。数值为行百分比，格点与群体颜色分别缩放。",16)
finish("confusion.svg")
begin(480)
for j,(label,key,limit,c) in enumerate([("可靠覆盖率 (%)","coverage",45,blue),("可靠格点误差中位数 (°)","median_deg",50,orange),("全区正确且可靠 (%)","correct_all",24,green)]):
    x=65+435*j
    text(x+165,45,label,21)
    for i in range(4):
        y=370-90*i
        text(x-10,y+6,f"{limit*i/3:.1f}",15,ink,"end")
        line([(x,y),(x+335,y)],"#d8e3eb",1)
    pts=[]
    for i,d in enumerate(speeds):
        v=float(d[key])*(1 if j==1 else 100)
        a=x+30+i*140
        y=370-v/limit*270
        pts.append((a,y))
        text(a,400,d["speed"],17)
        text(a,y-17,f"{v:.2f}",18,c)
        svg.append(f'<circle cx="{a}" cy="{y}" r="5" fill="{c}"/>')
    line(pts,c,3)
text(660,455,"输入位移 (px / 帧)  ·  合并三种纹理，每个速度 480 个稳态帧。连线只连接已测试条件。",17)
finish("speed.svg")
begin(510)
for j,(name,title,offset) in enumerate([("stop","开始运动",15),("stop","停止运动",45),("reverse","运动反向",45)]):
    traces=[]
    for n in z.namelist():
        if n.endswith("_"+name+"/frames.csv"):
            traces.append([float(r["normalized"]) for r in csv.DictReader(io.StringIO(z.read(n).decode()))])
    assert len(traces)==6
    x=64+435*j
    text(x+170,42,title,22)
    for t in [-1,-.5,0,.5,1]:
        y=245-122*t
        line([(x,y),(x+340,y)],"#a5b4c3" if t==0 else "#e1e9ef",1)
        text(x-8,y+5,t,15,ink,"end")
    for dt in [-5,0,5,10,15]:
        a=x+(dt+5)*17
        text(a,429,dt,15)
        if dt==0: line([(a,74),(a,406)],"#8396aa",1)
    for r in traces+[np.median(traces,axis=0)]:
        line([(x+(dt+5)*17,245-122*r[offset+dt]) for dt in range(-5,16)],
             green if isinstance(r,np.ndarray) else "#a8c9d3",3 if isinstance(r,np.ndarray) else 1)
text(660,477,"事件相对帧号  ·  纵轴为沿初始方向的归一化投影。浅线为 6 组条件，深线为逐帧中位数。",17)
finish("timing.svg")

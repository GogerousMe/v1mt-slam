"""Flow resolution controls on the two fixed 1644 VIODE runs."""
import csv
import json
import tempfile
import zipfile
from pathlib import Path
from collections import deque
import numpy as np

Y,X=np.indices((80,80),dtype=float)
THETA=np.radians(np.array([0,-45,-90,-135,180,135,90,45],np.float32))[:,None,None]
METHODS=('baseline','time2','time3','space3')


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def pool(history):
    a=history[-1]
    p=np.pad(a,((0,0),(1,1),(1,1)))
    return [a,a+history[-2],a+history[-2]+history[-3],
            sum(p[:,i:i+80,j:j+80] for i in range(3) for j in range(3))]


def mt_score(a,m):
    tx,ty,tz=[float(m['camera_t'+k+'_m']) for k in 'xyz']
    fx,fy=376*80/752,376*51/480
    cx,cy=40.,39.5
    dx=(X-cx)*tz-fx*tx
    dy=(Y-cy)*tz-fy*ty
    valid=np.hypot(dx,dy)>1e-9
    if abs(tz)>1e-9:
        valid &= np.hypot(X-(cx+fx*tx/tz),Y-(cy+fy*ty/tz))>=1.5
    s=a.sum(0)
    u=(a*np.cos(THETA)).sum(0)
    v=(a*np.sin(THETA)).sum(0)
    c=np.divide(np.hypot(u,v),s,out=np.zeros_like(s),where=s>0)
    valid &= (s>=1)&(c>=.6)
    err=1-np.cos(np.arctan2(v,u)-np.arctan2(dy,dx).astype(np.float32))
    return np.where(valid,err,-1)[14:65]


def flow_score(g,prev,ind,m,mode="full"):
    # Blur-only control and native low resolution, with the same 15-sample window.
    # Return displacements in original pixels at the same corner coordinates.
    import cv2
    if mode!="full":
        g,prev=[cv2.resize(im,(80,51),interpolation=cv2.INTER_AREA) for im in (g,prev)]
        if mode=="restored":
            g,prev=[cv2.resize(im,(752,480),interpolation=cv2.INTER_LINEAR) for im in (g,prev)]
    field=-cv2.calcOpticalFlowFarneback(g,prev,None,.5,3,15,3,5,1.2,0)
    if mode=="native":
        field*=np.array([752/80,480/51],np.float32)
        field=cv2.resize(field,(752,480),interpolation=cv2.INTER_NEAREST)
    flow=field[ind]
    tx,ty,tz=[float(m['camera_t'+k+'_m']) for k in 'xyz']
    dx=(ind[1].astype(np.float32)-376)*tz-376*tx
    dy=(ind[0].astype(np.float32)-240)*tz-376*ty
    mag=np.hypot(flow[:,0],flow[:,1])
    norm=np.hypot(dx,dy)
    valid=(mag>=.5)&(norm>1e-9)
    if abs(tz)>1e-9:
        valid &= norm/abs(tz)>=1.5*752/80
    dot=dx*flow[:,0]+dy*flow[:,1]
    return np.where(valid,1-dot.astype(float)/np.maximum(norm*mag,1e-20),-1)


def counts(y,s,t):
    pred=s.astype(float)>=t
    return [int(np.sum((y==label)&flag)) for label,flag in
            [(2,pred),(1,pred),(2,~pred),(1,~pred)]]


def collect(r):
    import cv2
    tables=[read(r/k) for k in ('frames.csv','motion.csv','idx/mt_index.csv',
                               'mask/frames.csv','per_frame.csv')]
    if any(len(a)!=400 for a in tables):
        raise ValueError(r)
    history=deque(maxlen=3)
    chunks=[]
    with (r/'mt/kaist/response.txt').open('rb') as stream:
        for i,(f,m,x,b,d) in enumerate(zip(*tables)):
            if not (int(f['frame_index'])==int(x['frame_index'])==int(m['frame_index'])==
                    int(b['frame_index'])==int(d['frame'])==i and
                    f['camera_timestamp_ns']==x['camera_timestamp_ns']==b['camera_timestamp_ns']):
                raise ValueError(i)
            if i<8:
                continue
            stream.seek(int(x['byte_offset']))
            a=np.fromstring(stream.read(int(x['byte_length'])),sep=' ',dtype=np.float32).reshape(8,80,80)
            a[:,:14]=0
            a[:,65:]=0
            history.append(a)
            if i<9:
                continue
            g=cv2.imread(str(r/f['gray']),0)
            if i==9:
                prev=g
                continue
            pts=cv2.goodFeaturesToTrack(g,200,.01,20)
            xy=np.round(pts.reshape(-1,2)).astype(int) if pts is not None else np.empty((0,2),int)
            ind=xy[:,1],xy[:,0]
            y=cv2.imread(str(r/f['gt']),0)[ind]
            if b['status']=='ok':
                scores=[cv2.resize(mt_score(h,m),(752,480),interpolation=cv2.INTER_NEAREST)[ind]
                        for h in pool(history)]
                scores.extend(flow_score(g,prev,ind,m,mode) for mode in ("full","restored","native"))
            else:
                scores=[np.full(len(y),-1.)]*7
            for name,s in [('mt',scores[0]),('flow',scores[4])]:
                if counts(y,s,.5)!=[int(d[name+'_corner_'+k]) for k in ('tp','fp','fn','tn')]:
                    raise ValueError(('baseline mismatch',r.name,i,name))
            chunks.append(np.column_stack([np.full(len(y),i),y]+scores))
            prev=g
    return np.concatenate(chunks).T


def calibrate(s,limit):
    # Smallest nonnegative cutoff satisfying the budget, never split ties.
    valid=np.sort(s[s>=0].astype(float))
    if len(valid)<=limit:
        return 0.
    return float(np.nextafter(valid[-limit-1],np.inf))


def main():
    base=Path('output/v1mt_submission')
    base.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='viode-scale-',dir=str(base)))
    runs=[Path('experiments/runs')/f'20261229_1644__viode-parking-lot-{level}__c0__oracle-468801__r01'
          for level in (0,3)]
    names=METHODS+('flow','flow_restored','flow_native')
    ids,y,*scores=collect(runs[0])
    if np.any(y==2) or np.sum(y==1)!=49606:
        raise ValueError('unexpected calibration labels')
    thresholds={}
    for name,s in zip(names,scores):
        for limit in (865,1521,2642):
            thresholds[name,str(limit)]=calibrate(s[y==1],limit)
        thresholds[name,'original']=.5
    # Freeze all thresholds before loading high.
    high=collect(runs[1])
    with (out/'results.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['method','budget_fp','threshold','none_fp','none_fpr','tp','fp','fn','tn','precision','recall','f1','high_fpr'])
        for (name,budget),t in thresholds.items():
            j=names.index(name)
            fp0=counts(y,scores[j],t)[1]
            tp,fp,fn,tn=counts(high[1],high[2+j],t)
            w.writerow([name,budget,t,fp0,fp0/49606,tp,fp,fn,tn,tp/max(1,tp+fp),
                        tp/(tp+fn),2*tp/(2*tp+fp+fn),fp/(fp+tn)])
    with zipfile.ZipFile(out/'scale.zip','x',zipfile.ZIP_DEFLATED) as z:
        z.write(out/'results.csv','results.csv')
        z.write(__file__,'scale_1644.py')
        for r,data in zip(runs,[(ids,y,*scores),high]):
            np.savez_compressed(out/(r.name+'.npz'),frame=data[0],truth=data[1],**dict(zip(names,data[2:])))
            z.write(out/(r.name+'.npz'),r.name+'.npz')
    print('DONE - RETURN',(out/'scale.zip').resolve())


if __name__=='__main__':
    main()

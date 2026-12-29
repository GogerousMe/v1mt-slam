"""Offline response pooling ablation on the two fixed 1644 VIODE runs."""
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


def classify(a,m):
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
    return np.where(valid,1+(err>=.5).astype(np.uint8),0).astype(np.uint8)[14:65]


def metrics(a):
    tp,fp,fn,tn=map(int,[a[2,2],a[1,2],a[2,:2].sum(),a[1,:2].sum()])
    def ratio(x,y):
        return float(x/y) if y else None
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
        f1=ratio(2*tp,2*tp+fp+fn),static_fpr=ratio(fp,fp+tn),
        coverage=ratio(a[1:,1:].sum(),a[1:].sum()))


def run(r,out):
    import cv2
    frames,motion,idx,masks,orig=[read(r/k) for k in
        ['frames.csv','motion.csv','idx/mt_index.csv','mask/frames.csv','per_frame.csv']]
    if not all(len(a)==400 for a in (frames,motion,idx,masks,orig)):
        raise ValueError(r)
    history=deque(maxlen=3)
    totals={}
    with (r/'mt/kaist/response.txt').open('rb') as stream,(out/'counts.csv').open('x',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['frame','status','method','unit','tp','fp','fn','tn','coverage'])
        for i,(f,m,x,b,d) in enumerate(zip(frames,motion,idx,masks,orig)):
            if not (int(f['frame_index'])==int(x['frame_index'])==int(m['frame_index'])==int(b['frame_index'])==int(d['frame'])==i
                    and f['camera_timestamp_ns']==x['camera_timestamp_ns']==b['camera_timestamp_ns']):
                raise ValueError(i)
            stream.seek(int(x['byte_offset']))
            a=np.fromstring(stream.read(int(x['byte_length'])),sep=' ',dtype=np.float32).reshape(8,80,80)
            a[:,:14]=0
            a[:,65:]=0
            history.append(a)
            if i<10:
                continue
            gt=cv2.imread(str(r/f['gt']),0)
            gray=cv2.imread(str(r/f['gray']),0)
            ref=cv2.imread(str(r/'mask'/b['mask_file']),0)
            pts=cv2.goodFeaturesToTrack(gray,200,.01,20)
            xy=np.round(pts.reshape(-1,2)).astype(int) if pts is not None else np.empty((0,2),int)
            ind=(xy[:,1],xy[:,0])
            eligible=b['status']=='ok'
            for name,response in zip(METHODS,pool(history)):
                p=cv2.resize(classify(response,m),(752,480),interpolation=cv2.INTER_NEAREST) if eligible else np.zeros_like(gt)
                if name=='baseline' and not np.array_equal(p,ref):
                    raise ValueError(('baseline mask mismatch',i))
                for unit,y,h in [('pixel',gt,p),('corner',gt[ind],p[ind])]:
                    mat=np.bincount((3*y+h).ravel(),minlength=9).reshape(3,3)
                    v=metrics(mat)
                    if name=='baseline' and any(v[k]!=int(d['mt_'+unit+'_'+k]) for k in ('tp','fp','fn','tn')):
                        raise ValueError(('original score mismatch',unit,i))
                    w.writerow([i,b['status'],name,unit,v['tp'],v['fp'],v['fn'],v['tn'],v['coverage']])
                    for scope in (['all','eligible'] if eligible else ['all']):
                        key='/'.join((scope,unit,name))
                        totals[key]=totals.get(key,0)+mat
    report={k:metrics(v) for k,v in totals.items()}
    (out/'summary.json').write_text(json.dumps(dict(parent=r.name,metrics=report),indent=2))
    print(r.name,'baseline checked; corner scores:',{k:v for k,v in report.items() if k.startswith('all/corner')})


if __name__=='__main__':
    base=Path('output/v1mt_submission')
    base.mkdir(parents=True,exist_ok=True)
    dest=Path(tempfile.mkdtemp(prefix='viode-pool-',dir=str(base)))
    for level in (0,3):
        r=Path('experiments/runs')/f'20261229_1644__viode-parking-lot-{level}__c0__oracle-468801__r01'
        out=dest/r.name
        out.mkdir()
        run(r,out)
    with zipfile.ZipFile(dest/'pool.zip','x',zipfile.ZIP_DEFLATED) as z:
        for p in dest.glob('*/*'):
            z.write(p,p.relative_to(dest).as_posix())
    print('DONE - RETURN',(dest/'pool.zip').resolve())

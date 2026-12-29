"""Two-scale C0 diagnostic. Four independent simulations per level."""
import csv
import json
import tempfile
import zipfile
from pathlib import Path
from collections import deque
import numpy as np

import os,sys,subprocess,re,argparse,hashlib
import cv2
from contextlib import ExitStack
HERE=Path(__file__).resolve().parent
ROOT=Path.cwd()
CARL=Path.home()/'git/CARLsim6'
NET=CARL/'projects/v1mt_wyq/v1toCDS1netwrok_80x80.dat'
def digest(p,kind='sha256'):
    h=hashlib.new(kind)
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()


def simulate(r,args,n):
    env=dict(os.environ,LD_LIBRARY_PATH=f'/usr/local/cuda-11.4/lib64:{CARL}:{CARL}/tools/visual_stimulus:/usr/local/lib')
    binary=args.binary.resolve()
    if digest(binary)!='725417b9956c4c9b9dbc1ebb2dbe2f952f7b6407b0da6e71ab9f6c1be34a47e0' or digest(NET)!='4b5f28f58848e49ae09c7e10418576baa8901974ae59a438fe30f340fc93264f':
        raise ValueError('Check MT binary or network hash')
    libs=subprocess.check_output(['ldd',str(binary)],env=env,text=True)
    (r/'ldd.log').write_text(libs)
    if 'not found' in libs or not all(any(lib in line and '/cuda-11.4/lib64/' in line for line in libs.splitlines()) for lib in ('libcurand.so','libcudart.so')):
        raise ValueError('inspect ldd.log')
    def call(name,*params):
        subprocess.run([sys.executable,str(HERE/(name+'.py')),*map(str,params)],env=env,check=True)
    mf=r/'frames.csv'
    call('c0_pilot',r/'mt','--manifest',mf,'--binary',binary,'--network',NET)
    txt=r/'mt/kaist/response.txt'
    sim=(txt.parent/'simulation.log').read_text(errors='replace')
    match=re.search(r'Model Simulation Time\s*=\s*([\d.]+) sec',sim)
    if not match or abs(float(match[1])-.05*n)>.002:
        raise ValueError('unexpected model duration')
THETA=np.radians(np.array([0,-45,-90,-135,180,135,90,45],np.float32))[:,None,None]
def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def mt_score(a,m):
    h,w=a.shape[1:]
    Y,X=np.indices((h,w),dtype=float)
    tx,ty,tz=[float(m['camera_t'+k+'_m']) for k in 'xyz']
    fx,fy=376*w/752,376*h/480
    cx,cy=w/2,h/2
    dx=(X-cx)*tz-fx*tx
    dy=(Y-cy)*tz-fy*ty
    valid=np.hypot(dx,dy)>1e-9
    if abs(tz)>1e-9:
        valid &= np.hypot(X-(cx+fx*tx/tz),Y-(cy+fy*ty/tz))>=1.5*w/80
    s=a.sum(0)
    u=(a*np.cos(THETA)).sum(0)
    v=(a*np.sin(THETA)).sum(0)
    c=np.divide(np.hypot(u,v),s,out=np.zeros_like(s),where=s>0)
    valid &= (s>=1)&(c>=.6)
    err=1-np.cos(np.arctan2(v,u)-np.arctan2(dy,dx).astype(np.float32))
    return np.where(valid,err,-1)


def counts(y,s,t):
    pred=s.astype(float)>=t
    return [int(np.sum((y==label)&flag)) for label,flag in
            [(2,pred),(1,pred),(2,~pred),(1,~pred)]]


def calibrate(s,limit):
    # Smallest nonnegative cutoff satisfying the budget, never split ties.
    valid=np.sort(s[s>=0].astype(float))
    if len(valid)<=limit:
        return 0.
    return float(np.nextafter(valid[-limit-1],np.inf))



def split(gray):
    image=cv2.resize(gray,(160,102),interpolation=cv2.INTER_AREA)
    return [np.pad(image[y:y+51,x:x+80],((14,15),(0,0))) for y in (0,51) for x in (0,80)]


def merge(q):
    return np.concatenate([np.concatenate(q[:2],axis=2),np.concatenate(q[2:],axis=2)],axis=1)


def spatial(a):
    h,w=a.shape[1:]
    p=np.pad(a,((0,0),(1,1),(1,1)))
    return sum(p[:,i:i+h,j:j+w] for i in range(3) for j in range(3))


def prepare(r,work,frames,args):
    tiles=[work/str(i) for i in range(4)]
    for t in tiles:
        (t/'input').mkdir(parents=True)
    for i,f in enumerate(frames):
        gray=cv2.imread(str(r/f['gray']),0)
        if gray.shape!=(480,752) or int(f['frame_index'])!=i:
            raise ValueError(i)
        for t,img in zip(tiles,split(gray)):
            if not cv2.imwrite(str(t/'input'/f'{i:06}.png'),img):
                raise IOError(t)
    for t in tiles:
        with (t/'frames.csv').open('x',newline='') as dst:
            w=csv.writer(dst)
            w.writerow(['frame_index','camera_timestamp_ns','input_file'])
            for i,f in enumerate(frames):
                w.writerow([i,f['camera_timestamp_ns'],f'input/{i:06}.png'])
        print('Simulating',t,flush=True)
        simulate(t,args,len(frames))
    return tiles


names=['base','space3','tile','tile_space3']


def collect(r,work,args):
    frames,motion,masks,orig=[read(r/k) for k in ('frames.csv','motion.csv','mask/frames.csv','per_frame.csv')]
    if any(len(x)!=400 for x in (frames,motion,masks,orig)):
        raise ValueError(r)
    tiles=prepare(r,work,frames,args)
    chunks=[]
    with ExitStack() as stack:
        streams=[stack.enter_context((t/'mt/kaist/response.txt').open('rb')) for t in [r]+tiles]
        for i,(f,m,b,d) in enumerate(zip(frames,motion,masks,orig)):
            if not (int(m['frame_index'])==int(b['frame_index'])==int(d['frame'])==i and f['camera_timestamp_ns']==b['camera_timestamp_ns']):
                raise ValueError(i)
            fields=[np.fromstring(s.readline(),sep=' ',dtype=np.float32).reshape(8,80,80)[:,14:65] for s in streams]
            if i<10:
                continue
            gray=cv2.imread(str(r/f['gray']),0)
            pts=cv2.goodFeaturesToTrack(gray,200,.01,20)
            xy=np.round(pts.reshape(-1,2)).astype(int) if pts is not None else np.empty((0,2),int)
            ind=xy[:,1],xy[:,0]
            y=cv2.imread(str(r/f['gt']),0)[ind]
            scores=[]
            for a in (fields[0],merge(fields[1:])):
                for response in (a,spatial(a)):
                    scores.append(cv2.resize(mt_score(response,m),(752,480),interpolation=cv2.INTER_NEAREST)[ind]
                                  if b['status']=='ok' else np.full(len(y),-1.))
            if counts(y,scores[0],.5)!=[int(d['mt_corner_'+k]) for k in ('tp','fp','fn','tn')]:
                raise ValueError(('baseline mismatch',r,i))
            seam=(abs(ind[0]-239.5)<15)|(abs(ind[1]-375.5)<15)
            chunks.append(np.column_stack([np.full(len(y),i),y,seam,xy]+scores))
        if any(s.read().strip() for s in streams):
            raise ValueError('unexpected extra MT frames')
    return dict(zip(['frame','truth','seam','x','y']+names,np.concatenate(chunks).T))


def evaluate(a,b,path):
    with path.open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['method','budget_fp','threshold','none_fp','scope','tp','fp','fn','tn','precision','recall','f1','high_fpr','dynamic_scored'])
        for name in names:
            static=a[name][a['truth']==1]
            for cap in (865,1521,2642,'original'):
                t=.5 if cap=='original' else calibrate(static,cap)
                for scope,mask in [('all',b['truth']>0),('interior',b['seam']==0),('seam',b['seam']==1)]:
                    y,s=b['truth'][mask],b[name][mask]
                    tp,fp,fn,tn=counts(y,s,t)
                    def ratio(n,d):
                        return n/d if d else ''
                    w.writerow([name,cap,t,int((static>=t).sum()),scope,tp,fp,fn,tn,ratio(tp,tp+fp),
                                ratio(tp,tp+fn),ratio(2*tp,2*tp+fp+fn),ratio(fp,fp+tn),int(((y==2)&(s>=0)).sum())])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--binary',type=Path,default=ROOT/'.c0-sm86.Smoiegyj/LoadSimulation')
    args=parser.parse_args()
    runs=ROOT/'experiments/runs'
    parents=[runs/f'20261229_1644__viode-parking-lot-{level}__c0__oracle-468801__r01' for level in (0,3)]
    for p in [args.binary,NET]+[r/k for r in parents for k in ('frames.csv','motion.csv','per_frame.csv','mask/frames.csv','mt/kaist/response.txt')]:
        if not p.is_file():
            raise FileNotFoundError(p)
    work=Path(tempfile.mkdtemp(prefix='viode-c0-tile2x-',dir=str(runs)))
    out=ROOT/'output/v1mt_submission'/work.name
    out.mkdir(parents=True)
    print('WORK',work)
    data=[]
    for level,r in zip((0,3),parents):
        sample=collect(r,work/str(level),args)
        np.savez_compressed(out/f'level{level}.npz',**sample)
        data.append(sample)
    a,b=data
    if (a['truth']==1).sum()!=49606 or (a['truth']==2).any() or (b['truth']==2).sum()!=4367 or (b['truth']==1).sum()!=47440:
        raise ValueError('truth mismatch')
    evaluate(a,b,out/'results.csv')
    (out/'metadata.json').write_text(json.dumps(dict(work=str(work),parents=list(map(str,parents)),opencv=cv2.__version__,
        numpy=np.__version__,network=digest(NET),binary=digest(args.binary),seam_half_width_px=15),indent=2))
    with zipfile.ZipFile(out/'tile.zip','x',zipfile.ZIP_DEFLATED) as z:
        for p in [out/'results.csv',out/'metadata.json',out/'level0.npz',out/'level3.npz',Path(__file__)]:
            z.write(p,p.name)
        for p in work.glob('*/*/mt/summary.json'):
            z.write(p,p.relative_to(work).as_posix())
    print('DONE - RETURN',out/'tile.zip')


if __name__=='__main__':
    main()

import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback
import zipfile
from collections import Counter
import numpy as np
import bag
from archive_io import open_bag
from score import metrics,table

HERE=Path(__file__).resolve().parent
ROOT=Path.cwd()
CARL=Path.home()/'git/CARLsim6'
NET=CARL/'projects/v1mt_wyq/v1toCDS1netwrok_80x80.dat'
CHECKS={'parking_lot':'62d9e4d08d8e81067734d8eded6d3830','city_day':'42bdd18de6b349af5f3932a309c0afe9','city_night':'176b2e597467404ccc7e08b6dcbe5713'}
RBC=np.array([[0.,0,1],[1,0,0],[0,1,0]])
PALETTE=np.loadtxt(HERE/'palette.csv',skiprows=1,delimiter=',',dtype=int)
LUT=np.zeros(1<<24,np.uint8)
LUT[PALETTE[:,1:]@[65536,256,1]]=PALETTE[:,0]


def digest(p,kind='sha256'):
    h=hashlib.new(kind)
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()


def dump(p,d):
    p.write_text(json.dumps(d,indent=2,default=str,allow_nan=False))


def save(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ids(rgb):
    x=rgb.astype(np.int32)
    return LUT[(x[:,:,0]<<16)+(x[:,:,1]<<8)+x[:,:,2]]


def labels(index,scene):
    y=(index!=0).astype(np.uint8)
    y[(index>=(246 if scene=='parking_lot' else 241))&(index<=251)]=2
    return y


def camera(pose):
    x,y,z,w=pose[3:]/np.linalg.norm(pose[3:])
    return np.array([[1-2*y*y-2*z*z,2*x*y-2*w*z,2*x*z+2*w*y],
                     [2*x*y+2*w*z,1-2*x*x-2*z*z,2*y*z-2*w*x],
                     [2*x*z-2*w*y,2*y*z+2*w*x,1-2*x*x-2*y*y]])@RBC


def image(path,a):
    import cv2
    if not cv2.imwrite(str(path),a):
        raise IOError(path)


def unpack(stream,r,args,level):
    import cv2
    for d in ['gray','gt','input','preview']:
        (r/d).mkdir()
    conn={}
    times={'cam0/image_raw':{},'cam0/segmentation':{},'odometry':{}}
    index_counts=np.zeros(256,np.int64)
    enc={}
    for topic,t,v,fmt in bag.frames(stream,conn):
        store=times[topic]
        if t in store:
            raise ValueError(('duplicate timestamp',topic,t))
        enc[topic]=fmt
        if topic=='odometry':
            store[t]=v
        elif topic=='cam0/image_raw':
            gray=cv2.cvtColor(v,cv2.COLOR_RGB2GRAY)
            name=f'{len(store):06}.png'
            image(r/'gray'/name,gray)
            tiny=np.zeros((80,80),np.uint8)
            tiny[14:65]=cv2.resize(gray,(80,51),interpolation=cv2.INTER_AREA)
            image(r/'input'/name,tiny)
            store[t]=name
        else:
            a,b=ids(v),ids(v[:,:,::-1])
            if len(store)<2:
                image(r/'preview'/f'seg-{len(store)}.png',v[:,:,::-1])
            if np.count_nonzero(b)>np.count_nonzero(a)+100:
                a=b
                enc['swapped_frames']=enc.get('swapped_frames',0)+1
            index_counts+=np.bincount(a.ravel(),minlength=256)
            name=f'{len(store):06}.png'
            image(r/'gt'/name,labels(a,args.scene))
            store[t]=name
        if args.frames and min(len(times['cam0/image_raw']),len(times['cam0/segmentation']))>=args.frames and times['odometry'] and next(reversed(times['odometry']))>=next(reversed(times['cam0/image_raw'])):
            break
    raw,seg,odom=times.values()
    info=dict(connections=conn,encoding=enc,counts={k:len(v) for k,v in times.items()},
              histogram={str(i):int(n) for i,n in enumerate(index_counts) if n},
              first_times={k:list(v)[:3] for k,v in times.items()})
    dump(r/'topics.json',info)
    if min(len(raw),len(seg),len(odom))<20:
        raise ValueError("Missing VIODE topics; see topics.json")
    if index_counts[1:].sum()<.5*index_counts.sum() or enc.get('swapped_frames',0) not in (0,len(seg)):
        raise ValueError('Check palette or channel order; see topics.json')
    ts=np.array(sorted(odom),dtype=np.int64)
    fs=[]; ms=[]
    ss=np.array(sorted(seg),dtype=np.int64)
    prev=None
    for t in sorted(raw)[:args.frames or None]:
        i=len(fs)
        s=int(ss[np.argmin(abs(ss-t))])
        q=int(ts[np.argmin(abs(ts-t))])
        if abs(t-s)>1000000 or abs(t-q)>6000000:
            raise ValueError(('timestamp mismatch ns',t,s,q))
        if i and (s<=fs[-1]['seg_ns'] or q<=fs[-1]['pose_ns']):
            raise ValueError('non unique pairs')
        fs.append(dict(frame_index=i,input_file='input/'+raw[t],camera_timestamp_ns=t,
                       seg_ns=s,pose_ns=q,gt='gt/'+seg[s],gray='gray/'+raw[t],
                       valid_x0=0,valid_y0=14,valid_width=80,valid_height=51))
        pose=odom[q]
        if not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:])-1)>.01:
            raise ValueError('invalid pose')
        prev=pose if prev is None else prev
        R=camera(prev)
        tr=R.T@(pose[:3]-prev[:3])
        rot=R.T@camera(pose)
        angle=np.arccos(np.clip((np.trace(rot)-1)/2,-1,1))
        valid=int(i>0 and 25000000<t-fs[-2]['camera_timestamp_ns']<75000000)
        ms.append(dict(frame_index=i,valid=valid,camera_tx_m=tr[0],camera_ty_m=tr[1],camera_tz_m=tr[2],
                       delta_yaw_rad=angle,rotation_angle_rad=angle))
        prev=pose
    save(r/'frames.csv',fs)
    save(r/'motion.csv',ms)
    if len(fs)<20 or abs(np.median(np.diff([f['camera_timestamp_ns'] for f in fs]))-5e7)>5e6:
        raise ValueError("check RGB frame rate")
    if level==0 and index_counts[246 if args.scene=='parking_lot' else 241:252].sum():
        raise ValueError("dynamic IDs on none sequence: inspect segmentation")
    return fs,ms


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
    call('index_mt_spikes',txt,mf,r/'idx')
    call('generate_full_slam_masks',txt,r/'idx/mt_index.csv',mf,r/'motion.csv',r/'mask',
         '--config',HERE/'camera.yaml','--motion-frame-offset',0,'--mask-residual','direction')


def evaluate(r,fs,ms,inspect):
    import cv2
    scores={}; rows=[]
    prev=None
    if not inspect:
        with (r/'mask/mask_manifest.csv').open() as f:
            masks=list(csv.DictReader(f))
        if len(masks)!=len(fs):
            raise ValueError('mask count')
    grid=np.indices((480,752),dtype=np.float32)
    for i,(f,m) in enumerate(zip(fs,ms)):
        y=cv2.imread(str(r/f['gt']),0)
        g=cv2.imread(str(r/f['gray']),0)
        row=dict(frame=i,gt_dynamic=int((y==2).sum()),ignored=int((y==0).sum()))
        rows.append(row)
        if i%50==0 or i==len(fs)-1:
            image(r/'preview'/f'{i:05}-gray.jpg',g)
            image(r/'preview'/f'{i:05}-gt.png',y*120)
        if inspect or i<10:
            prev=g
            continue
        if int(masks[i]['camera_timestamp_ns'])!=f['camera_timestamp_ns']:
            raise ValueError('mask timestamp mismatch')
        mt=cv2.imread(str(r/'mask'/masks[i]['mask_file']),0)
        a=cv2.goodFeaturesToTrack(g,200,.01,20)
        xy=np.round(a.reshape(-1,2)).astype(int) if a is not None else np.empty((0,2),int)
        # Current-frame samples use negative backward flow.
        flow=-cv2.calcOpticalFlowFarneback(g,prev,None,.5,3,15,3,5,1.2,0)
        tx,ty,tz=[m['camera_t'+k+'_m'] for k in 'xyz']
        dx=(grid[1]-376)*tz-376*tx
        dy=(grid[0]-240)*tz-376*ty
        mag=np.hypot(flow[:,:,0],flow[:,:,1])
        norm=np.hypot(dx,dy)
        valid=(mag>=.5)&(norm>1e-9)
        if abs(tz)>1e-9:
            valid &= (norm/abs(tz)>=1.5*752/80)
        if not m['valid'] or m['rotation_angle_rad']>.005 or np.linalg.norm([tx,ty,tz])<.01:
            valid[:]=False
        of=np.zeros_like(y)
        of[valid]=1+((dx*flow[:,:,0]+dy*flow[:,:,1])[valid]<=.5*(norm*mag)[valid]).astype(np.uint8)
        for name,pred in [('mt',mt),('flow',of)]:
            if i%50==0 or i==len(fs)-1:
                image(r/'preview'/f'{i:05}-{name}.png',pred*120)
            for group,truth,guess in [('pixel',y.ravel(),pred.ravel()),('corner',y[xy[:,1],xy[:,0]],pred[xy[:,1],xy[:,0]])]:
                key=name+'_'+group
                counts=table(truth,guess)
                scores[key]=scores.get(key,0)+counts
                for k,v in metrics(counts).items():
                    if k in ('tp','fp','fn','tn','ignored'):
                        row[key+'_'+k]=v
        prev=g
    save(r/'per_frame.csv',[{k:d.get(k,'') for k in rows[-1]} for d in rows])
    totals={k:metrics(v) for k,v in scores.items()}
    totals.update(frames=len(fs),gt_dynamic_pixels_after_warmup=sum(d['gt_dynamic'] for d in rows[10:]),
        ignored_fraction=sum(d['ignored'] for d in rows)/(len(fs)*752*480),
        rotation_gate=int(sum(m['rotation_angle_rad']>.005 for m in ms[10:])),
        eligible=int(sum(bool(m['valid']) and m['rotation_angle_rad']<=.005 and np.linalg.norm([m['camera_tx_m'],m['camera_ty_m'],m['camera_tz_m']])>=.01 for m in ms[10:])))
    dump(r/'metrics.json',totals)
    if not totals['eligible'] or totals['ignored_fraction']>.05 or (totals['gt_dynamic_pixels_after_warmup']==0 and '-0__c0__' not in r.name):
        print('REVIEW: inspect motion gates, RGB palette and dynamic support before interpreting scores.')
    print(totals,flush=True)


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--data',type=Path,default=ROOT/'datasets/VIODE')
    a.add_argument('--scene',choices=list(CHECKS),default='parking_lot')
    a.add_argument('--levels',type=int,nargs='+',choices=range(4),default=[0,3])
    a.add_argument('--frames',type=int,default=400,help='0 for all')
    a.add_argument('--inspect',action='store_true')
    a.add_argument('--binary',type=Path,default=ROOT/'.c0-sm86.Smoiegyj/LoadSimulation')
    args=a.parse_args()
    if args.frames and args.frames<20:
        a.error('Use at least 20 frames or 0 for all')
    src=args.data/(args.scene+'.zip')
    print('Checking',src,flush=True)
    if digest(src,'md5')!=CHECKS[args.scene]:
        raise ValueError('Zenodo checksum mismatch. Use record 4568610.')
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M')
    dest=ROOT/'output/v1mt_submission'/f'viode-{stamp}-{os.getpid()}'
    dest.mkdir(parents=True)
    dump(dest/'environment.json',dict(args=vars(args),python=sys.version,numpy=np.__version__,
         hashes={p.name:digest(p) for p in HERE.iterdir() if p.is_file()}))
    print('WORK',dest,flush=True)
    runs=[]
    try:
        with zipfile.ZipFile(src) as archive:
            names=[n for n in archive.namelist() if n.lower().endswith('.bag') and '__MACOSX' not in n]
            dump(dest/'bags.json',names)
            dump(dest/'zip_methods.json',{n:archive.getinfo(n).compress_type for n in names})
            print(names,flush=True)
            for level in args.levels:
                options=[n for n in names if re.search(r'(^|[/_-])'+str(level)+r'([_.-]|$)',n)]
                if len(options)!=1:
                    options=[n for n in names if ('none','low','mid','high')[level] in n.lower()]
                if len(options)!=1:
                    raise ValueError('ambiguous level; see bags.json')
                r=ROOT/'experiments/runs'/f"{stamp}__viode-{args.scene.replace('_','-')}-{level}__c0__oracle-{os.getpid()}__r01"
                r.mkdir(parents=True)
                runs.append(r)
                meta=dict(run_id=r.name,method_id='C0',pipeline_stage='P2_mask',parent_run_id=None,
                   status='running',source=str(src),archive_md5=CHECKS[args.scene],bag=options[0],command=sys.argv,
                   prior='ground truth body odometry, full SO(3) rotation gate',inspect=args.inspect)
                dump(r/'manifest.yaml',meta)
                with open_bag(archive,options[0],r) as stream:
                    fs,ms=unpack(stream,r,args,level)
                if not args.inspect:
                    simulate(r,args,len(fs))
                evaluate(r,fs,ms,args.inspect)
                meta.update(status='completed',frames=len(fs))
                dump(r/'manifest.yaml',meta)
    except BaseException:
        (dest/'error.txt').write_text(traceback.format_exc())
        if runs and not (runs[-1]/'metrics.json').exists():
            meta['status']='failed'
            dump(runs[-1]/'manifest.yaml',meta)
        raise
    finally:
        with zipfile.ZipFile(dest/'return.zip','x',zipfile.ZIP_DEFLATED) as z:
            for d in [dest]+runs:
                for p in d.rglob('*'):
                    if p.is_file() and not p.is_symlink() and (p.suffix in ('.csv','.json','.yaml','.log') or p.parent.name=='preview' or p.name=='error.txt'):
                        z.write(p,d.name+'/'+p.relative_to(d).as_posix())
        print('RETURN',dest/'return.zip',flush=True)
    print('DONE',flush=True)


if __name__=='__main__':
    main()

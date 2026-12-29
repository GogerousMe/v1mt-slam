"""Fixed C0 thresholds on previously unused parking_lot levels 1 and 2."""
import argparse,csv,json,tempfile,time,zipfile
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def score(level,q,fixed):
    x,h=q['space3'],q['tile_space3']
    q['mean_valid']=np.where(np.minimum(x,h)>=0,(x+h)/2,np.maximum(x,h))
    def ratio(n,d):
        return n/d if d else None
    for name,t in fixed.items():
        for scope in ['all','interior','seam']:
            mask=q['truth']>0
            if scope!='all':
                mask &= q['seam']==int(scope=='seam')
            y=q['truth'][mask]
            p=q[name][mask]>=t
            tp,fp,fn,tn=[int(((y==l)&flag).sum()) for l,flag in [(2,p),(1,p),(2,~p),(1,~p)]]
            yield dict(level=level,method=name,threshold=t,scope=scope,tp=tp,fp=fp,fn=fn,tn=tn,
                        precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),
                        high_fpr=ratio(fp,fp+tn))


def add_flow(q,r,fs,ms):
    import cv2,scale_1644 as sc
    masks=sc.read(r/'mask/frames.csv')
    old=sc.read(r/'per_frame.csv')
    for name in ['flow','flow_native']:
        q[name]=np.full(len(q['truth']),-1.)
    prev=cv2.imread(str(r/fs[9]['gray']),0)
    for i in range(10,len(fs)):
        g=cv2.imread(str(r/fs[i]['gray']),0)
        sel=q['frame']==i
        ind=q['y'][sel].astype(int),q['x'][sel].astype(int)
        if masks[i]['status']=='ok':
            for name,mode in [('flow','full'),('flow_native','native')]:
                q[name][sel]=sc.flow_score(g,prev,ind,ms[i],mode)
        if sc.counts(q['truth'][sel],q['flow'][sel],.5)!=[int(old[i]['flow_corner_'+k]) for k in ('tp','fp','fn','tn')]:
            raise ValueError(('flow mismatch',i))
        prev=g


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('/data/workspace/WYQ/datasets/VIODE'))
    p.add_argument('--binary',type=Path,default=Path.cwd()/'.c0-sm86.Smoiegyj/LoadSimulation')
    args=p.parse_args()
    import viode as v,tile_1644 as tile
    args.scene='parking_lot'
    args.frames=400
    src=args.data/'parking_lot.zip'
    fixed=json.loads((HERE/'fixed.json').read_text())
    if not args.binary.is_file() or not v.NET.is_file():
        raise FileNotFoundError((args.binary,v.NET))
    if v.digest(src,'md5')!=v.CHECKS[args.scene]:
        raise ValueError('archive checksum mismatch')
    root=Path.cwd()/'experiments/runs'
    root.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='viode-c0-fixed-',dir=str(root)))
    out=Path.cwd()/'output/v1mt_submission'/work.name
    out.mkdir(parents=True)
    meta=dict(parent='viode-c0-tile2x-ui_az7li',work=str(work),thresholds=fixed,frames=400,
              source=str(src),network=v.digest(v.NET),binary=v.digest(args.binary),timing_seconds={})
    v.dump(work/'manifest.json',meta)
    print('WORK',work)
    rows=[]
    with zipfile.ZipFile(src) as archive:
        for level,name in [(1,'1_low'),(2,'2_mid')]:
            r=work/name
            r.mkdir()
            with v.open_bag(archive,'parking_lot/'+name+'.bag',r) as stream:
                fs,ms=v.unpack(stream,r,args,level)
            if len(fs)!=400:
                raise ValueError(len(fs))
            start=time.monotonic()
            v.simulate(r,args,len(fs))
            single=time.monotonic()-start
            v.evaluate(r,fs,ms,False)
            start=time.monotonic()
            q=tile.collect(r,r/'tiles',args)
            meta['timing_seconds'][name]=dict(single_with_masks=single,tiles_with_scoring=time.monotonic()-start)
            add_flow(q,r,fs,ms)
            rows.extend(score(level,q,fixed))
            np.savez_compressed(out/(name+'.npz'),**q)
            print('Finished',name)
    with (out/'results.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    v.dump(out/'metadata.json',meta)
    with zipfile.ZipFile(out/'fixed.zip','x',zipfile.ZIP_DEFLATED) as z:
        for p in [out/'metadata.json',out/'results.csv',out/'1_low.npz',out/'2_mid.npz',Path(__file__)]:
            z.write(p,p.name)
        for p in work.rglob('summary.json'):
            z.write(p,p.relative_to(work).as_posix())
    print('DONE - RETURN',out/'fixed.zip')


if __name__=='__main__':
    main()

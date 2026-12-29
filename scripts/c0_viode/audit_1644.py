"""Read-only failure breakdown for the two 1644 VIODE runs. No GPU required."""
import csv
import io
import json
from pathlib import Path
import tempfile
import zipfile
import numpy as np


def read(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def image(p):
    try:
        import cv2
        a=cv2.imread(str(p),0)
    except ImportError:
        from PIL import Image
        a=np.array(Image.open(p))
    if a is None or a.shape!=(480,752) or a.max()>2:
        raise ValueError(p)
    return a


def reasons(line,pred):
    a=np.fromstring(line,sep=' ',dtype=np.float32).reshape(8,80,80)[:,14:65]
    theta=np.deg2rad(np.array([0,-45,-90,-135,180,135,90,45],dtype=np.float32))[:,None,None]
    s=a.sum(0)
    vec=np.hypot((a*np.cos(theta)).sum(0),(a*np.sin(theta)).sum(0))
    c=np.divide(vec,s,out=np.zeros_like(s),where=s>0)
    codes=np.where(s==0,0,np.where(c<.6,1,2))
    codes=codes[np.arange(480)[:,None]*51//480,np.arange(752)*80//752]
    return np.where(pred==0,codes,pred+2)


def audit(r,archive):
    fs,idx,masks,counts=[read(r/p) for p in ('frames.csv','idx/mt_index.csv','mask/frames.csv','per_frame.csv')]
    if not len(fs)==len(idx)==len(masks)==len(counts)==400:
        raise ValueError(r)
    names=['no_spike','low_confidence','other_unknown','classified_static','classified_dynamic','rotation_gate','invalid_geometry']
    totals=np.zeros((3,len(names)),dtype=np.int64)
    buf=io.StringIO()
    writer=csv.writer(buf)
    writer.writerow(['frame','truth','status']+names)
    with (r/'mt/kaist/response.txt').open('rb') as stream:
        for i in range(10,400):
            f,m,x,d=fs[i],masks[i],idx[i],counts[i]
            if not (int(f['frame_index'])==int(x['frame_index'])==int(m['frame_index'])==int(d['frame'])==i and
                    f['camera_timestamp_ns']==x['camera_timestamp_ns']==m['camera_timestamp_ns']):
                raise ValueError(i)
            y=image(r/f['gt'])
            pred=image(r/'mask'/m['mask_file'])
            status=m['status']
            if status=='ok':
                stream.seek(int(x['byte_offset']))
                code=reasons(stream.read(int(x['byte_length'])),pred)
            else:
                if pred.any():
                    raise ValueError(i)
                code=np.full(y.shape,names.index(status))
            t=np.bincount((7*y+code).ravel(),minlength=21).reshape(3,7)
            if t[2,4]!=int(d['mt_pixel_tp']) or t[1,4]!=int(d['mt_pixel_fp']) or t[2].sum()!=int(d['gt_dynamic']):
                raise ValueError(('confusion mismatch',i))
            totals+=t
            for k in (1,2):
                writer.writerow([i,k,status,*t[k]])
    result={k:dict(zip(names,totals[j].tolist())) for j,k in enumerate(['ignored','static','dynamic'])}
    archive.writestr(r.name+'/breakdown.csv',buf.getvalue())
    archive.writestr(r.name+'/totals.json',json.dumps(result,indent=2))
    print(r.name,result)


if __name__=='__main__':
    base=Path('output/v1mt_submission')
    base.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='viode-audit-',dir=str(base)))/'audit.zip'
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        for level in (0,3):
            audit(Path('experiments/runs')/f'20261229_1644__viode-parking-lot-{level}__c0__oracle-468801__r01',archive)
    print('DONE - RETURN',out.resolve())

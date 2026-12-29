import zipfile,json,io,csv,numpy as np
from pathlib import Path
from PIL import Image
import pandas as pd
out=Path(__file__).resolve().parent
z=zipfile.ZipFile(out.parent/'viode-20261229_1644-468801/return.zip')
assert z.testzip() is None
rs=sorted(n[:-12] for n in z.namelist() if n.endswith('/topics.json'))
stats=[];gates=[]
for r in rs:
 def read(n):return pd.read_csv(z.open(r+'/'+n+'.csv'))
 def js(n):return json.loads(z.read(r+'/'+n))
 name=js('manifest.yaml')['bag']
 f,m,d,a=map(read,['frames','motion','per_frame','mask/frames'])
 assert len(f)==len(m)==len(d)==len(a)==400
 assert (f.camera_timestamp_ns==a.camera_timestamp_ns).all()
 assert np.array_equal(f.frame_index,d.frame) and np.array_equal(m.frame_index,a.frame_index)
 assert js('idx/mt_index_summary.json')['invalid_rows']==0
 print(name,[(f.camera_timestamp_ns-f[k]).abs().max() for k in ('seg_ns','pose_ns')],np.percentile(np.diff(f.camera_timestamp_ns)*1e-6,[0,50,100]))
 dist=np.linalg.norm(m[['camera_tx_m','camera_ty_m','camera_tz_m']],axis=1)
 ok=(m.valid==1)&(dist>=.01)&(m.rotation_angle_rad<=.005)&(d.frame>=10)
 assert (ok==(a.status=='ok')).all()
 assert (d.mt_pixel_tp[10:]+d.mt_pixel_fn[10:]==d.gt_dynamic[10:]).all()
 print(a.status.value_counts(), 'both',sum((m.rotation_angle_rad>.005)&(dist<.01)&(d.frame>=10)))
 for status,ix in a.groupby('status').groups.items():
  if status=='warmup':continue
  x=d.loc[ix]
  gates.append(dict(bag=name,status=status,n=len(ix),gt_pixels=x.gt_dynamic.sum(),pixel_missed=x.mt_pixel_fn.sum(),gt_corners=(x.mt_corner_tp+x.mt_corner_fn).sum(),corner_missed=x.mt_corner_fn.sum(),low_translation=int((dist[ix]<.01).sum())))
 for scope,ix in [('all',d.frame>=10),('eligible',ok)]:
  for key in ('mt_pixel','mt_corner','flow_pixel','flow_corner'):
   tp,fp,fn,tn=[int(d.loc[ix,key+'_'+k].sum()) for k in ['tp','fp','fn','tn']]
   if scope=='all':
    item=js('metrics.json')[key]
    assert [item[k] for k in ['tp','fp','fn','tn']]==[tp,fp,fn,tn]
   def q(n,t):return round(n/t*100,4) if t else None
   stats.append(dict(bag=name,scope=scope,key=key,tp=tp,fp=fp,fn=fn,tn=tn,precision=q(tp,tp+fp),recall=q(tp,tp+fn),f1=q(2*tp,2*tp+fp+fn),fpr=q(fp,fp+tn)))
 print('mt eligible coverage',1-a.loc[ok,'full_unknown_pixels'].mean()/360960)
 if '3_high' in name:
  print(d.loc[::50,['frame','gt_dynamic','mt_pixel_tp','flow_pixel_tp']].assign(status=a.status))
  print('n positive',sum(d.gt_dynamic[10:]>0), 'detected',sum(d.mt_pixel_tp>0), 'best',d.mt_pixel_tp.idxmax())
  for i in list(range(50,400,50))+[399]:
   for k in ('gray.jpg','gt.png','mt.png','flow.png'):
    data=z.read(r+f'/preview/{i:05}-{k}')
    (out/f'{i}-{k}').write_bytes(data)
   y=np.asarray(Image.open(out/f'{i}-gt.png'))
   for k in ('mt','flow'):
    pred=np.asarray(Image.open(out/f'{i}-{k}.png'))
    assert int(((y==240)&(pred==240)).sum())==d.loc[i,k+'_pixel_tp']
for key,items in [('scores',stats),('gates',gates)]:
 t=pd.DataFrame(items)
 t.to_csv(out/(key+'.csv'),index=False)
 print(t.to_string(index=False))

import numpy as np,zipfile,io,csv,json
from pathlib import Path
d=Path('output/v1mt_submission/viode-c0-tile2x-ui_az7li')
z=zipfile.ZipFile(d/'tile.zip')
assert z.testzip() is None
print(z.namelist())
for p in ['results.csv','metadata.json','level0.npz','level3.npz']:assert z.read(p)==(d/p).read_bytes()
assert z.read('run.py')==zipfile.ZipFile(d.parent/'c0_viode_tile2x.pyz').read('run.py')
summ=[json.loads(z.read(k))['kaist'] for k in z.namelist() if k.endswith('summary.json')]
print(len(summ),summ[:1])
a,b=[dict(np.load(d/f'level{i}.npz')) for i in (0,3)]
y=b['truth']
rows=list(csv.DictReader(io.StringIO(z.read('results.csv').decode())))

assert len(summ)==8 and all(s['frames']==400 and s['monitor_bytes']>20 for s in summ)
assert all(len({s[k] for s in summ})==8 for k in ['input_sha256','response_sha256'])
prev=zipfile.ZipFile(d.parent/'viode-scale-rfosuhfp'/'scale.zip')
for q,p in zip((a,b),sorted(k for k in prev.namelist() if k.endswith('npz'))):
 with np.load(io.BytesIO(prev.read(p))) as old:
  for k in ['frame','truth','base','space3']:assert np.array_equal(q[k],old['baseline' if k=='base' else k])
  for k in ['flow','flow_native']:q[k]=old[k]
 assert np.array_equal(q['seam'],(abs(q['x']-375.5)<15)|(abs(q['y']-239.5)<15))
 assert np.array_equal(np.unique(q['frame']),np.arange(10,400))
 x,h=q['space3'],q['tile_space3']
 q['either']=np.maximum(x,h)
 q['both']=np.minimum(x,h)
 q['mean_valid']=np.where(q['both']>=0,(x+h)/2,q['either'])
 q['mean_zero']=np.where(q['either']>=0,(x.clip(0)+h.clip(0))/2,-1)
 q['fallback']=np.where(x>=0,x,h)
 q['both_mean']=np.where(q['both']>=0,(x+h)/2,-1)
def cut(s,n):
 s=np.sort(s[s>=0])
 return 0. if len(s)<=n else np.nextafter(s[-1-n],np.inf)
def calc(k,cap,scope='all'):
 t=.5 if cap=='original' else cut(a[k][a['truth']==1],int(cap))
 m={'all':y>0,'seam':b['seam']==1,'interior':b['seam']==0}[scope]
 p=b[k]>=t
 tp,fp,fn,tn=[int(np.sum(m&(y==l)&f)) for l,f in [(2,p),(1,p),(2,~p),(1,~p)]]
 return dict(method=k,budget_fp=cap,scope=scope,threshold=t,none_fp=int(sum((a[k]>=t)&(a['truth']==1))),tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),high_fpr=fp/(fp+tn),dynamic_scored=int(sum((y==2)&m&(b[k]>=0))))
assert len(set((r['method'],r['budget_fp'],r['scope']) for r in rows))==len(rows)==48
for r in rows:
 v=calc(r['method'],r['budget_fp'],r['scope'])
 for k in v:
  if k not in ['method','scope','budget_fp']:assert float(r[k])==v[k],(k,r,v)
methods=['base','tile','space3','tile_space3','either','both','mean_valid','mean_zero','fallback','both_mean','flow_native','flow']
results=[]
for k in methods:
 vv=[calc(k,c) for c in [865,1521,2642]]
 results.extend(vv)
 print(k,vv[0]['dynamic_scored'],[(r['none_fp'],r['tp'],r['fp'],round(100*r['f1'],2)) for r in vv],[(int(sum((b[k]>=cut(b[k][y==1],n))&(y==2))),int(sum((b[k]>=cut(b[k][y==1],n))&(y==1)))) for n in [1221,1891,3001]])

for k in ['space3','tile_space3','mean_valid','either']:
 for cap in [865,1521,2642]:
  for scope in ['interior','seam']:results.append(calc(k,cap,scope))
def save(path,rs):
 with path.open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]))
  w.writeheader()
  w.writerows(rs)
save(d/'exploratory.csv',results)
fixed={k:float(calc(k,865)['threshold']) for k in ['base','space3','tile_space3','mean_valid','flow','flow_native']}
with (d/'fixed.json').open('x') as f:json.dump(fixed,f,indent=2)

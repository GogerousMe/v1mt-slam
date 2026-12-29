from pathlib import Path
import zipfile,json,io,hashlib,base64
import pandas as pd,numpy as np
from PIL import Image
out=Path(__file__).resolve().parent
z=zipfile.ZipFile(out.parent/'e2-20261229-130201-5mjt8ktb/return.zip')
assert z.testzip() is None
def df(n):return pd.read_csv(z.open(n),float_precision='round_trip')
def pair(n):return [df(k+'/'+n+'.csv') for k in ['B0','C0']]
b,c=pair('evaluation/absolute_errors')
rb,rc=pair('evaluation/rpe_pairs')
fb,fc=pair('result/frontend_stats')
tb,tc=pair('result/feature_trace')
for x,y,cols in [(b,c,['timestamp','gt_x','gt_y']),(rb,rc,['mode','requested_delta','start_timestamp','end_timestamp']),(fb,fc,['timestamp'])]:
 assert x[cols].equals(y[cols])
for f,t in [(fb,tb),(fc,tc)]:
 assert np.array_equal(f.features_before,t.groupby('frame_index').size())
assert (fc.features_before-fc.features_after==fc.dynamic_new+fc.dynamic_history).all()
def rms(x):return np.sqrt(np.mean(x**2))
stats=[]
def compare(metric,x,y):
 a,d=rms(x),rms(y)
 stats.append(dict(metric=metric,count=len(x),B0=a,C0=d,change_percent=(d/a-1)*100))
compare('ATE_m',b.position_error_m,c.position_error_m)
compare('yaw_deg',b.yaw_error_deg,c.yaw_error_deg)
for (mode,h),g in rb.groupby(['mode','requested_delta']):
 for name in ['translation_error_m','yaw_error_deg']:
  compare(f'{mode}_{h}_{name}',g[name],rc.loc[g.index,name])
pd.DataFrame(stats).to_csv(out/'metrics.csv',index=False)
print(pd.DataFrame(stats).round(5).to_string(index=False))
m=df('C0/mask/mask_manifest.csv')
p=df('C0/pilot/frames.csv')
mh=df('C0/mask_hashes.csv')
assert np.array_equal(m.camera_timestamp_ns,df('C0/prepared/frame_manifest.csv').camera_timestamp_ns)
print('max dt',fc.mask_time_diff_ms.max(),'dropped frames',(fc.features_before>fc.features_after).sum())
print('time',b.timestamp.iloc[-1]-b.timestamp.iloc[0])
for x in (b,c):
 gt=x[['gt_x','gt_y']].values
 est=x[['est_x_aligned','est_y_aligned']].values
 u=(gt[-1]-gt[0])/np.linalg.norm(gt[-1]-gt[0])
 err=est-gt
 print('along cross',rms(err@u),rms(err@np.array([-u[1],u[0]])), 'endpoint drift',np.linalg.norm(err[-1]-err[0]))
rows=[];data=[]
for r in p.itertuples():
 i=r.frame_index
 assert m.camera_timestamp_ns[i]==r.camera_timestamp_ns
 def get(path,sha):
  raw=z.read('C0/pilot/'+path+'/'+r.file)
  assert hashlib.sha256(raw).hexdigest()==sha
  return raw
 img=get('images',r.sha256)
 mask=np.asarray(Image.open(io.BytesIO(get('predictions',mh.sha256[i]))))
 assert mask.shape==(560,1280) and np.isin(mask,[0,1,2]).all()
 assert list(np.bincount(mask.ravel(),minlength=3))==list(m.loc[i,['unknown_pixels','static_pixels','dynamic_pixels']])
 row=dict(frame=i,dynamic_pct=100*(mask==2).mean())
 record={'i':i,'img':base64.b64encode(z.read(f'C0/pilot/context/{i:05}.jpg')).decode()}
 for key,t in [('B0',tb),('C0',tc)]:
  sel=t[(t.timestamp-r.camera_timestamp_ns/1e9).abs()<1e-5]
  xy=sel[['x','y']].values
  xy=(np.sign(xy)*np.floor(abs(xy)+.5)).astype(int)
  ok=((xy>=0)&(xy<[1280,560])).all(1)
  row[key+'_outside']=int((~ok).sum())
  hits=np.zeros(len(sel),int)
  hits[ok]=mask[xy[ok,1],xy[ok,0]]
  if key=='C0':
   assert np.array_equal(hits,sel.filter_mask_class) and np.array_equal(hits==2,sel.decision=='discard_dynamic')
  row[key+'_total']=len(sel)
  row[key+'_hits']=int((hits==2).sum())
  row[key+'_new_hits']=int(((hits==2)&(sel.is_new==1)).sum())
  record[key]=np.column_stack([xy,sel.is_new,hits])[ok].tolist()
 record['mask']=[[int(x),int(y)] for y,x in zip(*np.where(mask[::16,::16]==2))]
 assert len(record['mask'])*256==(mask==2).sum()
 data.append(record)
 rows.append(row)
d=pd.DataFrame(rows)
print(d.sum(),d.nlargest(3,'C0_hits'))
d.to_csv(out/'samples.csv',index=False)

for n in z.namelist():
 if n.startswith(('C0/pilot/context/','C0/pilot/images/')) or n=='C0/pilot/frames.csv':
  item=out/'blind'/Path(n).relative_to('C0/pilot')
  item.parent.mkdir(exist_ok=True,parents=True)
  item.write_bytes(z.read(n))
html="""<!doctype html><meta charset="utf-8"><title>Urban31 · 删点复核</title>
<style>body{font:16px system-ui;color:#e1eef9;background:#0c1925;max-width:1160px;margin:3% auto;padding:0 2%}canvas{width:100%;border-radius:10px}button,select{font:inherit;padding:6px;margin-right:14px}input{accent-color:#4fdcd4}#s{width:100%}p{color:#bbcfdb}</style>
<h2>KAIST urban31　·　候选区域与特征点复核</h2>
<p>粉色方格为候选动态区域，黄色圆点为命中新点，青色为命中历史点。仅供核查，独立标注请使用 blind 目录。</p>
<select id="mode"><option value="C0">C0 实际删除</option><option value="B0">B0 固定点回放</option></select>
<label><input type=checkbox id="mask" checked>显示候选区域</label>　<label><input type=checkbox id="points" checked>显示特征点</label>　<b id="stat"></b>
<p><canvas width="1280" height="560"></canvas></p>
<input type=range id="s" min=0 max=29 value=0><p>拖动查看 30 张抽样图。两组点集分别追踪，图外点不显示。</p>
<script>
const D=DATA, $=s=>document.getElementById(s),g=document.querySelector('canvas').getContext('2d');
let seq=0;
function draw(){
let n=++seq,d=D[+$('s').value],a=d[$('mode').value],im=new Image();
im.onload=()=>{if(n!==seq)return;g.drawImage(im,0,0,1280,560);
if($('mask').checked){g.fillStyle='#ff226466';for(let [x,y] of d.mask)g.fillRect(16*x,16*y,16,16)}
if($('points').checked)for(let [x,y,f,v] of a){if(v!=2)continue;g.beginPath();g.arc(x,y,5,0,7);g.fillStyle=f?'#ffdc34':'#00ffff';g.fill();g.stroke()}
$('stat').textContent='第 '+d.i+' 帧　命中 '+a.filter(p=>p[3]==2).length+' / 图内 '+a.length};
im.src='data:image/jpeg;base64,'+d.img}
document.oninput=draw;draw()</script>"""
(out/'review.html').write_text(html.replace('DATA',json.dumps(data)),encoding='utf8')

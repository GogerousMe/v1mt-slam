import numpy as np,zipfile,csv,io,pathlib
d=pathlib.Path("output/v1mt_submission/viode-budget-a5g2in_z")
z=zipfile.ZipFile(d/'budget.zip')
assert z.testzip()==None
for p in z.namelist():
 a=(d/p if p.endswith(('csv','npz')) else pathlib.Path('scripts/c0_viode')/p)
 print(p,a.read_bytes()==z.read(p))
a,b=[dict(np.load(io.BytesIO(z.read(p)))) for p in sorted(z.namelist()) if p.endswith('npz')]
rows=list(csv.DictReader(io.StringIO(z.read('results.csv').decode())))
y=b['truth']
print(np.unique(y,return_counts=True))
for r in rows:
 k=r['method']; t=float(r['threshold']); pred=b[k]>=t
 tp,fp,fn,tn=[int(((y==l)&m).sum()) for l,m in [(2,pred),(1,pred),(2,~pred),(1,~pred)]]
 n=int(((a['truth']==1)&(a[k]>=t)).sum())
 assert [n,tp,fp,fn,tn]==[int(r[x]) for x in ['none_fp','tp','fp','fn','tn']]
 assert np.allclose([n/49606,tp/(tp+fp),tp/(tp+fn),2*tp/(2*tp+fp+fn),fp/(fp+tn)],[float(r[x]) for x in ['none_fpr','precision','recall','f1','high_fpr']])
 if r['budget_fp']!='original':
  limit=int(r['budget_fp'])
  assert n<=limit and (t==0 or (a[k][a['truth']==1]>=np.nextafter(t,-np.inf)).sum()>limit)
def hit(k,lim='865'):return b[k]>=float(next(r['threshold'] for r in rows if r['method']==k and r['budget_fp']==lim))
for k in ['baseline','time2','time3','space3','flow']:
 m=b[k]>=0
 print(k,'coverage dyn/stat',sum(m&(y==2)),sum(m&(y==1)), 'matched high FP 1221',sum((y==2)&(b[k]>np.sort(b[k][y==1])[-1222])))
for lim in ['865','1521','2642']:
 s=hit('space3',lim);f=hit('flow',lim)
 print(lim,'on dyn both,mt only,flow only,flow-only MT unavailable,mt only static',*[int(sum(i)) for i in [(y==2)&s&f,(y==2)&s&~f,(y==2)&f&~s,(y==2)&f&(b['space3']<0),(y==1)&s&~f]])

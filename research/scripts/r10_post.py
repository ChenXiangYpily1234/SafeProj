"""CPU analysis of sealed prospective student runs."""
from pathlib import Path
import sys
ds=sys.argv[1]
exec(Path('scripts/r10_phase1_zero_gpu_audit.py').read_text().split('\nrun()')[0])
audit.clear()
hm=ds=='HM';assert ds in ['HM','Math']
spec=js(out/'preregistration.json')['data'];methods=spec['methods']
if hm:
 assert js(out/'hm_gate.lock.json')['data']['released']
 meta=js(out/'hm/frozen_dev_thresholds.json')
 dev=pd.read_csv(out/'reproducibility/HM_Qwen25VL_dev.csv',dtype={'sample_id':str})
 assert list(dev.sample_id)==[r['id'] for r in gold('HM','dev')]
 dev['FullSAIP']=dev.Full
 yd=labels('HM','dev')
else:
 assert js(out/'math_gate.lock.json')['released']
 assert sha(out/'freeze.csv')==(out/'dev.lock').read_text()
 meta={r['name']:r for r in read(out/'freeze.csv')}
 dev=pd.read_csv(out/'math_dev_targets.csv');yd=Y['Dev']
assert len(meta)==15
terms10=[];summary10=[];stats10=[]
for m in methods:
 for k in seeds:
  name=f'{m}_{k}'
  z=load(Path(meta[name]['adapter']),'dev',gold(ds,'dev')) if hm else raw(out/'Dev'/(name+'.f32'))
  quality(ds,name,'Dev',z)
  p=expit(z);q=dev.Raw.to_numpy()
  if m!='Raw':q=q+(dev['FullMix' if 'Mix' in m else 'FullSAIP'].to_numpy()-q)*(.5 if m.startswith('Half') else 1)
  I=risk(q,p);cross=2*np.mean((p-q)*(q-yd));T=risk(yd,q)
  assert np.isclose(I+cross+T,risk(yd,p))
  terms10.append(dict(name=name,teacher=T,imitation=I,cross=cross,student=risk(yd,p),A_stu=np.mean((yd-p)*(dev.FullSAIP-dev.Raw)) if m=='Raw' else None))
save(ds+'_decomposition',terms10)
for sp in (['test','unseen'] if hm else ['PB','Math']):
 mask=np.repeat(keep,8) if sp=='Math' else slice(None)
 y=labels(ds,sp) if hm else Y[sp][mask]
 W=weights(y,None if hm else np.asarray(groups[sp])[mask])
 arr={}
 for m in methods:
  vals=[]
  for k in seeds:
   name=f'{m}_{k}'
   z=load(out/'hm'/name/'test',sp,gold(ds,sp)) if hm else raw(out/sp/(name+'.f32'))[mask]
   a=evaluate(ds,sp,name,y,z,meta[name],W)
   p=expit(z);e=np.abs(W@((p-y)[:,None]*(np.minimum((15*p).astype(int),14)[:,None]==np.arange(15)))).sum(1)/W.sum(1)
   vals.append(np.c_[a[:,[0,1,3,4,5]],e])
  arr[m]=np.mean(vals,0)
  cols=['AUROC','AP','F1_dev','Brier','Platt','ECE']
  summary10.append(dict(split=sp,method=m,**dict(zip(cols,arr[m][0]))))
 for i,j in combinations(methods,2):
  for metric,v in zip(cols,(arr[i]-arr[j]).T):
   lo,hi=np.quantile(v[1:],[.025,.975])
   stats10.append(dict(split=sp,left=i,right=j,metric=metric,delta=v[0],lo=lo,hi=hi,p=(1+sum(abs(v[1:]-v[0])>=abs(v[0])))/len(v)))
 holm([r for r in stats10 if r['split']==sp],'holm60')
holm(stats10,'holm120')
save(ds+'_paired',stats10);save(ds+'_summary',summary10);save(ds+'_quality',audit)
allqa=pd.concat([pd.read_csv(f) for f in [out/'quality.csv',*out.glob('*_quality.csv')]])
save('flags',allqa[allqa.status=='FLAG'])

from static import *
S=A/'supplement'
for ds in ['hm','evade']:
 hm=ds=='hm';D=S/ds;D.mkdir(exist_ok=True);P=N/ds
 for f in P.glob('*.py'):
  src=f.read_text()
  if f.name=='train.py':
   src=src.replace('[42]','[41,42,43]').replace('assert len(frozen)==6','assert len(frozen)==18').replace('   import train_three',"   if seed==42 and 'Rule' not in k:continue\n   import train_three").replace('  for smoke in [True,False]:\n   train(k','  if seed==42:continue\n  for smoke in [True,False]:\n   train(k')
  (D/f.name).write_text(src)
 if hm:
  obj=read(P/'targets.json');x=loadimg('HM','train','Qwen3');ids=list(next(iter(obj.values())).keys())
  b=np.array([x[i][1] for i in ids])
  for k,v in [('flip',.2),('sigma',2.)]:
   u=noisy(b,k,v,101);assert np.allclose(expit(np.minimum(u,[x[i][0] for i in ids])/4),[obj[k+'1.0'][i] for i in ids])
   obj[k+'Rule']=dict(zip(ids,expit(u/4)))
  (D/'targets.json').write_text(json.dumps(obj))
 else:
  for f in P.glob('M_OffKD_*.json'):(D/f.name).write_bytes(f.read_bytes())
(S/'stats.py').write_text((N/'stats.py').read_text().replace('[42]','[41,42,43]').replace('  reuse=base',"  if seed==42 and base!='Raw' and 'Rule' not in base:continue\n  reuse=base"))
rr=read(Path('../datasets/evade-bench/dev_seen.json'));x=loadimg('EVADE','dev_seen','Qwen3');x=np.array([x[r['id']] for r in rr]);z=x[:,0];b=x[:,1:];y=np.array([r['label'] for r in rr])
from scipy.special import softmax
out=[]
for mode,c in [('raw',b),('shift',b-b.mean(0)+z.mean()),('zscore',(b-b.mean(0))/b.std(0)*z.std()+z.mean())]:
 d=targets('EVADE',z,c)
 for tau in [.25,.5,1,2,4]:
  d['smooth'+str(tau)]=.25*z+.75*(softmax(c/tau,axis=1)*c).sum(1)
 for k,v in d.items():out.append(dict(mode=mode,method=k,**metrics(y,expit(v/4))))
pd.DataFrame(out).to_csv(S/'smooth.csv',index=False)

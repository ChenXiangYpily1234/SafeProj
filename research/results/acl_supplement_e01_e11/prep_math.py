from shared import *
from scipy.special import expit
source_gate()
d=Path(__file__).parent/'math'
names=['NoisyOR','Hard','NormG','NormActive']
def proj(y,x,w):
 v=y;a=.25*y;b=.25;k=0
 for u in sorted(x):
  if u>=v:break
  k+=1;a+=u*w;b+=w;v=a/b
 return v,k
def active(y,x):
 # With k weakest steps included, total rule weight is .75; the next step joins iff below current v.
 z=y
 for k,u in enumerate(sorted(x),1):
  if u>=z:break
  z=.25*y+.75*np.mean(sorted(x)[:k])
 assert abs(z-(.25*y+.75*np.mean([v for v in x if v<z]) if min(x)<z else y))<1e-9
 return z
data=[]
for r,x in zip(load('train'),rows(CACHE/'train/scores.jsonl'),strict=True):
 assert r['id']==x['id'] and len(r['steps'])==len(x['steps'])
 y=x['overall'];u=x['steps'];G=len(u)
 data.append([-np.expm1(-24/G*np.logaddexp(0,np.array(u)/3).sum()),expit(min(y,min(u))/3),expit(proj(y,u,.75/G)[0]/3),expit(active(y,u)/3)])
a=np.array(data,'d');assert a.shape==(7956,4) and np.isfinite(a).all()
unique(d/'targets.f64',a.tobytes())
save(d/'preregister.json',dict(targets=sha(d/'targets.f64'),methods=names,teacher=sha(CACHE/'train/scores.jsonl'),order='seed42,41,43 across methods; lowest Brier earliest',summary={k:[float(v.mean()),float(np.mean(v>.99)),float(np.mean(v<.01))] for k,v in zip(names,a.T)}))

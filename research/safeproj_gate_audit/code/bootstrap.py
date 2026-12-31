"""Fixed bootstrap plan. E always weights rows equally after drawing whole clusters."""
from common import *
B=10_000;FRACTIONS=(.2,.5,1.0);SEED=42
@functools.lru_cache(None)
def design(ds,sp,mode='group'):
 a=idx(ds,sp);y=np.array([int(v['label']) for v in a])
 if ds=='PB':
  g=[r['problem_id'] for r in a]
 elif mode=='labels':g=[v['sample_id'] for v in a]
 else:g=[v['content_group'] for v in a]
 units,inv=np.unique(g,return_inverse=True)
 cnt=np.bincount(inv);pos=np.bincount(inv,weights=y).astype(int)
 # Preserve label proportions with intact mixed-label clusters. Each stratum
 # receives randomized balanced rounding for partial (20%,50%) draws.
 tags=np.full(len(cnt),0) if ds=='PB' else np.where(pos==0,0,np.where(pos==cnt,1,2))
 strata=[np.flatnonzero(tags==i) for i in np.unique(tags)]
 return y,units,inv,cnt,strata
def weights(ds,sp,fraction=1.,mode='group',n=B,seed=SEED,expand=True):
 y,units,inv,cnt,strata=design(ds,sp,mode)
 size=int(np.floor(len(units)*fraction+.5))
 rng=np.random.default_rng(seed)
 # One offset per draw for unbiased rounding while preserving total units.
 offsets=rng.random(n) if fraction!=1 else np.zeros(n)
 cum=0;start=np.zeros(n,dtype=int)
 w=np.zeros((n,len(units)),np.uint16)
 for s in strata:
  cum+=len(s)
  end=np.floor(cum*size/len(units)+offsets).astype(int);counts=end-start;start=end
  for count in np.unique(counts):
   sub=np.flatnonzero(counts==count)
   if not count:continue
   for j in range(0,len(sub),250):
    jj=sub[j:j+250];draws=rng.choice(s,(len(jj),count))
    np.add.at(w,(jj[:,None],draws),1)
 assert np.all(w.sum(1)==size)
 return np.ascontiguousarray(w[:,inv]) if expand else w
def drawinfo(ds,sp,fraction,mode='group'):
 _,units,_,cnt,strata=design(ds,sp,mode)
 return dict(fraction=fraction,original_units=len(units),sampled_units=int(np.floor(len(units)*fraction+.5)),original_rows=int(cnt.sum()),strata='|'.join(map(str,map(len,strata))),resampling=('problem' if ds=='PB' else 'label only' if mode=='labels' else 'negative / positive / mixed content clusters'),draws=B,rng_seed=SEED)
def centered_p(x,point):
 return float((1+np.sum(abs(x-point)>=abs(point)))/(len(x)+1))
def holm(rows,field='P_Raw',dest='P_Holm',slots=None):
 a=[r for r in rows if isinstance(r.get(field),(float,int))]
 m=len(a) if slots is None else slots
 assert len(a)<=m
 v=0.
 for j,r in enumerate(sorted(a,key=lambda z:z[field])):
  v=max(v,min(1.,r[field]*(m-j)));r[dest]=v
def stat_cols(name,values):
 l,h=ci(values)
 return {name+'_mean':float(np.mean(values)),name+'_p025':l,name+'_p975':h}
def clustered_values(ds,sp,x,fraction=1.,mode='group'):
 w=weights(ds,sp,fraction,mode,expand=False);_,units,inv,cnt,_=design(ds,sp,mode)
 arr=np.asarray(x);assert arr.shape[0]==len(inv)
 val=np.zeros((len(units),)+arr.shape[1:],float);np.add.at(val,inv,arr)
 block=w.astype(float)
 return (block@val)/(block@cnt).reshape((-1,)+(1,)*(arr.ndim-1))

"""Independent SAIP check by one-dimensional bisection and exhaustive OR witnesses.
No sorting/active set is used in the check. Only aggregate residuals are stored;
the logits and target probabilities are read from the registered original inputs.
"""
from targets import *
from scipy.special import expit
def kl(x,t):
 # Bernoulli KL(sigmoid(x) || sigmoid(t)) in natural coordinates.
 return expit(x)*(x-t)+np.logaddexp(0.,t)-np.logaddexp(0.,x)
def solve(z,b,s):
 m=b.shape[1];a=s.alpha;t=s.T
 is_or=s.rubric=='OR24'
 assert np.all(np.isfinite(z)) and np.isfinite(b[:,0]).all()
 assert s.rubric in ('SINGLE','AND','OR24') and (not is_or or m==24)
 ok=np.isfinite(b)
 assert ok.all() or (s.rubric=='AND' and (b[~ok]==np.inf).all())
 mn=np.minimum(z,np.where(ok,b,np.inf).min(1))
 mx=np.maximum(z,np.where(ok,b,-np.inf).max(1))
 shape=(len(z),m if is_or else 1)
 lo=np.broadcast_to(mn[:,None],shape).copy()
 hi=np.broadcast_to(mx[:,None],shape).copy()
 if is_or:
  def grad(v):
   # For each pinned coordinate k, r_k=r_Y. All others are capped at r_Y.
   d=np.minimum(v[:,:,None]-b[:,None,:],0.).sum(2)
   return (1-a)*(v-z[:,None])+a*(d+np.maximum(v-b,0.))
 else:
  def grad(v):
   # For input v each rule logit below v is lifted to v.
   return (1-a)*(v-z[:,None])+a*np.maximum(v-b,0.).sum(1,keepdims=True)
 assert np.all(grad(lo)<=0) and np.all(grad(hi)>=0)
 for _ in range(100):
  v=(lo+hi)/2
  neg=grad(v)<0
  lo=np.where(neg,v,lo);hi=np.where(neg,hi,v)
 v=np.where(abs(grad(lo))<=abs(grad(hi)),lo,hi)
 resid=abs(grad(v)).max();tol=abs(hi-lo).max()
 rindex=np.arange(len(z))
 if is_or:
  ry=np.minimum(b[:,None,:],v[:,:,None])
  ix=np.arange(m);ry[:,ix,ix]=v
  assert np.array_equal(ry.max(2),v)
  cost=(1-a)*kl(v/t,z[:,None]/t)+a*kl(ry/t,b[:,None,:]/t).sum(2)
  best=np.argmin(cost,axis=1)
  anchor=b.argmax(1)
  gap=cost[rindex,anchor]-cost.min(1)
  vstar=v[rindex,anchor];best_value=v[rindex,best]
  # Multiple witnesses may be active. Test the pooled verdict as well as the cost.
  drift=np.abs(expit(vstar/t)-expit(best_value/t))
  optimal=cost.min(1)
  pin_count=np.sum(ry[rindex,anchor,:]==vstar[:,None],1)
  stats=dict(max_anchor_cost_gap=max(gap),max_anchor_q_gap=max(drift),multiple_active=int(sum(pin_count>1)),witnesses=len(z)*m)
 else:
  vstar=v[:,0];best_value=vstar
  ry=np.maximum(b,v)
  assert np.all(ry>=v)
  # Skip the padded positions, which are not rule observations.
  optimal=(1-a)*kl(vstar/t,z/t)+a*kl(np.where(ok,ry,0)/t,np.where(ok,b,0)/t).sum(1)
  stats=dict(max_anchor_cost_gap=0.,max_anchor_q_gap=0.,multiple_active=int(sum(np.sum(ry==v,1)>1)),witnesses=len(z))
 assert np.isfinite(optimal).all()
 return expit(best_value/t),dict(**stats,max_stationarity=resid,max_bracket=tol,min_cost=optimal.min(),sum_cost=optimal.sum())
def run(k,sp):
 s=SET[k]
 if sp=='dev':x0,x1,_,ids=dev(k)[:4]
 else:x0,x1,ids=train(k)[:3]
 assert ids==readids(s.ds,sp)
 if s.ds=='PB':
  family='R5_Train' if sp=='train' else 'R10_H1024' if s.H==1024 else 'R3_Qwen'
  z,b=mathq(family,s.H,s.L)[2:4]
 else:z,b=vload(k,sp)[:2]
 assert len(z)==len(b)==len(x1)==len(ids)
 res=[];out0=[]
 for i in range(0,len(z),500):
  v,diagnostic=solve(z[i:i+500],b[i:i+500],s)
  res.append(diagnostic);out0.extend(v)
 abs_err=np.abs(np.array(out0)-x1);rawerr=np.max(abs(expit(z/s.T)-x0))
 vmax={u:max(v[u] for v in res) for u in res[0] if u.startswith('max_')}
 info=dict(setting=k,split=sp,rubric=s.rubric,temperature=s.T,alpha=s.alpha,H=s.H,L=s.L,n=len(z),rule_count=int(np.isfinite(b).sum()),subproblems=sum(r['witnesses'] for r in res),id_order=ihash(ids),
           max_q0_abs=rawerr,max_q1_abs=abs_err.max(),mean_q1_abs=abs_err.mean(),f32_differences=int((np.array(out0,'<f4')!=x1.astype('<f4')).sum()),
           **vmax,minimum_KL=min(r['min_cost'] for r in res),mean_KL=sum(r['sum_cost'] for r in res)/len(z),n_with_multiple_active_rules=sum(r['multiple_active'] for r in res))
 assert max(rawerr,abs_err.max(),vmax['max_anchor_q_gap'])<1e-12,info
 assert info['minimum_KL']>-1e-12 and vmax['max_stationarity']<1e-10 and vmax['max_bracket']<1e-12 and vmax['max_anchor_cost_gap']<1e-12,info
 print(k,sp,info['max_q1_abs'],info['f32_differences'],flush=True)
 return info
def main():
 checkref();rows=[]
 for k in SET:
  for sp in ('dev','train'):
   if sp=='train' and k in ('HM_IV','PB1024_512'):continue
   rows.append(run(k,sp))
 assert len(rows)==30
 dump('checks/projection_exhaustive.csv',rows)
 print('rows',sum(r['n'] for r in rows),'subproblems',sum(r['subproblems'] for r in rows),'max error',max(r['max_q1_abs'] for r in rows))
if __name__=='__main__':main()

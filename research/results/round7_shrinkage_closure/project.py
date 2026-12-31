from mix import *
from scipy.optimize import brentq
from scipy.special import logit
import sys
def save(name,rows):
 with (O/(name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def solver(z,b):
 a=np.sort(b,axis=1)
 s=np.c_[np.zeros(len(z)),np.cumsum(a,axis=1)]
 den=3*(1+3*np.arange(s.shape[1]))
 return lambda offset=0:expit(((z[:,None]+offset+3*s)/den).min(1))
def main():
 llama='llama' in sys.argv
 ids,d=read_train(O/'llama' if llama else P/'kd')
 alg={'LS':lambda z,b:solver(z,b)(),'LM':mix}
 if llama:
  targets('CD',ids,{f'{m}{i}{j}':f(d[i][0],d[j][1]) for m,f in alg.items() for i in range(2) for j in range(2)})
  return
 old=list(csv.DictReader(open(P/'E28_targets.csv')))
 assert [r['id'] for r in old]==ids
 for i,j,k in [(0,0,2),(0,1,5),(1,0,8),(1,1,4)]:
  err=max(abs(solver(d[i][0],d[j][1])()-[float(r['S'+str(k)]) for r in old]))
  print(k,err);assert err<1e-12
 ymap={v['id']:v['label'] for v in map(json.loads,open('results/math_prm800k_seed42/data/annotations.jsonl'))}
 y=np.array([ymap.get(i,np.nan) for i in ids])
 rows=[];out={}
 for i in [1,0]:
  z,b=d[i];f=solver(z,b);raw=expit(z/3);u=f()
  for rho in [0,.25,.5,.75,1]:
   p2=raw+rho*(u-raw)
   def root(fun):return brentq(lambda t:fun(t).mean()-p2.mean(),0,1e4) if rho!=1 else 0
   shift=root(f);post=lambda t:expit(logit(u)+t);bias=root(post)
   for name,q in dict(P1=post(bias),P2=p2,P3=f(shift)).items():
    assert abs(q.mean()-p2.mean())<1e-11
    up=q>raw+1e-12
    rows.append(dict(cap=128*4**i,rho=rho,method=name,shift=shift,mu=shift/12,bias=bias,raw=raw.mean(),p0=u.mean(),mean=q.mean(),Brier=np.nanmean((q-y)**2),up=up.mean(),n_label=np.isfinite(y).sum(),up_neg=np.mean(up[np.isfinite(y)]&(y[np.isfinite(y)]==0)),up_delta=np.nanmean(up*((q-y)**2-(raw-y)**2))))
    if rho==.5:out[name+str(i)]=q
 save('E37_train',rows);targets('EF',ids,out)
if __name__=='__main__':main()

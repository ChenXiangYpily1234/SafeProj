"""E5. Per-student uncalibrated Dev risk, no probability ensembling.
Group bootstrap only along the sample axis. Save signed terms as well as levels.
"""
from policies import *
from gates import dev,mathq
from bootstrap import B,weights
TERMS=['Target','Imitation','Cross','Student']
def decompose(p,q,y):
 e=p-q;d=q-y
 x=np.stack([d*d,e*e,2*d*e,(p-y)**2],axis=-1)
 err=abs(x[...,:3].sum(-1)-x[...,3])
 assert np.max(err)<1e-14
 return x
@functools.lru_cache(None)
def weight(ds):
 w=weights(ds,'dev').astype(float);return w/w.sum(1,keepdims=True)
def statblock(ds,x):
 # S x N x 4. Keep one group draw in common for every seed.
 point=x.mean(1)
 boots=(weight(ds)@x.transpose(1,0,2).reshape(len(x[0]),-1)).reshape(B,len(x),4)
 return point,boots
def terms_rec(point,b):
 d={n:float(c) for n,c in zip(TERMS,point,strict=True)}
 for j,n in enumerate(TERMS):d[n+'_lo'],d[n+'_hi']=ci(b[:,j])
 d['identity_residual']=float(point[3]-point[:3].sum())
 assert abs(d['identity_residual'])<3e-14
 return d
def magnitude_groups(u):
 mag=abs(u);nz=mag>0;cuts=np.unique(np.quantile(mag[nz],[.2,.4,.6,.8])) if nz.any() else []
 g=np.zeros(len(mag),int);g[nz]=np.searchsorted(cuts,mag[nz],side='left')+1
 for i in np.unique(g):
  mask=g==i
  yield ('zero' if not i else f'positive_{i}'),mask,','.join(map(str,cuts)) or N
def features(ds,q):
 ii=idx(ds,'dev');z={'confidence':abs(q-.5)}
 for k in (('n_steps','problem_chars','solution_chars') if ds=='PB' else ('width','height','image_bytes')):
  z['log1p_'+k]=np.log1p([float(r[k]) for r in ii])
 return {k:v for k,v in z.items() if np.std(v)>0}
def slopes(v,ds,q,u,a,b):
 # Estimate within-setting association per SD increase in movement, controlling for
 # confidence and observed length proxies. Fixed sample standardization for all draws.
 A=features(ds,q);y=b-a;n=len(y)
 for var,w in [('abs_u',np.abs(u)),('u_squared',u*u)]:
  if w.std()==0:continue
  for adjusted in [False,True]:
   cols=[w]+(list(A.values()) if adjusted else [])
   X=np.stack([np.ones(n)]+[(x-x.mean())/x.std() for x in cols],1);K=X.shape[1]
   t=np.linalg.lstsq(X,y,rcond=None)[0][1,:]
   m=np.c_[X,y];moments=(X[:,:,None]*m[:,None,:]).reshape(n,-1)
   moments=(weight(ds)@moments).reshape(B,K,K+4)
   cov=moments[:,:,:K];rhs=moments[:,:,K:]
   ok=np.linalg.cond(cov)<1e10
   est=np.linalg.solve(cov[ok],rhs[ok])[:,1,:]
   for j,name in enumerate(TERMS):
    l,h=ci(est[:,j]) if ok.any() else (M,M)
    yield dict(view=v.name,setting=v.k,contrast='Full-Raw',n=n,predictor=var,predictor_sd=np.std(w),term=name,adjusted=adjusted,controls='|'.join(A) if adjusted else N,per_sd=t[j],CI_Lower=l,CI_Upper=h,n_full_rank_draws=int(sum(ok)),excluded_singular=int(sum(~ok)),interpretation='within task, observational')
def magnitude(v,ds,a,b,comp,rows,sl):
 u=b-a
 if not {'Raw','Full'}<=set(comp):return
 avg={k:z.mean(0) for k,z in comp.items()}
 sl.extend(slopes(v,ds,a,u,avg['Raw'],avg['Full']))
 for tag,mask,edges in magnitude_groups(u):
  info=dict(view=v.name,setting=v.k,split='dev',bin=tag,n=int(sum(mask)),n_groups=len(set(groups(ds,'dev')[mask])),abs_min=min(abs(u[mask])),abs_max=max(abs(u[mask])),mean_u=u[mask].mean(),mean_u_squared=np.mean((u[mask])**2),confidence=abs(a[mask]-.5).mean(),boundaries_positive=edges)
  for k in ['Raw','Half','Full']:
   if k not in comp:continue
   z=avg[k];row=dict(**info,tier=k)
   row.update({n:z[mask,j].mean() for j,n in enumerate(TERMS)})
   for key,baseline in [('minus_Raw','Raw'),('minus_Full','Full')]:
    row.update({f'{n}_{key}':(z[mask,j]-avg[baseline][mask,j]).mean() for j,n in enumerate(TERMS)})
   for s,delta in zip(SEEDS,comp[k]-comp['Raw']):row[f'student_delta_{s}']=delta[mask,3].mean()
   rows.append(row)
def main():
 checkref();db=recs();G=gates_table();ab=[];dl=[];ps=[];gr=[];sl=[];ratios=[];history=[]
 for v in list(views(db).values())+[View('HM_warmup6','HM_Qwen3','test',('primaryHM__Raw',None,'primaryHM__SAIP'),{},'legacy',True,'6 warmup steps, historical supplementary branch')]:
  if v.split!='test':continue
  ds=v.ds;a,b,y,ids=dev(v.k)[:4];assert ids==readids(ds,'dev')
  rho,pol=policy_map(v,G[v.k]);arms={}
  if v.name=='HM_seen':
   pol['M3']='R8HM__R8_HM_ShrinkSAIP_DevRho'
   pol['M4']=None
  for method,r in rho.items():
   stem=pol[method]
   if method=='M2' and not v.comparable:continue
   if not stem or r in arms or not all((v.uid(stem,s),'dev') in db for s in SEEDS):continue
   arm={0.:'Raw',.5:'Half',1.:'Full'}.get(r,method)
   arms[r]=arm,stem
  comp={};bs={};names={}
  for r,(arm,stem) in arms.items():
   q=a+r*(b-a)
   x=np.stack([decompose(expit(zget(v.uid(stem,s),'dev')),q,y) for s in SEEDS])
   comp[arm]=x;names[arm]=stem
   for j,s in enumerate(SEEDS):assert abs(x[j,:,3].mean()-float(db[v.uid(stem,s),'dev']['Brier']))<1e-14
   point,boots=statblock(ds,x);bs[arm]=boots
   header=dict(view=v.name,setting=v.k,scope=v.role,split='dev',tier=arm,rho=r,student=stem,n=len(y),groups=len(set(groups(ds,'dev'))),n_seeds=3,draws=B,protocol=v.memo)
   ab.append(dict(**header,**terms_rec(point.mean(0),boots.mean(1)),**{n+'_sd':np.std(point[:,k],ddof=1) for k,n in enumerate(TERMS)}))
   assert 'Raw' in comp
   for j,s in enumerate(SEEDS):
    rec=terms_rec(point[j],boots[:,j]);delta=terms_rec((x[j]-comp['Raw'][j]).mean(0),boots[:,j]-bs['Raw'][:,j])
    ps.append(dict(**header,seed=s,**rec,**{'delta_'+n:v0 for n,v0 in delta.items()}))
  for arm,ref in [(u,'Raw') for u in comp]+[('Half','Full')]:
   if not {arm,ref}<=set(comp):continue
   delta=(comp[arm]-comp[ref]).mean(1);draw=bs[arm]-bs[ref]
   row=dict(view=v.name,setting=v.k,scope=v.role,split='dev',contrast=arm+'-'+ref,n=len(y),n_seeds=3,draws=B,**terms_rec(delta.mean(0),draw.mean(1)),**{n+'_sd':np.std(delta[:,k],ddof=1) for k,n in enumerate(TERMS)})
   for j,s in enumerate(SEEDS):row['student_'+str(s)]=delta[j,3]
   row['seeds_reversing']=int(np.sum((delta[:,0]<0)&(delta[:,1]<0)&(delta[:,2]>0)&(delta[:,3]>0)))
   row['seeds_negative_cross_raw']=int(np.sum(comp['Raw'][:,:,2].mean(1)<0))
   dl.append(row)
  if set(comp)>={'Raw','Half','Full'}:
   tmp=np.stack([comp[k][:,:,3].mean(1) for k in ['Raw','Half','Full']])
   boots=np.stack([bs[k][:,:,3] for k in ['Raw','Half','Full']])
   for j,s in enumerate([*SEEDS,'mean']):
    raw,half,full=tmp[:,j] if j<3 else tmp.mean(1)
    br,bh,bf=boots[:,:,j] if j<3 else boots.mean(2)
    den=full-raw;num=full-half;lo,hi=ci(bf-br)
    r=(bf-bh)/(bf-br) if np.all(bf!=br) else None
    rat=(num/den if den>0 else N)
    ratios.append(dict(view=v.name,setting=v.k,split='dev',seed=s,Raw=raw,Half=half,Full=full,excess_denominator=den,full_minus_half=num,excess_reduction=rat,nonpositive_denominator_share=float(np.mean(bf<=br)),denominator_lower=lo,denominator_upper=hi,ratio_ci_lower=ci(r)[0] if lo>0 and r is not None else N,ratio_ci_upper=ci(r)[1] if lo>0 and r is not None else N))
  magnitude(v,ds,a,b,comp,gr,sl)
  if v.k in ['PB512_512','PB128_128','EVADE_Qwen3','HM_Qwen3']:
   print(v.name,[(r['contrast'],[round(r[k],7) for k in TERMS],r['seeds_reversing']) for r in dl if r['view']==v.name and r['contrast'] in ('Half-Raw','Full-Raw')],flush=True)
 dump('risk_decomposition_absolute.csv',ab);dump('risk_decomposition_delta.csv',dl);dump('risk_decomposition_per_seed.csv',ps)
 dump('correction_magnitude_analysis.csv',gr);dump('magnitude_adjusted.csv',sl);dump('excess_risk_reduction.csv',ratios)
 for r in ratios:
  if r['view']=='PB512_512':print(r['seed'],r['excess_reduction'],r['nonpositive_denominator_share'])
if __name__=='__main__':main()

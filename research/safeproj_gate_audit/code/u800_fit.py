"""Fit 800/50 once, all historical teacher endpoints. No use of Test or student logits."""
from gate800_50_lock import *
from continuous_gate800_50 import select_continuous,_N,_TOP
from dual800 import witness,f,frac
from continuous_transfer import fold_design
from stability import sets
from bootstrap import weights
from targets import train,tag_hash,SET

def independent(ds,y,g):
 ids,inv=np.unique(g,return_inverse=True)
 cnt=np.bincount(inv);plus=np.bincount(inv,weights=y)
 tags=np.where(plus==0,0,np.where(plus==cnt,1,2)) if ds!='PB' else np.zeros(len(cnt))
 rng=np.random.default_rng(42)
 w=np.zeros((800,len(ids)),np.uint16)
 for z in np.unique(tags):
  idx=np.nonzero(tags==z)[0]
  dr=rng.choice(idx,(800,len(idx)))
  for j,indices in enumerate(dr):w[j,idx]=np.bincount(indices,minlength=len(ids))[idx]
 assert np.all(w.sum(1)==len(ids))
 return w[:,inv]
def fit(name,s,a,b,y,role,g,fold,mask,w,old):
 assert np.array_equal(yget(s,'dev'),y)
 check=~mask if fold>=0 else mask
 i=mask
 z=select_continuous(a[i],b[i],y[i],g[i],stratify_labels=s!='PB')
 assert z.groups==len(set(g[i]))
 co=np.stack(((y[i]-a[i])*(b[i]-a[i]),(b[i]-a[i])**2),1)
 c,d=co.mean(0)
 h=frac(2*c,d,1)
 C,D0=(w@co/w.sum(1)[:,None]).T
 p,bound=witness(C,D0,z.rho,h)
 assert abs(z.teacher_excess_upper_tail-bound['upper'])<1e-13
 r=z.rho
 assert z.teacher_excess_upper_tail<=1e-14 and z.teacher_draw_harm<50/800 and z.teacher_excess<=1e-14
 row=dict(setting=name,dataset=s,scope=role,fold=fold,n_fit=i.sum(),n_eval=check.sum(),units=z.groups,draws=800,worst=50,seed=42,
           rho=r,rho_10000=float(old['teacher_tail_rho']),delta_rho=r-float(old['teacher_tail_rho']),
           direct=z.direct,prox=z.proximal,gamma=z.gamma,cap=z.cap,limit=h,teacher_C=c,teacher_D=d,allowed_gap=-bound['upper'],
           prob_positive=z.teacher_draw_harm,full_change=z.teacher_excess,weights_sha=vhash(w,'<u2'),q0_sha=vhash(a[i]),q1_sha=vhash(b[i]),y_sha=vhash(y[i],'u1'),**bound)
 for lab,t in [('Raw',0.),('Full',1.),('direct',z.direct),('prox',z.proximal),('gate800',r),('gate10000',row['rho_10000'])]:
  row[lab+'_tail']=f(t*(t*D0-2*C))
  row[lab+'_Brier']=meanrisk(a[check]+t*(b[check]-a[check]),y[check])
  if t<=h+1.e-13:assert bound['upper']<=row[lab+'_tail']+2.e-13
 assert abs(row['gate800_tail']-z.teacher_excess_upper_tail)<1.e-13
 return row,p,C,D0
def main():
 reg=locked()
 assert (_N,_TOP)==(800,50)
 old={(r['setting'],int(r['fold'])):r for file in ['continuous_transfer','checks/continuous_folds'] for r in table(D/(file+'.csv'))}
 allrows=[];folds=[];bundle={};src=list(sets());indices=[]
 for ds in ('HM','EVADE','PB'):
  units,inv,fo,_=fold_design(ds)
  y=yget(ds,'dev');g=groups(ds,'dev')
  assert np.array_equal(g,units[inv])
  for fold in [-1,0,1,2,3,4]:
   fitrows=fo[inv]!=fold
   w=independent(ds,y[fitrows],g[fitrows])
   if fold==-1:
    assert np.array_equal(w,weights(ds,'dev',n=800))
    bundle['draw_'+ds]=w
   indices.append(dict(dataset=ds,fold=fold,draws=800,sha=vhash(w,'<u2'),ids=ihash(np.array(readids(ds,'dev'))[fitrows])))
   for k,s,a,b,yy,role in src:
    if s!=ds:continue
    z,p,c,d=fit(k,s,a,b,yy,role,g,fold,fitrows,w,old[k,fold])
    if fold>=0:folds.append(z);continue
    bundle['dual_'+k]=p;bundle['C_'+k]=c;bundle['D_'+k]=d
    allrows.append(z)
    if role=='Table15':print(k,z['rho_10000'],'->',z['rho'],z['upper'],flush=True)
 assert len(allrows)==66 and len(folds)==330
 for r in allrows:
  sub=[z for z in folds if z['setting']==r['setting']]
  assert len(sub)==5 and sum(v['n_eval'] for v in sub)==500
  for m in ['Raw','Full','prox','direct','gate800','gate10000']:
   r['oof_'+m]=sum(v[m+'_Brier']*v['n_eval'] for v in sub)/500
  r['fold_sd']=np.std([v['rho'] for v in sub],ddof=1)
 assert len({r['setting'] for r in allrows})==66
 dump('gate800_weights.csv',allrows)
 dump('checks/gate800_folds.csv',folds)
 dump('checks/gate800_indices.csv',indices)
 np.savez_compressed(out('draws/gate800.npz'),**bundle)
 dest=root/'fitted.json'
 files=['gate800_weights.csv','checks/gate800_folds.csv','checks/gate800_indices.csv','code/u800_fit.py','code/dual800.py','code/stability.py','code/continuous_transfer.py','continuous_transfer.csv','checks/continuous_folds.csv']
 note=dict(registration=reg,sources={rel(D/f):digest(D/f) for f in files},arrays={k:vhash(v,'<u2' if k.startswith('draw_') else '<f8') for k,v in bundle.items()})
 if not dest.exists():dumpjson(dest,dict(utc=datetime.now(timezone.utc).isoformat(),**note))
 v=read(dest);v.pop('utc');assert v==note
 print('global certificates',len(allrows)+len(folds),max(abs(v['primal_dual_gap']) for v in allrows+folds))
if __name__=='__main__':main()

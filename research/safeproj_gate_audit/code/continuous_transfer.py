"""No new weights selected via Test. Group cross-fitting for teacher risks only."""
from continuous_fit import terms,feasible,optimum,objective,check,TOP
from common import *
from stability import sets
from universal_lock import scope
from bootstrap import design,weights,B
def fold_design(ds):
 y,g,ids,ct,strata=design(ds,'dev');rng=np.random.default_rng(42)
 f=np.full(len(g),-1,int);offset=0
 for u in strata:
  order=rng.permutation(u);f[order]=(np.arange(len(order))+offset)%5;offset+=len(order)
 assert min(f)==0 and max(f)==4
 return g,ids,f,strata
def within(ds,fold):
 g,ids,f,strata=fold_design(ds)
 if fold<0:return weights(ds,'dev'),len(f),np.ones(len(ids),bool)
 w=np.zeros((B,len(g)),np.uint16);rng=np.random.default_rng(42)
 for u in strata:
  a=u[f[u]!=fold]
  if not len(a):continue
  for j in range(0,B,250):
   rows=np.arange(j,min(j+250,B))
   draw=a[rng.integers(len(a),size=(len(rows),len(a)))]
   np.add.at(w,(rows[:,None],draw),1)
  assert (w[:,u].sum(axis=1)==len(a)).all()
 assert w[:,f==fold].sum()==0
 assert np.all(w.sum(1)==sum(f!=fold))
 return np.ascontiguousarray(w[:,ids]),int(sum(f!=fold)),f[ids]==fold
def compute(src,train,w,n,hold,fold,ds):
 k,_,a,b,y,role=src
 assert np.array_equal(y,yget(ds,'dev'))
 if fold>=0:assert not np.any(w[:,hold]) and np.all(hold!=train)
 x=terms(a,b,y);cc=x[train].mean(0)
 A=w@x/n
 c,d=cc;g=c/d if d else N
 cap,rcap=feasible(A,cc)
 r=optimum(A,cap)
 new=check(A,r,cap)
 arr=dict(Raw=0.,Full=1.,direct=min(1,max(0,g)) if d else 0.,prox=min(1,max(0,2*g-1)) if d else 0.,teacher_tail=r)
 out0=dict(setting=k,dataset=ds,scope=role,fold=fold,n_fit=int(train.sum()),n_eval=int(hold.sum()),gamma=g,cap=cap,objective_error=new['objective_minus_numerical_min'])
 assert np.max(abs(terms(a,b,y)[train].mean(0)-cc))==0
 for arm,v in arr.items():
  out0[arm+'_rho']=v
  z=v*(v*A[:,1]-2*A[:,0])
  out0[arm+'_tail']=objective(A,v);out0[arm+'_draw_harm']=np.mean(z>0)
  out0[arm+'_Brier']=meanrisk(a[hold]+v*(b[hold]-a[hold]),y[hold])
 assert out0['teacher_tail_tail']<=1e-14 and out0['teacher_tail_draw_harm']<=.05
 assert out0['teacher_tail_tail']<=min(out0[m+'_tail'] for m,v in arr.items() if v<=cap)+1e-13
 if fold<0:assert out0['teacher_tail_Brier']<=out0['Raw_Brier']+1e-15
 return out0
def main():
 print(scope(),flush=True)
 src=list(sets());rows=[];parts=[];assign=[];meta=[]
 ref={v['setting']:float(v['rho']) for v in table(D/'continuous_weights.csv') if v['method']=='teacher_tail'}
 for ds in ('HM','EVADE','PB'):
  choices=[r for r in src if r[1]==ds]
  units,ids,f,strata=fold_design(ds);names=readids(ds,'dev')
  for i,x in enumerate(names):assign.append(dict(dataset=ds,sample_id=x,group=units[ids[i]],fold=f[ids[i]]))
  for fold in [-1,0,1,2,3,4]:
   w,nu,test=within(ds,fold);n=w.sum(1,keepdims=True)
   fit=~test if fold>=0 else test
   assert test.sum() and fit.sum() and np.all(n>0)
   meta.append(dict(dataset=ds,fold=fold,fit_rows=int(fit.sum()),eval_rows=int(test.sum()),fit_units=nu,hash=vhash(w,'<u2')))
   for r in choices:
    stat=compute(r,fit,w,n,test,fold,ds)
    if fold<0:
     if r[0] in ref:assert abs(stat['teacher_tail_rho']-ref[r[0]])<1e-13
     rows.append(stat)
    else:parts.append(stat)
   print(ds,fold,len(choices),flush=True)
 for row in rows:
  group=[x for x in parts if x['setting']==row['setting']]
  assert len(group)==5 and sum(v['n_eval'] for v in group)==row['n_eval']
  for arm in ['Raw','Full','direct','prox','teacher_tail']:
   row['oof_'+arm]=sum(t[arm+'_Brier']*t['n_eval'] for t in group)/row['n_eval']
   row['oof_sd_'+arm+'_rho']=np.std([v[arm+'_rho'] for v in group],ddof=1)
  for arm in ['Raw','Full','direct','prox']:
   row['oof_minus_'+arm]=row['oof_teacher_tail']-row['oof_'+arm]
  assert abs(row['oof_Raw']-row['Raw_Brier'])<1e-15
  assert abs(row['oof_Full']-row['Full_Brier'])<1e-15
 assert len({r['setting'] for r in rows})==len(src)
 for label in ('Table15','additional'):
  a=[r for r in rows if (r['scope']=='Table15')==(label=='Table15')]
  print(label,len(a),Counter('Raw' if r['teacher_tail_rho']==0 else 'Full' if r['teacher_tail_rho']==1 else 'continuous' for r in a))
  for m in ('Raw','direct','prox'):
   v=np.array([t['oof_minus_'+m] for t in a])
   print(m,float(v.mean()),sum(v<-1e-14),sum(v>1e-14))
 dump('continuous_transfer.csv',rows);dump('checks/continuous_folds.csv',parts)
 dump('checks/continuous_fold_ids.csv',assign);dump('checks/continuous_folds_digest.csv',meta)
if __name__=='__main__':main()

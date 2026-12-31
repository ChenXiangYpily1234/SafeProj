"""Historical three-task conditional macro. Reuse fixed per-task resampling protocol.
Averages are over training-seed scores, never over student probabilities.
"""
from continuous_results import *
def main():
 binding()
 preview='--draft' in sys.argv
 def path(p):return 'checks/preview_'+Path(p).name if preview else p
 db=recs()
 cases=['HM_Qwen3','EVADE_Qwen3','PB512_512']
 order=['Raw','Full',*OPTIONS]
 seeds=np.random.SeedSequence(42).spawn(3)
 evidence=[];by_task=[];q=[];z=[]
 for k,s in zip(cases,seeds):
  ds=SET[k].ds
  reg,arms=aliases(db,k,'test')
  assert all(arms[a] for a in order),(k,arms)
  ids,y=ids_y_for(ds,'test')
  seed=int(s.generate_state(1)[0])
  w=weights(ds,'test',seed=seed)
  sm=next(r for r in table(D/'checks/macro_draws.csv') if r['view']==dict(HM='HM_seen',PB='PB512_512',EVADE='EVADE')[ds])
  assert seed==int(sm['task_bootstrap_seed']) and vhash(w,'<u2')==sm['weight_hash']
  memo={}
  for stem in dict.fromkeys(arms[a] for a in order):
   p=[];bb=[]
   for sd in SEEDS:
    uid=stem+'_'+str(sd);row=db[uid,'test']
    v=zget(uid,'test')
    assert row['id_hash']==ihash(ids) and row['logit_f32_hash']==vhash(v,'<f4')
    bb.append(scoredraws(w,y,v));p.append([float(row['Brier']),float(row['AUROC'])])
    evidence.append(dict(setting=k,uid=uid,seed=sd,task_bootstrap_seed=seed,hash=sm['weight_hash'],units=len(design(ds,'test')[1]),n=len(y)))
   memo[stem]=(np.stack(p),np.mean(bb,axis=0))
  q.append(np.stack([memo[arms[a]][0] for a in order]))
  z.append(np.stack([memo[arms[a]][1] for a in order]))
 p=np.mean(q,axis=0);boot=np.mean(z,axis=0)
 out0=[];draws={}
 comparisons=list(CONTRASTS)+[('prox','direct')]+[(m,base) for m in OPTIONS for base in ('Raw','Full')]
 for a,b in comparisons:
  ia,ib=[order.index(u) for u in (a,b)]
  x,base=p[ia],p[ib]
  for j,m in enumerate(['Brier','AUROC']):
   left=x[:,j];right=base[:,j]
   d=left-right;xb=boot[ia,:,j];yb=boot[ib,:,j]
   draw=xb-yb
   key='_'.join([a,b,m]);draws[key]=draw
   low,high=ci(draw);lo,hi=ci(100*draw/yb)
   ref=next(i for i in table(D/path('continuous_robustness.csv')) if i['cohort']=='three_main' and i['seed']=='mean' and i['policy']==a)
   assert abs(float(ref[m])-left.mean())<1e-13
   row=dict(method=a,reference=b,metric=m,mean_A=left.mean(),mean_B=right.mean(),delta=d.mean(),CI_lo=low,CI_hi=high,relative_delta_pct=100*d.mean()/right.mean(),relative_lo=lo,relative_hi=hi,draws=B,scope='descriptive fixed three tasks. HM common evaluation, PB topic exposure. Not a new task population or training CI.',**{f'delta_{s}':d[i] for i,s in enumerate(SEEDS)})
   for i,k in enumerate(cases):row[k+'_contribution']=(q[i][ia,:,j]-q[i][ib,:,j]).mean()/3
   assert abs(sum(row[k+'_contribution'] for k in cases)-row['delta'])<1e-14
   out0.append(row)
 dump(path('continuous_macro.csv'),out0)
 dump(path('checks/continuous_macro_index.csv'),evidence)
 np.savez_compressed(out(path('draws/continuous/macro.npz')),**draws)
 print('macro',len(out0),'predictions',len(evidence))
if __name__=='__main__':main()

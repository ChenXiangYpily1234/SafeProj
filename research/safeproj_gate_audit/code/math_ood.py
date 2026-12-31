"""Additional diagnostic only. Preserve all primary experiments and E6 families."""
from math_results import *
def inputs(locks):
 dest=D/'stage_c/metrics'
 for r in jobs(locks):
  name=r['name'];cp=Path(r['folder'])
  assert digest(cp/'adapter_model.safetensors')==r['adapter_sha']
  fs={}
  for tag,part in [('Dev','dev'),('Math','math391')]:
   p=dest/tag/(name+'.f32');v=read(p.with_suffix('.json'))
   assert v['adapter']==r['adapter_sha'] and v['sha']==digest(p)
   assert v['source']==digest(R/'math_track_c_final_closure/code/evaluator_c.py')
   if part=='dev':assert digest(cp/'dev.f32')==v['sha']
   fs[part]=[p]
  yield Source('AuditOOD','PB',name,cp,fs,origin='EVAL_ONLY',note='same E2 student, R7 MATH391 evaluation added after E4, historical population')
def main(locks):
 checkref();collect(inputs(locks),'e2_ood');db=recs();gg=gates_table();vx=views(db);out1=[];pairs=[];t=Test(db)
 for k in PBMAP:
  view=k+'_MATH391'
  if view not in vx:continue
  v=vx[view];rho,policy=policy_map(v,gg[k]);assert complete(db,v)
  for method,r in rho.items():
   arm=policy[method]
   if not arm:continue
   records=[]
   for seed in SEEDS:
    uid=v.uid(arm,seed);e=db[uid,v.split];d={m:float(e[m]) for m in METRICS};d['BoN8']=bon(zget(uid,v.split),yget('PB',v.split))
    out1.append(dict(setting=k,method=method,rho=r,seed=seed,student=uid,**d));records.append(d)
   for stat in ('mean','sd'):
    out1.append(dict(setting=k,method=method,rho=r,seed=stat,student=arm,**{m:(np.mean if stat=='mean' else lambda z:np.std(z,ddof=1))([x[m] for x in records]) for m in records[0]}))
  for pair in ('M4-M3','M6-M5','M5-M3','M6-M4','M6-M1','M6-M0','M6-M2'):
   x,y=pair.split('-')
   meta=dict(Dataset=v.ds,Setting=k,Method_A=x,Method_B=y,family='E2 post hoc MATH391 sensitivity',contrast=pair)
   pairs+=t.compare(policy[x],policy[y],v.ds,v.split,meta)
 for rr in pairs:
  rr.update(P_Raw=N,P_Holm=N,Significant=N,Winner=N,notes='descriptive only. Separate from E6.')
 dump('checks/e2_math391.csv',out1);dump('checks/e2_math391_contrasts.csv',pairs);dump('checks/e2_ood_draw_index.csv',t.validations)
if __name__=='__main__':main(sys.argv[1:])

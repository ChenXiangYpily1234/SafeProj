"""All-row paired historical checks for the continuous-only branch.
No weight is selected here. Dev risk terms use the observed students. Missing arms
remain explicit. No new p-values, no exclusions to create a pseudo-holdout.
"""
from continuous_results import *
from continuous_diagnostic_lock import check as locked
from decomp import statblock,terms_rec
from functools import lru_cache
draft='--draft' in sys.argv
def source(name):return table(D/(('checks/preview_' if draft else '')+'continuous_'+name+'.csv'))
@lru_cache(None)
def layout(ds,sp):
 z=idx(ds,sp);key='problem_id' if ds=='PB' else 'content_group'
 tr={r[key] for r in idx(ds,'train')}
 grp=np.array([r[key] for r in z]);overlap=np.array([g in tr for g in grp])
 y=np.array([int(r['label']) for r in z])
 assert np.array_equal(y,yget(ds,sp))
 panels={'label':y.astype(str),'Train group':np.where(overlap,'matched','no exact match')}
 if ds=='PB':
  panels['source']=np.array([r['source_split'] for r in z])
  if sp=='test':
   op={r['sample_id'] for r in table(D/'checks/math_overlap_ids.csv') if r['left']=='train' and r['right']=='test' and r['side']=='test'}
   assert op=={r['sample_id'] for r,v in zip(z,overlap) if v} and len(op)==404
  else:assert sp=='math391' and not overlap.any()
 return grp,panels
def main():
 print(locked(),flush=True)
 db=recs();cases=source('students')
 pred={(r['setting'],r['split'],r['policy'],r['seed']):r for r in cases}
 assert len(pred)==len(cases)
 pairs=[r for r in source('paired')+source('secondary') if r['Metric']=='Brier']
 lookup={(r['Setting'],r['split'],r['Method_A'],r['Method_B']):r for r in pairs}
 assert len(pairs)==len(lookup)
 @lru_cache(None)
 def obs(uid,ds,sp):
  v=db[uid,sp]
  ids=readids(ds,sp)
  y=yget(ds,sp);z=zget(uid,sp)
  assert ihash(ids)==v['id_hash'] and vhash(z,'<f4')==v['logit_f32_hash']
  assert vhash(y,'u1')==v['label_hash']
  p=expit(z);loss=(p-y)**2
  assert abs(loss.mean()-float(v['Brier']))<1e-13
  return p,loss
 def series(k,sp,m,mode):
  ds=SET[k].ds
  uids=[pred[k,sp,m,str(s)]['uid'] for s in SEEDS]
  for s,uid in zip(SEEDS,uids):
   r=pred[k,sp,m,str(s)]
   assert Path(r['checkpoint']).resolve()==Path(db[uid,'dev']['checkpoint']).resolve()
   if sp!='test' and (k,'test',m,str(s)) in pred:
    assert Path(r['checkpoint']).resolve()==Path(pred[k,'test',m,str(s)]['checkpoint']).resolve()
  return np.stack([obs(uid,ds,'dev' if mode=='dev' else sp)[int(mode!='dev')] for uid in uids])
 dev_measures=[];parts=[];directions=[];predictions={};seeds=[*SEEDS,'mean']
 for k in SET:
  ds=SET[k].ds;a,b,y,ids=dev(k)[:4]
  assert ids==readids(ds,'dev') and np.array_equal(y,yget(ds,'dev'))
  valid={r['policy']:r for r in cases if r['setting']==k and r['split']=='test' and r['seed']=='mean' and r['status'] in ('VERIFIED','IDENTICAL')}
  if not valid:
   if not draft:assert k in ('PB1024_512','HM_IV')
   continue
  assert 'Raw' in valid
  local={}
  for m,r in valid.items():
   p=series(k,'test',m,'dev')
   rho=float(r['rho']);q=a+rho*(b-a)
   calc=decompose(p,np.broadcast_to(q,p.shape),y)
   assert calc.shape==(3,len(y),4)
   local[m]=calc
   predictions[k,m]=calc[...,3].mean(1)
  for m,v in local.items():
   info=valid[m];identical=info['stem']==valid['Raw']['stem']
   for effect,z in [('absolute',v),('delta_Raw',v-local['Raw'])]:
    levels,boot=statblock(ds,np.concatenate((z,z.mean(0,keepdims=True)),axis=0))
    for i,s in enumerate(seeds):
     fixed=dict(setting=k,dataset=ds,method=m,rho=info['rho'],split='dev',checkpoint='selected, common evaluation',seed=s,effect=effect,n=len(y),status='IDENTICAL' if effect=='delta_Raw' and identical else 'VERIFIED',arm=info['stem'],alias_of=info['alias_of'],Raw=valid['Raw']['stem'],draws=0 if effect=='delta_Raw' and identical else B)
     val=terms_rec(levels[i],boot[:,i])
     if fixed['draws']==0:
      assert not levels[i].any()
      for field in TERMS:val[field+'_lo']=val[field+'_hi']=N
     dev_measures.append(dict(**fixed,**val))
 for r in pairs:
  k,sp,m,h=[r[t] for t in ('Setting','split','Method_A','Method_B')]
  ds=SET[k].ds
  if r['Comparison_Status'] not in ('VERIFIED','IDENTICAL'):
   directions.append(dict(setting=k,split=sp,method=m,reference=h,seed='mean',comparison=r['Comparison_Status'],scope='check continuous_gaps.csv'))
   continue
  both=series(k,sp,m,'eval')-series(k,sp,h,'eval')
  grp,panels=layout(ds,sp)
  assert both.shape==(len(SEEDS),len(grp)) and int(r['n'])==len(grp)
  dv=predictions[k,m]-predictions[k,h]
  for j,s in enumerate(seeds):
   if s=='mean':vals=both.mean(0);dev_value=dv.mean()
   else:vals=both[j];dev_value=dv[j]
   point=vals.mean();field='Mean_Delta' if s=='mean' else f'Seed_{s}_Delta'
   assert abs(point-float(r[field]))<1e-13,(k,sp,m,h,point,r[field])
   base=dict(setting=k,dataset=ds,split=sp,method=m,reference=h,seed=s,comparison=r['Comparison_Status'])
   other=lookup.get((k,'test',m,h)) if sp!='test' else None
   earlier=float(other[field]) if other is not None else None
   def status(left,right):
    if r['Comparison_Status']=='IDENTICAL':return 'IDENTICAL'
    return 'tied' if left==0 or right==0 else 'reversed' if left*right<0 else 'aligned'
   directions.append(dict(**base,dev_student_delta=dev_value,assessment_student_delta=point,dev_to_eval=status(dev_value,point),primary_eval_delta=earlier if earlier is not None else N,eval_to_transfer=status(earlier,point) if earlier is not None else N,scope='Dev may select checkpoints, measurements only, no selection of method'))
   if r['Comparison_Status']=='IDENTICAL':
    assert not vals.any() and dev_value==0.
    continue
   for panel,tags in panels.items():
    sub=[]
    for v in sorted(set(tags)):
     idx0=tags==v
     sub.append(dict(**base,panel=panel,stratum=v,n=int(idx0.sum()),n_groups=len(set(grp[idx0])),Brier_delta=vals[idx0].mean(),contribution=vals[idx0].sum()/len(vals),overall_delta=point,total_n=len(vals),scope='partition, no new holdout. vision groups recovered, PB normalized problem match'))
    assert sum(z['n'] for z in sub)==len(grp) and abs(sum(z['contribution'] for z in sub)-point)<1e-14
    parts.extend(sub)
 if not draft:
  assert len({r['setting'] for r in dev_measures})==14
  ref=source('decomposition');d={(v['setting'],v['method'],str(v['seed'])):v for v in dev_measures if v['effect']=='absolute'}
  out_diff=[]
  for r in ref:
   if r['step']!='selected':continue
   u=d[r['setting'],r['method'],r['seed']]
   delta={f:float(u[f])-float(r[f]) for f in TERMS}
   assert abs(delta['Target'])<1e-13
   out_diff.append(dict(setting=r['setting'],method=r['method'],seed=r['seed'],**delta,scope='common re-evaluation minus training Dev logits at same selected checkpoint'))
  assert len(out_diff)==120
  dump('checks/continuous_selected_deviation.csv',out_diff)
  print('Dev risk gap, training vs current',max(abs(q['Student']) for q in out_diff))
 for name,t in [('continuous_all_dev',dev_measures),('continuous_eval_strata',parts),('continuous_directions',directions)]:
  print(name,len(t))
  dump(('checks/preview_' if draft else '')+name+'.csv',t)
if __name__=='__main__':main()

"""Exploratory uncertainty of the three-task macro average for Table 2.
Fixed trained seeds and evaluation strata; no superiority test added to E6.
"""
from significance import *
from datetime import datetime,timezone
def main():
 checkref()
 d=D/'checks/macro_ci_protocol.json'
 info=dict(scope='post hoc complement to the existing Table 2 values. Independent test draws for HM seen, EVADE and PB (seed sequence rooted at 42). Equal weight per task and within task per training seed. Pair all systems within task. No inference about new tasks, no p values.',n=B,registration=digest(D/'registration.sha256'))
 if not d.exists():dumpjson(d,dict(utc=str(datetime.now(timezone.utc)),**info))
 else:
  x=read(d);x.pop('utc');assert x==info
 db=recs();gg=gates_table();vx=views(db);ss=np.random.SeedSequence(42)
 names=['HM_seen','EVADE','PB512_512'];rows=[];point=[];draw=[];validation=[]
 keys=['M0','M1','M2','M6']
 for name,rs in zip(names,ss.spawn(3)):
  v=vx[name];p=policy_map(v,gg[v.k])[1]
  sd=int(rs.generate_state(1)[0]);w=weights(v.ds,v.split,seed=sd)
  ids,y=ids_y_for(v.ds,v.split);values={};wh=vhash(w,'<u2')
  for arm in dict.fromkeys(p[j] for j in keys):
   arms=[];stat=[]
   for seed in SEEDS:
    u=v.uid(arm,seed);r=db[u,v.split];z=zget(u,v.split)
    assert r['id_hash']==ihash(ids) and r['logit_f32_hash']==vhash(z,'<f4')
    arms.append([float(r['Brier']),float(r['AUROC'])]);stat.append(scoredraws(w,y,z))
    validation.append(dict(view=name,uid=u,split=v.split,seed=seed,task_bootstrap_seed=sd,weight_hash=wh,rows=len(ids),units=len(design(v.ds,v.split)[1])))
   values[arm]=(np.stack(arms),np.mean(stat,0))
  point.append(np.stack([values[p[j]][0] for j in keys]));draw.append(np.stack([values[p[j]][1] for j in keys]))
 a=np.mean(point,0);b=np.mean(draw,0)
 ref=next(v for v in table(D/'numerical_recalculation.csv') if v['task']=='macro3' and v['baseline']=='Raw')
 assert abs(a[-1,:,0].mean()-float(ref['SafeProj_Brier']))<1e-14 and abs(a[0,:,1].mean()-float(ref['baseline_AUROC']))<1e-14
 for i,method in enumerate(keys[:-1]):
  for metric,fn in [('Brier',lambda v:v[:,:,0]),('AUROC',lambda v:v[:,:,1])]:
   x=fn(a);z=fn(b)
   for units in ['absolute','relative_pct']:
    if units=='absolute':
     point0=x[-1].mean()-x[i].mean();vals=z[-1]-z[i]
    else:
     point0=100*(x[-1].mean()/x[i].mean()-1);vals=100*(z[-1]/z[i]-1)
    l,h=ci(vals)
    rows.append(dict(method='M6',reference=method,metric=metric,units=units,difference='M6 minus reference',point=point0,CI_lower=l,CI_upper=h,draws=B,**{f'absolute_seed_{s}':d for s,d in zip(SEEDS,x[-1]-x[i])},interpretation='post hoc fixed-student uncertainty of the three-task historical macro, PB question exposure'))
    if i==0:print(metric,units,point0,l,h)
 dump('macro_paired_intervals.csv',rows);dump('checks/macro_draws.csv',validation)
if __name__=='__main__':main()


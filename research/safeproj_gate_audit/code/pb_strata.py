"""Descriptive attribution for historical PB population. Never delete any row.
Every panel reconstructs the original all-row delta exactly. No subset used as
a new holdout, no comparison selected on an outcome, no new statistical test.
"""
from cp_reselect import preset,spec_views,cachefile
from policies import *
from bootstrap import FRACTIONS
def contrasts(db):
 gg=gates_table()
 for v in spec_views('PB',db):
  key=v.k
  if not complete(db,v):continue
  pol=policy_map(v,gg[key])[1]
  for tag in ['M6-M0','M6-M1','M6-M2','M1-M0','M2-M0','M4-M3']:
   a,b=tag.split('-')
   if pol[a]==pol[b] or not pol[a] or not pol[b]:continue
   yield key,'E2',tag,N,[pol[a],pol[b]],np.array([1,-1],float)
  for f in FRACTIONS:
   with np.load(D/cachefile(key,f)) as x:
    x1,x2=[np.bincount((x[k]*2).astype(int),minlength=3)/len(x[k]) for k in ['Q_direct','Q_prox']]
   yield key,'E3','replay_prox-direct',f,list(v.arms),x2-x1
 for k,s in [('512_512','LS11'),('128_512','LS01')]:
  yield 'R6_Llama_'+k,'E4','Prox-Direct',N,['AuditPB__'+s+'Half','AuditPB__'+s],np.array([1,-1],float)
def main():
 preset();db=recs();w=idx('PB','test');y=yget('PB','test')
 prob={r['problem_id'] for r in idx('PB','train')}
 flag=np.array([r['problem_id'] in prob for r in w]);domains=np.array([r['source_split'] for r in w]);g=np.array([r['problem_id'] for r in w])
 flagged={v['sample_id'] for v in table(D/'checks/math_overlap_ids.csv') if v['left']=='train' and v['right']=='test' and v['side']=='test'}
 assert flagged=={r['sample_id'] for r,t in zip(w,flag) if t}
 cache={}
 def loss(base):
  if base not in cache:
   mus=[]
   for s in SEEDS:
    uid=base+'_'+str(s);p=expit(zget(uid,'test'))
    assert abs(meanrisk(p,y)-float(db[uid,'test']['Brier']))<1e-14
    mus.append((p-y)**2)
   cache[base]=np.stack(mus)
  return cache[base]
 ref={(r['view'],float(r['fraction']),r['seed']):r for r in table(D/'bootstrap_policy_replay.csv') if r['design']=='group' and r['status']=='VERIFIED' and r['subset']=='all'}
 sets=[('Exact normalized overlap',np.where(flag,'matched','no exact match')),('domain',domains),('domain x overlap',np.array([a+' | '+('matched' if b else 'no exact match') for a,b in zip(domains,flag)])),('gold label',y.astype(str))]
 result=[]
 for k,ex,tag,f,methods,coef in contrasts(db):
  vals=np.einsum('t,tsn->sn',coef,np.stack([loss(m) for m in methods]))
  for seed,z in [('mean',vals.mean(0)),*zip(SEEDS,vals)]:
   if ex=='E3':assert abs(float(ref[k,f,str(seed)]['delta_brier_mean'])-z.mean())<1e-13
   for panel,groups_ in sets:
    entries=[]
    for item in sorted(set(groups_)):
     sub=groups_==item
     entries.append(dict(experiment=ex,setting=k,contrast=tag,fraction=f,seed=seed,panel=panel,level=item,n=int(sum(sub)),unique_questions=len(set(g[sub])),label_mean=y[sub].mean(),stratum_delta=z[sub].mean(),contribution=z[sub].sum()/len(y),overall_delta=z.mean(),population_n=len(y),students='|'.join(methods),coefficients='|'.join(map(str,coef)),scope='descriptive partition only, retain entire historical PB, no holdout claim'))
    assert sum(z0['n'] for z0 in entries)==len(y) and abs(sum(z0['contribution'] for z0 in entries)-z.mean())<1e-13
    result+=entries
    if seed=='mean' and panel==sets[0][0] and ((ex=='E3' and f==1) or ex=='E4' or (ex=='E2' and k=='PB512_512' and tag in ['M6-M0','M4-M3'])):
     print(k,tag,*[(e['level'],e['n'],round(e['stratum_delta'],7),round(e['contribution'],7)) for e in entries])
 dump('checks/pb_population_attribution.csv',result)
if __name__=='__main__':main()


import json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'artifacts/acl_final_v9'; V82=ROOT/'artifacts/codex_goal_v8_2'; P=OUT/'preds/opcd_ablation'
SEEDS=(41,42,43); ARMS=['OPCD-Baseline','Static-SAIP-Full','Safe-RC-OPD','Static-Half-OPCD','OPCD-DynamicGate-Only','OPCD-KLTrust-Only']
def load(path):
 d=np.load(path); return {k:d[k] for k in d.files}
def metric(arm,seed):
 base=V82/'preds/opcd' if arm in ('OPCD-Baseline','Static-SAIP-Full','Safe-RC-OPD') else P
 de=base/f'{arm}_seed{seed}_dev_seen.npz'; te=base/f'{arm}_seed{seed}_test_seen.npz'
 if not de.exists() or not te.exists(): return None
 d,t=load(de),load(te); y=t['y_true'].astype(int); p=t['prob']; lr=LogisticRegression(C=1e6,max_iter=1000).fit(d['logit'].reshape(-1,1),d['y_true'].astype(int)); pp=lr.predict_proba(t['logit'].reshape(-1,1))[:,1]
 bins=np.linspace(0,1,11); e=0
 for i in range(10):
  m=(p>=bins[i])&((p<bins[i+1]) if i<9 else (p<=bins[i+1]));
  if m.any(): e+=m.mean()*abs(y[m].mean()-p[m].mean())
 return {'uncal_brier':float(np.mean((p-y)**2)),'platt_brier':float(np.mean((pp-y)**2)),'auroc':float(roc_auc_score(y,p)),'ece':float(e)}
def boot(a,b,reps=10000):
 d=np.asarray(a)-np.asarray(b); rng=np.random.default_rng(42); vals=[]
 for st in range(0,reps,250):
  idx=rng.integers(0,len(d),(min(250,reps-st),len(d))); vals.extend(d[idx].mean(1))
 vals=np.asarray(vals); return {'delta':float(d.mean()),'ci95':[float(np.quantile(vals,.025)),float(np.quantile(vals,.975))],'p_raw':float(min(1,2*min(np.mean(vals>=0),np.mean(vals<=0))))}
rows=[]
for arm in ARMS:
 for seed in SEEDS:
  m=metric(arm,seed)
  if m: rows.append({'arm':arm,'seed':seed,'metrics':m})
paired=[]
for base in [a for a in ARMS if a!='Safe-RC-OPD']:
 for metric_name in ('uncal_brier','platt_brier','auroc'):
  ps=[]
  for seed in SEEDS:
   a=next((x for x in rows if x['arm']=='Safe-RC-OPD' and x['seed']==seed),None); b=next((x for x in rows if x['arm']==base and x['seed']==seed),None)
   if a and b: ps.append({'seed':seed,'delta':a['metrics'][metric_name]-b['metrics'][metric_name]})
  if ps:
   # bootstrap over the 3 seed deltas for a transparent seed-level summary
   v=np.array([x['delta'] for x in ps]); rng=np.random.default_rng(42); s=v[rng.integers(0,len(v),(10000,len(v)))].mean(1); paired.append({'compare':f'Safe-RC-OPD-{base}','metric':metric_name,'delta_mean':float(v.mean()),'ci95':[float(np.quantile(s,.025)),float(np.quantile(s,.975))],'p_raw':float(2*min(np.mean(s>=0),np.mean(s<=0))),'per_seed':ps})
# Holm across all comparisons
order=sorted(range(len(paired)),key=lambda i:paired[i]['p_raw']); prev=0
for rank,i in enumerate(order): paired[i]['p_holm']=max(prev,min(1,(len(paired)-rank)*paired[i]['p_raw'])); prev=paired[i]['p_holm']
json.dump({'runs':rows,'paired':paired,'bootstrap_reps':10000,'seed':42},open(OUT/'step2_opcd_full_ablation.json','w'),indent=2)
print('runs',len(rows),'paired',len(paired))

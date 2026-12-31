from pathlib import Path
import json, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
ROOT=Path('artifacts/codex_goal_v8_2'); seeds=[41,42,43]; arms=['OPCD-Baseline','Static-SAIP-Full','Safe-RC-OPD']
def load(a,s,sp):
 d=np.load(ROOT/'preds/opcd'/f'{a}_seed{s}_{sp}.npz'); return d
def ece(y,p,bins=15):
 out=0; edges=np.linspace(0,1,bins+1)
 for lo,hi in zip(edges[:-1],edges[1:]):
  m=(p>=lo)&((p<=hi) if hi==1 else (p<hi))
  if m.any(): out += m.mean()*abs(p[m].mean()-y[m].mean())
 return float(out)
def met(s,a):
 d=load(a,s,'dev_seen');t=load(a,s,'test_seen'); yd=d['y_true'].astype(int); yt=t['y_true'].astype(int);pd=d['prob'].reshape(-1,1);pt=t['prob']; lr=LogisticRegression(C=1e6).fit(pd,yd); pp=lr.predict_proba(t['prob'].reshape(-1,1))[:,1]
 return {'uncal_brier':float(np.mean((pt-yt)**2)),'platt_brier':float(np.mean((pp-yt)**2)),'auroc':float(roc_auc_score(yt,pt)),'ece':ece(yt,pt)}
def boot(a,b,metric,seed=42,B=10000):
 y=a['y_true'].astype(int); pa=a['prob'];pb=b['prob'];r=np.random.default_rng(seed);n=len(y);v=np.empty(B)
 for k in range(B):
  ix=r.integers(0,n,n)
  if metric=='auroc':v[k]=roc_auc_score(y[ix],pa[ix])-roc_auc_score(y[ix],pb[ix])
  else:v[k]=np.mean((pa[ix]-y[ix])**2)-np.mean((pb[ix]-y[ix])**2)
 return {'delta':float(v.mean()),'ci95':[float(np.quantile(v,.025)),float(np.quantile(v,.975))],'p_raw':float(2*min(np.mean(v<=0),np.mean(v>=0)))}
out={'runs':[],'paired_bootstrap':[],'bootstrap_reps':10000,'seed':42}
for a in arms:
 for s in seeds:out['runs'].append({'arm':a,'seed':s,'metrics':met(s,a)})
for base in ['OPCD-Baseline','Static-SAIP-Full']:
 for metric in ['auroc','brier']:
  x=[]
  for s in seeds:x.append(boot(load('Safe-RC-OPD',s,'test_seen'),load(base,s,'test_seen'),'auroc' if metric=='auroc' else 'brier'))
  out['paired_bootstrap'].append({'compare':'Safe-RC-OPD-'+base,'metric':metric,'seed_results':x,'p_raw':float(np.mean([z['p_raw'] for z in x]))})
order=sorted(range(len(out['paired_bootstrap'])),key=lambda i:out['paired_bootstrap'][i]['p_raw']); prev=0
for rank,i in enumerate(order):out['paired_bootstrap'][i]['p_holm']=max(prev,min(1,(len(order)-rank)*out['paired_bootstrap'][i]['p_raw']));prev=out['paired_bootstrap'][i]['p_holm']
(ROOT/'step3_evade_opcd_3seed.json').write_text(json.dumps(out,indent=2))
# trajectory
rows=[]
for a in ['Safe-RC-OPD']:
 for s in seeds:
  p=ROOT/'logs'/f'opcd_{a}_{s}.json';
  if p.exists(): rows += json.loads(p.read_text())
cols=['seed','step','dev_brier','dev_auroc','gamma_s_raw','gamma_s_deb','rho_t','rho_t_prox','mean_w_trust_all','mean_w_trust_conflict']
with (ROOT/'figures_data/opcd_rho_trajectory.csv').open('w') as f:
 f.write(','.join(cols)+'\n')
 for r in rows:f.write(','.join(str(r.get(c,'')) for c in cols)+'\n')
print('runs',len(out['runs']),'trajectory',len(rows))

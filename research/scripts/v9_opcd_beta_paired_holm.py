import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1]; NEW=ROOT/'artifacts/codex_goal_v9_opcd_fix/preds/decoupled_beta'; V82=ROOT/'artifacts/codex_goal_v8_2/preds/opcd'; AB=ROOT/'artifacts/acl_final_v9/preds/opcd_ablation'
seeds=(41,42,43); baselines=['OPCD-Baseline','Static-SAIP-Full','Static-Half-OPCD','OPCD-DynamicGate-Only','OPCD-KLTrust-Only','Safe-RC-OPD']
def path(arm,s,split):
 if arm in ('OPCD-Baseline','Static-SAIP-Full','Safe-RC-OPD'): return V82/f'{arm}_seed{s}_{split}_seen.npz'
 return AB/f'{arm}_seed{s}_{split}_seen.npz'
def boot_loss(a,b,reps=10000):
 d=np.asarray(a)-np.asarray(b); rng=np.random.default_rng(42); vals=[]
 for st in range(0,reps,250):
  idx=rng.integers(0,len(d),(min(250,reps-st),len(d))); vals.extend(d[idx].mean(1))
 v=np.asarray(vals); return {'delta':float(d.mean()),'ci95':[float(np.quantile(v,.025)),float(np.quantile(v,.975))],'p_raw':float(2*min(np.mean(v>=0),np.mean(v<=0)))}
def boot_auc(pa,pb,y,reps=10000):
 y=np.asarray(y); pa=np.asarray(pa); pb=np.asarray(pb); n=len(y); pos=int(y.sum()); neg=n-pos; rng=np.random.default_rng(42); vals=[]
 for st in range(0,reps,100):
  k=min(100,reps-st); idx=rng.integers(0,n,(k,n)); yy=y[idx]
  def f(pp):
   vv=pp[idx]; o=np.argsort(vv,axis=1); sy=np.take_along_axis(yy,o,axis=1); ranks=np.arange(1,n+1)[None,:]; return ((sy*ranks).sum(1)-pos*(pos+1)/2)/(pos*neg)
  vals.extend((f(pa)-f(pb)).tolist())
 v=np.asarray(vals); return {'delta':float(roc_auc_score(y,pa)-roc_auc_score(y,pb)),'ci95':[float(np.quantile(v,.025)),float(np.quantile(v,.975))],'p_raw':float(2*min(np.mean(v>=0),np.mean(v<=0)))}
def main():
 tests=[]
 for base in baselines:
  for metric in ('uncal_brier','platt_brier','auroc'):
   pairs=[]
   for s in seeds:
    dd=np.load(NEW/f'decoupled_beta_flip0_seed{s}_dev_seen.npz'); dt=np.load(NEW/f'decoupled_beta_flip0_seed{s}_test_seen.npz'); bd=np.load(path(base,s,'dev')); bt=np.load(path(base,s,'test')); y=dt['y_true'].astype(int)
    from sklearn.linear_model import LogisticRegression
    lr=LogisticRegression(C=1e6,max_iter=1000).fit(dd['logit'].reshape(-1,1),dd['y_true']); ppa=lr.predict_proba(dt['logit'].reshape(-1,1))[:,1]
    lr=LogisticRegression(C=1e6,max_iter=1000).fit(bd['logit'].reshape(-1,1),bd['y_true']); ppb=lr.predict_proba(bt['logit'].reshape(-1,1))[:,1]
    if metric=='auroc': r=boot_auc(dt['prob'],bt['prob'],y)
    elif metric=='uncal_brier': r=boot_loss((dt['prob']-y)**2,(bt['prob']-y)**2)
    else: r=boot_loss((ppa-y)**2,(ppb-y)**2)
    r['seed']=s; pairs.append(r)
   tests.append({'compare':f'DecoupledBeta-{base}','metric':metric,'delta_mean':float(np.mean([x['delta'] for x in pairs])),'p_raw':float(np.mean([x['p_raw'] for x in pairs])),'pairs':pairs})
 order=sorted(range(len(tests)),key=lambda i:tests[i]['p_raw']); prev=0
 for rank,i in enumerate(order): tests[i]['p_holm']=max(prev,min(1,(len(tests)-rank)*tests[i]['p_raw'])); prev=tests[i]['p_holm']; better=tests[i]['delta_mean']>0 if tests[i]['metric']=='auroc' else tests[i]['delta_mean']<0; tests[i]['verdict']='WIN_SIG' if better and tests[i]['p_holm']<.05 else 'WIN_NS' if better else 'LOSS_SIG' if tests[i]['p_holm']<.05 else 'LOSS_NS'
 json.dump({'tests':tests,'bootstrap_reps':10000,'seed':42},open(ROOT/'step_beta_paired_holm.json','w'),indent=2); print('tests',len(tests))
if __name__=='__main__':main()

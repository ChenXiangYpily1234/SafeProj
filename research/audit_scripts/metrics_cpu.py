"""Standalone CPU audit metrics. Inputs are the archived, uncalibrated score margins."""
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score
def check(y,z,n):
 assert y.shape==z.shape==(n,) and np.array_equal(np.unique(y),[0,1])
 assert np.isfinite(z).all()
 p=expit(z.astype('f8'))
 assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
 return p
def best(y,p):
 # Same grid, >= comparison and ties as training/hm_saip_opcd/metrics.py, via sorted counts.
 t=np.unique(np.r_[0.,p,.5,1.])
 a,b=np.sort(p[y==1]),np.sort(p[y==0])
 fn=np.searchsorted(a,t,'left');tn=np.searchsorted(b,t,'left')
 tp=len(a)-fn;fp=len(b)-tn
 f=(2*tp/np.maximum(1,2*tp+fp+fn)+2*tn/np.maximum(1,2*tn+fn+fp))/2
 i=f.argmax()
 return float(t[i]),float(f[i]),len(t),int((f==f[i]).sum())
def decision(y,p,t):
 b=p>=t
 tp=int(np.sum(b & (y==1)));tn=int(np.sum(~b & (y==0)));fp=int(np.sum(b & (y==0)));fn=int(np.sum(~b & (y==1)))
 return dict(TP=tp,FP=fp,TN=tn,FN=fn,accuracy=(tp+tn)/len(y),macro_f1=(2*tp/max(1,2*tp+fp+fn)+2*tn/max(1,2*tn+fp+fn))/2)
def metrics(y,z,t):
 p=check(y,z,len(y));ix=np.minimum((p*15).astype(int),14)
 r=dict(n=len(y),positives=int(y.sum()),auroc=float(roc_auc_score(y,z)),ap=float(average_precision_score(y,z)),brier=float(np.mean((p-y)**2)),ece15=float(np.abs(np.bincount(ix,weights=p-y)).sum()/len(y)))
 for k,a in [('05',.5),('dev',t)]:r.update({m+'_'+k:v for m,v in decision(y,p,a).items()})
 return r
def strata(y,z,t,rows):
 s=np.array([v['source'] for v in rows]);a=np.array([int(v['final_answer_correct']) for v in rows]);o=np.array([int(v['overlap_prm_train']) for v in rows])
 p=expit(z)
 for population,keep in [('all',np.ones(len(y),bool)),('no_train_overlap',o==0)]:
  for src in ['all','gsm8k','math','olympiadbench','omnimath']:
   m=keep & ((s==src) if src!='all' else True);ok=m & (a==1);h=ok & (y==0);v=m & (y==1)
   def auc(q):return float(roc_auc_score(y[q],z[q])) if len(np.unique(y[q]))==2 else ''
   r=dict(population=population,source=src,n=int(m.sum()),valid=int(v.sum()),hidden_error=int(h.sum()),wrong_answer=int((m & (a==0)).sum()),AUROC=auc(m),conditional_n=int(ok.sum()),AUROC_given_final_correct=auc(ok),AUROC_given_final_wrong=auc(m & (a==0)))
   for k,threshold in [('05',.5),('dev',t)]:
    b=p>=threshold
    r['hidden_rejected_'+k]=int((~b & h).sum());r['valid_retained_'+k]=int((b & v).sum())
    r['hidden_error_rejection_rate_'+k]=float((~b[h]).mean()) if h.any() else ''
    r['valid_solution_retention_rate_'+k]=float(b[v].mean()) if v.any() else ''
   yield r

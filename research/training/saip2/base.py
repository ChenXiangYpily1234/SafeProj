from pathlib import Path
import sys,csv,json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import saip_risk as core

O=Path('results/saip_round2')
TASKS=('HM','EVADE','PRM')
KEYS=['AUROC','AP','Brier','NLL','ECE','R5','R10']
SIGN=np.array([1,1,-1,-1,-1,1,1])
def save(file,rows):
    with (O/(file+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def data(task):
    ids,y,g,x=core.load(task,'Qwen3')
    p,X,k,d=core.features(task,x)
    T=3 if task=='PRM' else 4
    b=[u[1:]/T for u in x]
    z=X[:,0]/T
    rule=X[:,2]/T
    if task=='HM':
        old={r['image_id']:r for r in core.rows(Path('results/hm_8row_seed42/teacher_cache/dev_seen/scores.jsonl'))}
        assert np.allclose([old[i]['z_Y'] for i in ids],X[:,0])
        b=[np.r_[old[i]['z_A']/4,u] for i,u in zip(ids,b)]
    if task=='EVADE':
        agg=logit(p['NoisyOR'])
        guard=z+np.sum(np.logaddexp(0,b)-np.logaddexp(0,np.array(b)-np.log(2)),1)
    else:
        logprod=np.array([-np.logaddexp(0,-u).sum() for u in b])
        agg=logprod-np.log(-np.expm1(logprod))
        guard=z+np.array([np.log((1+expit(u))/2).sum() for u in b])
    scores=dict(Raw=z,Rule=rule,Hard=logit(p['Hard']),Aggregate=agg,R2=guard,Mix=logit(p['Interp']),SAIP=logit(p['SAIP']))
    assert np.isfinite(list(scores.values())).all()
    return ids,y,g,x,X,k,d,scores

def splits(y,g,seed=42):
    for tr,va in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(y,y,g):
        assert not set(g[tr])&set(g[va])
        yield tr,va

def metric(y,p):
    order=np.argsort(-p)
    cut=np.r_[p[order][1:]!=p[order][:-1],True]
    tp=np.cumsum(y[order])[cut]
    count=(np.flatnonzero(cut)+1)
    fp=count-tp
    if tp[-1] and fp[-1]:
        t=np.r_[0,tp/tp[-1]]
        f=np.r_[0,fp/fp[-1]]
        auc=np.sum(np.diff(f)*(t[1:]+t[:-1])/2)
        ap=np.diff(t)@(tp/count)
        r5,r10=np.interp([.05,.1],f,t)
    else: auc=ap=r5=r10=np.nan
    idx=np.minimum((p*15).astype(int),14)
    nll=-np.log(np.clip(np.where(y,p,1-p),1e-12,1)).mean()
    return dict(zip(KEYS,[auc,ap,np.mean((y-p)**2),nll,np.abs(np.bincount(idx,weights=y-p)).sum()/len(y),r5,r10]))

def model(A,y,tr,va,mode):
    # fixed hyperparameters. Positive slope on the original input logit.
    t=y[tr]
    if t.min()==t.max():return np.full(len(va),(sum(t)+.5)/(len(t)+1))
    scalar=mode in ('TS','Platt')
    if scalar:
        F=A[:,None]
    else:
        F=(A-A[tr].mean(0))/np.maximum(A[tr].std(0),1e-8)
    if mode!='TS': F=np.c_[F,np.ones(len(y))]
    penalty=np.zeros(F.shape[1])
    if mode=='L2':penalty[:-1]=10.
    a=F[tr]
    def obj(w):
        z=a@w
        return np.sum(np.logaddexp(0,z)-t*z)+.5*w@(penalty*w),a.T@(expit(z)-t)+penalty*w
    bounds=[(1e-6,100)]+[(None,None)]*(F.shape[1]-1) if scalar else None
    res=minimize(obj,np.zeros(F.shape[1]),jac=True,bounds=bounds,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-12})
    if not res.success:
        res=minimize(obj,res.x,jac=True,bounds=bounds,method='L-BFGS-B',options={'maxiter':2000,'maxls':100})
    assert res.success,res.message
    return expit(F[va]@res.x)

def adapt(scores,X,y,tr,va):
    if np.ptp(y[tr])==0:return np.full(len(va),(y[tr].sum()+.5)/(len(tr)+1))
    q=expit(scores['Raw'])
    d=expit(scores['Hard'])-q
    F=(X-X[tr].mean(0))/np.maximum(X[tr].std(0),1e-8)
    w=np.clip(d[tr]@(y[tr]-q[tr])/max(1e-12,d[tr]@d[tr]),0,1)
    A=F[tr]*d[tr,None]
    beta=np.linalg.solve(A.T@A+np.eye(A.shape[1]),A.T@(y[tr]-q[tr]-w*d[tr]))
    return q[va]+d[va]*np.clip(w+F[va]@beta,0,1)

def guard_fit(x,tr,y):
    z=np.array(x)/4
    b=z[:,1:]
    def score(w):
        return z[:,0]+(np.logaddexp(0,b)-np.logaddexp(0,b-w)).sum(1)
    def obj(w):
        v=score(w)[tr]
        err=expit(v)-y[tr]
        return np.mean(np.logaddexp(0,v)-y[tr]*v)+.01*np.mean((w-np.log(2))**2),err@expit(b[tr]-w)/len(tr)+.02*(w-np.log(2))/len(w)
    fit=minimize(obj,np.full(24,np.log(2)),jac=True,bounds=[(0,4)]*24)
    assert fit.success
    return score(fit.x)

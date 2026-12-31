from base import *

def draws(groups,n=2000):
    u,idx=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(42)
    weights=rng.multinomial(len(u),np.ones(len(u))/len(u),n)[:,idx]
    return np.vstack([np.ones(len(groups)),weights])

def boot(y,p,w):
    order=np.argsort(-p)
    cuts=np.flatnonzero(np.r_[p[order][1:]!=p[order][:-1],True])
    a=w[:,order]
    tp=np.cumsum(a*y[order],axis=1)[:,cuts]
    total=np.cumsum(a,axis=1)[:,cuts]
    fp=total-tp
    with np.errstate(invalid='ignore',divide='ignore'):
        t=tp/tp[:,[-1]]
        f=fp/fp[:,[-1]]
        dt=np.diff(t,axis=1,prepend=0.)
        auc=1-((f-np.diff(f,axis=1,prepend=0.)/2)*dt).sum(1)
        ap=(dt*tp/np.maximum(1,total)).sum(1)
    rec=np.array([np.interp([.05,.1],np.r_[0,i],np.r_[0,j]) for i,j in zip(f,t)])
    rec[(tp[:,-1]==0)|(fp[:,-1]==0)]=np.nan
    n=w.sum(1)
    ece=np.abs(w@((y-p)[:,None]*np.eye(15)[np.minimum((p*15).astype(int),14)])).sum(1)/n
    result=np.c_[auc,ap,w@((p-y)**2)/n,-w@np.log(np.clip(np.where(y,p,1-p),1e-12,1))/n,ece,rec]
    np.testing.assert_allclose(result[0],list(metric(y,p).values()),atol=1e-10)
    return result

def contrast(rows,tag,a,b,delta):
    for m,v in zip(KEYS,(SIGN*delta).T):
        x=v[0]
        valid=v[1:][np.isfinite(v[1:])]
        if len(valid) and np.isfinite(x):
            lo,hi=np.quantile(valid,[.025,.975])
            prob=(1+sum(abs(valid-x)>=abs(x)-1e-12))/(1+len(valid))
        else:lo=hi=prob=np.nan
        rows.append(dict(group=tag,method=a,reference=b,metric=m,gain=x,lo=lo,hi=hi,p=prob,n_boot=len(valid)))

def holm(rows):
    for m in KEYS:
        family=sorted([r for r in rows if r['metric']==m and np.isfinite(r['p'])],key=lambda r:r['p'])
        p=0
        for j,r in enumerate(family):
            p=max(p,min(1,(len(family)-j)*r['p']))
            r['holm']=p
    for r in rows:r.setdefault('holm',np.nan)

def run(task):
    _,y,g,x,X,k,d,S=data(task)
    P={key[5:]:v.mean(0) for key,v in np.load(O/f'E1_{task}.npz').items()}
    w=draws(g)
    scores={name:boot(y,p,w) for name,p in P.items()}
    comps,intervals,parts,bins=[],[],[],[]
    for name,v in scores.items():
        for m,col in zip(KEYS,v.T):
            l,h=np.quantile(col[1:],[.025,.975])
            intervals.append(dict(method=name,metric=m,value=col[0],lo=l,hi=h))
        p=P[name]
        ix=np.minimum((p*15).astype(int),14)
        rel=res=0.
        for j in range(15):
            mask=ix==j
            if not any(mask):continue
            a,b=p[mask].mean(),y[mask].mean()
            rel+=mask.mean()*(a-b)**2
            res+=mask.mean()*(b-y.mean())**2
            bins.append(dict(method=name,bin=j,n=sum(mask),forecast=a,observed=b))
        parts.append(dict(method=name,brier=v[0,2],reliability=rel,resolution=res,uncertainty=y.var(),
                          residual=v[0,2]-rel+res-y.var()))
    for prefix in ['','TS_','Platt_']:
        a=prefix+'SAIP'
        for b in scores:
            if b==a or b in ('Fusion','L2') and prefix!='Platt_':continue
            if b in ('Fusion','L2') or (b.startswith(prefix) and b.count('_')==prefix.count('_')):
                contrast(comps,'all',a,b,scores[a]-scores[b])
    holm(comps)
    for key,rs in [('E1_paired',comps),('E1_intervals',intervals),('E3_bins',bins),('E3_parts',parts)]:
        save(key+'_'+task,rs)
    if task!='EVADE':return
    comps,metrics,changes=[],[],[]
    for tag,mask in [('k1',k==1),('k2',k==2),('k3plus',k>=3),('k2plus',k>=2),('all',k>0)]:
        w=draws(g[mask])
        for prefix in ['','Platt_']:
            a=prefix+'SAIP'
            subset={}
            for method in ['SAIP','Mix','Hard','Aggregate','Raw']:
                b=prefix+method
                subset[b]=boot(y[mask],P[b][mask],w)
                metrics.append(dict(group=tag,n=sum(mask),positive=sum(y[mask]),method=b,**metric(y[mask],P[b][mask])))
                if a==b:continue
                contrast(comps,tag,a,b,subset[a]-subset[b])
                gain=(y-P[b])**2-(y-P[a])**2
                for label,filt in [('all',mask),('positive',y==1),('negative',y==0),('up',d>0),('down',d<0)]:
                    j=mask&filt
                    if not j.any():continue
                    v=gain[j]
                    l,h=np.quantile(draws(g[j])[1:]@v/len(v),[.025,.975])
                    changes.append(dict(group=tag,subset=label,n=len(v),method=a,reference=b,
                                        improved=np.mean(v>1e-12),hurt=np.mean(v< -1e-12),gain=v.mean(),lo=l,hi=h))
    holm(comps)
    save('E2_paired',comps)
    save('E2_metrics',metrics)
    save('E2_changes',changes)

if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(3) as pool:pool.map(run,TASKS)

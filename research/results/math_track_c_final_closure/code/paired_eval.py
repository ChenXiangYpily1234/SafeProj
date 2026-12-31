"""PRM800K Dev only. Paired whole-problem bootstrap with candidate-count strata."""
from dev_metrics import *
import csv,io
assert os.environ['CUDA_VISIBLE_DEVICES']==''
keys=('auroc','ap','macro_f1_at_0_5','macro_f1_at_tstar','recall_at_5pct_fpr','recall_at_10pct_fpr',
      'brier','ece_15_equal_width','bon','auc_1_5','auc_6_10','auc_11plus','auc_centered')
cal=('brier','ece_15_equal_width')
indices=list(group.values())
mapping=np.empty(len(Y),int)
for i,g in enumerate(indices):mapping[g]=i
b=np.digitize(counts,[6,11])
C=np.eye(3)[b]
assert list(np.bincount(b))==[33,180,287]

def write_csv(name,values):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=values[0].keys())
    w.writeheader();w.writerows(values)
    unique(OUT/name,chr(65279)+s.getvalue())

def weights():
    rng=np.random.default_rng(42)
    W=np.zeros((2000,len(indices)),dtype=np.int64)
    for n in sorted(set(map(len,indices))):
        ix=[i for i,x in enumerate(indices) if len(x)==n]
        W[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=2000)
    assert np.all(W.sum(1)==197) and np.all(W[:,mapping].sum(1)==500)
    return np.vstack([np.ones((1,len(indices)),dtype=np.int64),W])

def fixed_rank(p,V,y=Y):
    order=np.argsort(-p,kind='stable')
    end=np.r_[p[order][1:]!=p[order][:-1],True]
    tp=np.cumsum(V[:,order]*y[order],axis=1)[:,end]
    fp=np.cumsum(V[:,order]*(1-y[order]),axis=1)[:,end]
    pos=tp[:,-1];neg=fp[:,-1]
    dp=np.diff(tp,axis=1,prepend=0);dn=np.diff(fp,axis=1,prepend=0)
    den=pos*neg
    auc=np.divide(((tp-.5*dp)*dn).sum(1),den,out=np.full(len(V),np.nan),where=den>0)
    ap=(dp*tp/np.maximum(tp+fp,1)).sum(1)/np.maximum(1,pos)
    def recall(k):return np.where(fp<=neg[:,None]*k,tp,0).max(1)/np.maximum(1,pos)
    return auc,ap,recall(.05),recall(.10)

def debias(z,V):
    # This function deliberately has no access to Y.
    mu=(V*z)@C/(V@C)
    return z[None,:]-mu[:,b]+((V@z)/V.sum(1))[:,None]

def varying_auc(z,V):
    order=np.argsort(z,axis=1,kind='stable')
    weight=np.take_along_axis(V,order,axis=1)
    score=np.take_along_axis(z,order,axis=1)
    po=Y[order]*weight;ne=(1-Y[order])*weight
    out=(po*np.cumsum(ne,axis=1)).sum(1)/(po.sum(1)*ne.sum(1))
    # Use exact midranks if any sorted values coincide.
    for j in np.flatnonzero((score[:,1:]==score[:,:-1]).any(1)):
        out[j]=fixed_rank(z[j],V[j:j+1])[0][0]
    return out

def evaluate(z,p,t,W):
    V=W[:,mapping];n=V.sum(1)
    auc,ap,r5,r10=fixed_rank(p,V)
    def f1(th):
        tp=V@((p>=th)*Y);tn=V@((p<th)*(1-Y));err=n-tp-tn
        return tp/np.maximum(2*tp+err,1)+tn/np.maximum(2*tn+err,1)
    br=V@((p-Y)**2)/n
    bins=np.minimum((15*p).astype(int),14)
    ece=np.abs(V@((p-Y)[:,None]*np.eye(15)[bins])).sum(1)/n
    credit=np.array([Y[gr][p[gr]==p[gr].max()].mean() for gr in indices])
    bon=W@credit/W.sum(1)
    buckets=[fixed_rank(p[b==j],V[:,b==j],Y[b==j])[0] for j in range(3)]
    adj=debias(z,V)
    ca=varying_auc(adj,V)
    out=np.column_stack([auc,ap,f1(.5),f1(t),r5,r10,br,ece,bon,*buckets,ca])
    assert out.shape==(len(W),len(keys))
    for j in (0,1,len(W)//2,len(W)-1):
        ix=np.repeat(np.arange(len(Y)),V[j]);y=Y[ix]
        orig=rp.binary_metrics(y,p[ix])
        orig['macro_f1_at_tstar']=macro_f1_at_threshold(y,p[ix],t)
        orig['bon']=float(credit[np.repeat(np.arange(197),W[j])].mean())
        for k,h in enumerate(keys[9:12]):
            mask=b[ix]==k
            orig[h]=roc_auc_score(y[mask],p[ix][mask]) if len(np.unique(y[mask]))==2 else np.nan
        centered=np.array([z[i]-z[ix][b[ix]==b[i]].mean()+z[ix].mean() for i in ix])
        orig['auc_centered']=roc_auc_score(y,centered)
        np.testing.assert_allclose(out[j],[orig[h] for h in keys],atol=2.e-14,rtol=0,equal_nan=True)
    return out

def holm(data,key):
    prev=0.
    for j,item in enumerate(sorted(data,key=lambda x:x['p'])):
        prev=max(prev,min(1.,item['p']*(len(data)-j)))
        item[key]=float(prev)

def contrast(tables,left,right,scope,epochs):
    d=tables[left]-tables[right]
    out=[]
    for j,k in enumerate(keys):
        center=d[0,j];sample=d[1:,j];sample=sample[np.isfinite(sample)]
        assert np.isfinite(center) and len(sample)>1900
        lo,hi=np.quantile(sample,[.025,.975])
        pv=(1+np.count_nonzero(np.abs(sample-center)>=abs(center)-1.e-15))/(len(sample)+1)
        out.append(dict(scope=scope,candidate=left,baseline=right,epoch_candidate=epochs[left],epoch_baseline=epochs[right],metric=k,
            candidate_value=float(tables[left][0,j]),reference_value=float(tables[right][0,j]),delta=float(center),
            ci_low=float(lo),ci_high=float(hi),p=float(pv),draws=len(sample),holm_calibration4=None,
            better=bool(center<0 if k in cal else center>0),ci_favors=bool(hi<0 if k in cal else lo>0)))
    return out

def gate(paired,chosen):
    assert all(x['scope']=='best' and x['baseline']=='C1' for x in paired)
    result={}
    for m in ('C2','C3'):
        tab={q['metric']:q for q in paired if q['candidate']==m}
        a=tab['auroc']['delta']>=.01
        h=tab['bon']['delta']>=.02
        checks=dict(auroc_or_bon=a or h,brier=tab['brier']['ci_high']<0,ece=tab['ece_15_equal_width']['ci_high']<0,
                    long_auc=tab['auc_11plus']['delta']>0)
        passed=all(checks.values())
        result[m]=dict(status='PASS' if passed else 'NO-GO',passed=passed,checks=checks,auroc_ge_1pp=a,bon_ge_2pp=h,
                       holm4_both_better=all(tab[k]['holm_calibration4']<.05 and tab[k]['delta']<0 for k in cal))
    eligible=[m for m in result if result[m]['passed']]
    winner=max(eligible,key=lambda m:(chosen[m]['auroc'],chosen[m]['bon'],-chosen[m]['brier'],-int(m[1]))) if eligible else None
    return dict(status='PASS' if winner else 'NO-GO',winner=winner,arms=result,autostart=False)

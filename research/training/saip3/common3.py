"""Read only PRM development scores. All indices are original dev row indices."""
import sys,json,csv
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import brentq
sys.path.insert(0,str(Path('training/saip2').resolve()))
import base
from base import core,metric,splits,model
from stats2 import draws
O=Path('results/saip_round3')
base.O=O
save=base.save
metadata=O/'dev_index.csv'
if Path('results/math_prm800k_seed42/data/dev.jsonl').exists():
    ids,y,group,x=core.load('PRM','Qwen3')
    steps=np.array([len(v)-1 for v in x])
    labels={v['id']:v for v in core.rows(Path('results/math_prm800k_seed42/data/annotations.jsonl'))}
    error=np.array([labels[i]['first_error'] for i in ids])
    if not metadata.exists():
        save('dev_index',[dict(i=i,id=key,group=group[i],steps=steps[i],label=y[i],first_error=error[i]) for i,key in enumerate(ids)])
else:
    with metadata.open() as f:
        index=list(csv.DictReader(f))
    assert [int(r['i']) for r in index]==list(range(500))
    ids=[r['id'] for r in index]
    group=np.array([r['group'] for r in index])
    steps,y,error=[np.array([int(r[k]) for r in index]) for k in ['steps','label','first_error']]
assert np.array_equal(error==-1,y==1)
def read(folder):
    path=Path('results/saip_round2')/folder if folder.startswith('gpu') else O/folder
    records=[v for f in sorted(path.glob('*.json')) for v in json.loads(f.read_text())]
    by={(v['i'],v['j'],v['cap'],v.get('rep',0)):v for v in records}
    assert len(records)==len(by)>0
    ix=np.array(sorted({i for i,*_ in by}))
    caps=sorted({k[2] for k in by})
    repeats=sorted({k[3] for k in by})
    assert len(by)==len(caps)*len(repeats)*(len(ix) if folder.startswith('sample') else sum(1+steps[ix]))
    return ix,caps,by

def pull(db,ix,cap,key='z',rep=0,role='both'):
    get=lambda i,j:db[i,j,cap,rep][key]
    if role=='overall':return np.array([get(i,0) for i in ix])
    return [np.array([get(i,j) for j in range(int(role=='steps'),steps[i]+1)]) for i in ix]

def project(z,b):
    result=np.array([core.project(t,u,False,.25,np.full(len(u),.75)) if len(u) else (t,0) for t,u in zip(z,b)])
    v,k=result.T
    hard=np.array([min(t,min(u)) if len(u) else t for t,u in zip(z,b)])
    return expit(z/3),expit(v/3),k,expit(hard/3),expit((.25*z+.75*hard)/3)

def bounds(arr):
    return np.quantile(arr[1:],[.025,.975])
def breakdown(yy,q,p,g):
    d=q-p
    assert d.min()>-1e-12
    w=draws(g)
    w/=w.sum(1,keepdims=True)
    mean=w@d
    bias=w@(q-yy)
    systematic=2*mean*bias
    cov=2*w@(d*(q-yy))-systematic
    cost=w@(d*d)
    gain=w@((q-yy)**2-(p-yy)**2)
    np.testing.assert_allclose(systematic+cov-cost,gain,atol=1e-13)
    out=dict(n=len(q),groups=len(set(g)),positive=yy.mean(),raw_mean=q.mean(),saip_mean=p.mean(),bias=bias[0],delta=mean[0])
    for name,a in [('systematic',systematic),('covariance',cov),('cost',cost),('gain',gain)]:
        l,h=bounds(a)
        out.update({name:a[0],name+'_lo':l,name+'_hi':h})
    return out

def controls(q,p,yy,g):
    z=logit(q)
    out={name:np.zeros(len(q)) for name in ['ProbShift','LogitShift','TS','PlattRaw','PlattSAIP']}
    for tr,va in splits(yy,g):
        out['ProbShift'][va]=np.clip(q[va]+np.mean(yy[tr]-q[tr]),0,1)
        b=brentq(lambda v:expit(z[tr]+v).mean()-yy[tr].mean(),-100,100)
        out['LogitShift'][va]=expit(z[va]+b)
        for name,score in [('TS',z),('PlattRaw',z),('PlattSAIP',logit(p))]:
            out[name][va]=model(score,yy,tr,va,'TS' if name=='TS' else 'Platt')
    b=brentq(lambda v:expit(z+v).mean()-p.mean(),-100,100)
    out['MeanMatched']=expit(z+b)
    return out

def locate(ix,z,b,prompt,cap):
    q,p,k,_,_=project(z,b)
    rows=[]
    for l,i in enumerate(ix):
        e=error[i]
        v=core.project(z[l],b[l],False,.25,np.full(len(b[l]),.75))[0]
        active=np.flatnonzero(b[l]<v)
        assert len(active)==k[l]
        pos=int(b[l].argmin())
        rows.append(dict(prompt=prompt,cap=cap,i=i,id=ids[i],group=group[i],steps=steps[i],label=y[i],first_error=e,
             raw=q[l],saip=p[l],delta=q[l]-p[l],gain=(q[l]-y[i])**2-(p[l]-y[i])**2,
             active=' '.join(map(str,active)),k=len(active),hit=int(e in active),
             eligible_active=np.sum(active<=e) if e>=0 else len(active),
             top=pos,top_hit=int(pos==e),top_unknown=int(e>=0 and pos>e),distance=abs(pos-e) if e>=0 else -1))
    return rows

def local_summary(rows):
    result=[]
    for name,lo,hi in [('all',0,9999),('short',0,8),('mid',9,15),('long',16,9999)]:
        a=[r for r in rows if lo<=r['steps']<=hi]
        if not a:continue
        neg=[r for r in a if not r['label']]
        pos=[r for r in a if r['label']]
        def avg(rs,k):return np.mean([r[k] for r in rs]) if rs else np.nan
        def frac(a,b):return a/b if b else np.nan
        result.append(dict(prompt=a[0]['prompt'],cap=a[0]['cap'],length=name,n=len(a),wrong=len(neg),correct=len(pos),
             recall=avg(neg,'hit'),precision=frac(sum(r['hit'] for r in neg),sum(r['eligible_active'] for r in neg)),
             top_exact=avg(neg,'top_hit'),top_after=avg(neg,'top_unknown'),distance=avg(neg,'distance'),
             false_correction=frac(sum(r['k']>0 for r in pos),len(pos)),correct_delta=avg(pos,'delta'),
             correct_gain=avg(pos,'gain'),wrong_gain=avg(neg,'gain'),
             correct_contribution=sum(r['gain'] for r in pos)/len(a),wrong_contribution=sum(r['gain'] for r in neg)/len(a),
             hit_gain=avg([r for r in neg if r['hit']],'gain'),miss_gain=avg([r for r in neg if not r['hit']],'gain')))
    return result

import os, json, hashlib
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from metrics import binary_metrics
root=Path('results/hm_singlep_opcd')
old=Path('results/hm_8row_seed42')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False))
def stats(x):
    return [float(x.mean()),float(x.std()),*np.percentile(x,[10,50,90]).tolist(),float(x[l==1].mean()-x[l==0].mean())]
def project(y,p,a):return y-a*np.maximum(y-p,0)
audit={}
dist={}
replay={}
for split,n in [('train',8500),('dev_seen',500)]:
    src=old/'teacher_cache'/split
    dst=root/'cache'/split
    manifest=Path('../datasets/hateful_memes')/(split+'.json')
    cfg=read(src/'cache_summary.json')
    assert sha(manifest)==cfg['split_sha256'] and sha(src/'scores.jsonl')==cfg['merged_sha256']
    labels=read(manifest)
    ids=[r['id'] for r in labels]
    l=np.array([r['label'] for r in labels])
    original=[json.loads(line) for line in (src/'scores.jsonl').read_text().splitlines()]
    assert [r['image_id'] for r in original]==ids and len(set(ids))==len(ids)==n
    data={}
    cost=0
    for i in range(8):
        t=read(dst/f'time{i}.json')
        f=dst/f'p{i}.jsonl'
        assert sha(f)==t['sha256']
        cost+=t['seconds']/3600
        rows=[json.loads(row) for row in f.read_text().splitlines()]
        assert [r['image_id'] for r in rows]==ids[i::8]
        data.update({r['image_id']:r['z_P'] for r in rows})
    y=np.array([r['z_Y'] for r in original])
    p=np.array([data[i] for i in ids])
    merged=dst/'scores.jsonl'
    merged.write_text(''.join(json.dumps(dict(image_id=i,z_Y=v,z_P=w))+'\n' for i,v,w in zip(ids,y,p)))
    audit[split]=dict(n=n,sha256=sha(merged),raw_source_sha256=cfg['merged_sha256'],gpu_hours=cost,prompt=read(dst/'prompt.json'),violations=int(sum(y>p)))
    for key,x in [('Y',y),('P',p)]:
        audit[split][key]=dict(unique=len(np.unique(x)),grid=int(sum(x*4==np.round(x*4))))
        assert np.isfinite(x).all() and audit[split][key]['unique']>=n*(1 if n==500 else .99) and not audit[split][key]['grid']
    print(split,audit[split]['P'],cost)
    zs={'Raw':y,'P':p,**{f'Eq5_{a}':project(y,p,a) for a in (.5,.75,.85)}}
    if split=='train':
        targets={}
        for k,z in zs.items():
            targets[k]=dict(zip(ids,expit(z/4)))
            dist[k]=dict(q=stats(expit(z/4)),logit_T4=stats(z/4),logit_raw=stats(z))
    else:
        for k,z in zs.items():replay[k]=binary_metrics(l,expit(z/4))
ref=read(old/'static_replay.json')
assert ref['dev_sha256']==sha(manifest)
replay['BWIP-AND .75 (historical)']=next(m for m in ref['methods'] if m['method']=='BWIP-AND alpha=0.75')
# Independent dual convex optimization. The multiplier maximizes the concave
# dual where sigmoid(y-lambda/wY) - sigmoid(p+lambda/wP) crosses zero.
idx=np.random.default_rng(42).choice(500,200,replace=False)
checks={}
for a in (.5,.75,.85):
    errors=[]
    for u,v in zip(y[idx],p[idx]):
        def derivative(t):
            left,right=u-t/(1-a),v+t/a
            if left+right>0:
                return expit(-right)-expit(-left)
            return expit(left)-expit(right)
        t=0 if u<=v else brentq(derivative,0,abs(u-v)+1,xtol=1e-15,rtol=1e-15)
        errors.append(abs(u-t/(1-a)-project(u,v,a)))
    checks[str(a)]=dict(max_error=float(max(errors)),temperature_error=float(max(abs(project(y,p,a)/4-project(y/4,p/4,a)))))
    assert max(errors)<1e-12 and checks[str(a)]['temperature_error']==0
x,b=replay['Eq5_0.75'],replay['Eq5_0.85']
a=.75 if x['auroc']-b['auroc']>.005 and x['brier']<b['brier'] else .85
key=f'Eq5_{a}'
gain=replay[key]['auroc']-replay['Raw']['auroc']
path=root/'targets.json'
save(path,{'M06':targets[key]})
report=dict(test_access=False,temperature=4,locked_alpha=a,m06_locked_method=key,targets_sha256=sha(path),gain=gain,gate_passed=gain>=.015,cache=audit,static=replay,checks=checks,indices=idx.tolist(),distribution=dist,fields=['mean','sd','p10','p50','p90','positive_minus_negative'])
save(root/'static_replay.json',report)
print(checks,a,gain,report['gate_passed'])
for k,m in replay.items():print(k,*[round(m[j],5) for j in ['auroc','ap','recall_at_5pct_fpr','recall_at_10pct_fpr','brier','ece_15_equal_width']])

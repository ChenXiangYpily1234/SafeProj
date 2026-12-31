"""CPU replay from the repo root. No test labels or student predictions."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, entr, logit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path('results')
OUT = R/'saip_risk'


def rows(path):
    with path.open() as f:
        yield from map(json.loads, f)


def load(task, teacher):
    if task == 'PRM':
        data = R/'math_prm800k_seed42/data'
        labels = {r['id']: r['label'] for r in rows(data/'annotations.jsonl')}
        gold = list(rows(data/'dev.jsonl'))
        cache = [(r['id'], [r['overall'], *r['steps']])
                 for r in rows(R/'math_prm800k_3routes_eval/C_cache/dev/scores.jsonl')]
        y = [labels[r['id']] for r in gold]
    else:
        folder = 'hateful_memes' if task == 'HM' else 'evade-bench'
        gold = json.loads(Path('../datasets', folder, 'dev_seen.json').read_text())
        y = [r['label'] for r in gold]
        if task == 'HM':
            if teacher == 'Qwen3':
                cache = [(r['image_id'], [r['z_Y'], r['z_P']])
                         for r in rows(R/'hm_singlep_opcd/cache/dev_seen/scores.jsonl')]
            else:
                cache = [(r[0], r[2:4]) for i in range(8)
                         for r in json.loads((R/f'hm_cross_model_lora/{teacher}/dev{i}.json').read_text())]
        else:
            path, key = ('evade_reviewer_supplements/task4_fp32_dev_cache','logits') if teacher == 'Qwen3' else (f'evade_cross_model/{teacher}/cache_dev','z')
            cache = [(r['id'], r[key]) for i in range(8) for r in rows(R/path/f'{i}.jsonl')]
    ids = [r['id'] for r in gold]
    lookup = dict(cache)
    assert len(cache) == len(lookup) == len(ids) == 500 and set(ids) == lookup.keys()
    x = [np.array(lookup[i], float) for i in ids]
    assert all(len(v)>1 and np.isfinite(v).all() for v in x)
    if task != 'PRM':
        assert all(len(v)==(2 if task=='HM' else 25) for v in x)
    return ids, np.array(y), np.array([r.get('group',r['id']) for r in gold]), x


def project(z, rules, or_task, wy, weights):
    order = np.argsort(-rules if or_task else rules)
    if or_task and z>rules[order[0]] and np.ptp(weights)>0:
        # Below max(rules) the max-rule endpoint dominates. Above it, any
        # one rule may witness equality, so compare all weighted branches.
        candidates = np.maximum(rules[order[0]],(wy*z+weights*rules)/(wy+weights))
        def kl(reference):
            return (np.logaddexp(0,reference)-np.logaddexp(0,candidates)
                    +expit(candidates)*(candidates-reference))
        cost = wy*kl(z)+weights*kl(rules)
        return candidates[cost.argmin()],1
    v, total, k = z, wy, 0
    for i in order:
        if not (or_task and k == 0) and (rules[i] <= v if or_task else rules[i] >= v):
            break
        w = weights[i]
        v = (total*v + w*rules[i])/(total+w)
        total += w
        k += 1
    return v, k


def features(task, x):
    temp = 3 if task=='PRM' else 4
    a = .85 if task=='HM' else .75
    ev = task=='EVADE'
    z = np.array([v[0] for v in x])
    b = [v[1:] for v in x]
    m = np.array([max(u) if ev else min(u) for u in b])
    hard = m if ev else np.minimum(z,m)
    def solve(alpha):
        return np.array([project(t,u,ev,1-alpha,np.full(len(u),alpha)) for t,u in zip(z,b)]).T
    soft,k = solve(a)
    p = {name:expit(v/temp) for name,v in dict(Raw=z,SAIP=soft,Hard=hard,
                                               Interp=z+a*(hard-z),Half=solve(.5)[0]).items()}
    if ev:
        for down in (.5,.25,.1):
            p[f'Asym{down}'] = expit(np.where(z<m,solve(.95)[0],solve(down)[0])/temp)
        log_none = np.array([-np.logaddexp(0,u).sum() for u in b])
        p['NoisyOR'] = expit((np.log(-np.expm1(log_none))-log_none)/temp)
        p['OneSided'] = expit(np.maximum(z,m)/temp)
    if task=='PRM':
        p['ProductAND'] = np.array([expit(u/temp).prod() for u in b])
    def entropy(q):
        return entr(q)+entr(1-q)
    def weighted(v):
        w = 1-entropy(expit(v/temp))/np.log(2)+1e-6
        return project(v[0],v[1:],ev,w[0],w[1:])[0]
    p['Entropy'] = expit(np.array(list(map(weighted,x)))/temp)
    stats = np.array([[np.diff(np.sort(-u if ev else u)[:2])[0] if len(u)>1 else 0,
                       expit(u/temp).mean(),expit(u/temp).std(),len(u)] for u in b])
    X = np.c_[z,abs(z),m,m-z,k,entropy(p['Raw']),stats]
    return p,X,k,np.sign(hard-z)


def fit(p,X,y,folds):
    q = p['Raw']
    out = {}
    for tr,va in folds:
        def put(name,v):
            out.setdefault(name,np.zeros(len(q)))[va] = v
        for name,F in [('Platt',X[:,:1]),('Fusion',X)]:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=.1))
            put(name,model.fit(F[tr],y[tr]).predict_proba(F[va])[:,1])
        for end in ('SAIP','Hard'):
            score = logit(np.clip(p[end],1e-12,1-1e-12))[:,None]
            model = make_pipeline(StandardScaler(), LogisticRegression(C=.1))
            put('Platt'+end,model.fit(score[tr],y[tr]).predict_proba(score[va])[:,1])
        z,m = X[:,0],X[:,2]
        grid = expit((z[:,None]+(m-z)[:,None]*np.linspace(0,1,21))/(3 if 'ProductAND' in p else 4))
        put('LogitMix',grid[va,np.mean((grid[tr]-y[tr,None])**2,axis=0).argmin()])
        for end in ('SAIP','Hard'):
            d = p[end]-q
            target = y-q
            def moment(idx):
                return np.clip(d[idx]@target[idx]/max(d[idx]@d[idx],1e-12),0,1)
            global_lam = moment(tr)
            lam = np.zeros(len(va))
            for sign in (-1,1):
                idx = tr[sign*d[tr]>0]
                lam[sign*d[va]>0] = moment(idx)
            F = StandardScaler().fit(X[tr]).transform(X)
            # Regularized conditional Brier risk around the global solution.
            reg = Ridge(alpha=1.,fit_intercept=False).fit(F[tr]*d[tr,None],target[tr]-global_lam*d[tr])
            gain = 2*d*target-d*d
            gate = Ridge(alpha=20.).fit(F[tr],gain[tr]).predict(F[va])>0
            for name,w in [('Global',global_lam),('Direction',lam),('Adaptive',np.clip(global_lam+reg.predict(F[va]),0,1)),('Gate',gate)]:
                put(name+end,q[va]+w*d[va])
    return out


def diagnose(p,y,k,direction):
    loss = {name:(v-y)**2 for name,v in p.items()}
    raw,sa,hard = [loss[n] for n in ('Raw','SAIP','Hard')]
    oracle = np.minimum.reduce([raw,sa,hard])
    for name,mask in [('all',k>=0),('up',direction>0),('down',direction<0),
                      ('k0',k==0),('k1',k==1),('k2',k==2),('k3+',k>=3)]:
        r,s,h,o = [v[mask] for v in (raw,sa,hard,oracle)]
        row = dict(group=name,n=len(r),share=mask.mean())
        if len(r):
            row.update(improve=(r>s+1e-12).mean(),hurt=(s>r+1e-12).mean(),
                       raw_unique=(r+1e-12<np.minimum(s,h)).mean(),hard_unique=(h+1e-12<np.minimum(s,r)).mean(),
                       tie=(np.abs(r-h)<=1e-12).mean(),oracle=o.mean(),oracle_gain=(r-o).mean(),
                       saip_gain=(r-s).mean(),hard_gain=(r-h).mean(),exact_gain=(loss['Interp'][mask]-s).mean())
        yield row


def save(name, records):
    with (OUT/name).open('w') as f:
        fields = dict.fromkeys(key for record in records for key in record)
        writer = csv.DictWriter(f,fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(records)


def main():
    OUT.mkdir(exist_ok=True)
    metrics,diag,detail = [],[],[]
    for task,teacher in [('HM','Qwen3'),('EVADE','Qwen3'),('PRM','Qwen3'),('HM','Qwen35'),('EVADE','Qwen35')]:
        ids,y,g,x = load(task,teacher)
        folds = list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x,y,g))
        fold = np.full(len(y),-1)
        for j,(tr,va) in enumerate(folds):
            assert not set(g[tr]) & set(g[va])
            fold[va] = j
        assert min(fold)>=0
        conditions = [('clean',0)]
        if teacher=='Qwen3':
            conditions.extend((kind,s) for kind in ('flip','sigma') for s in range(101,106))
        for kind,seed in conditions:
            meta = dict(task=task,teacher=teacher,noise=kind,seed=seed)
            rng = np.random.default_rng(seed)
            data = [v.copy() for v in x]
            for v in data:
                if kind=='flip':
                    v[1:] *= np.where(rng.random(len(v)-1)<(.2 if task=='HM' else .15),-1,1)
                elif kind=='sigma':
                    v[1:] += rng.normal(0,2,len(v)-1)
            p,X,k,d = features(task,data)
            diag.extend({**meta,**r} for r in diagnose(p,y,k,d))
            if kind=='clean':
                clean_p,clean_X = p.copy(),X
            else:
                # First half is clean calibration, second half is perturbed validation.
                both = {name:np.r_[clean_p[name],v] for name,v in p.items()}
                transfer = fit(both,np.vstack([clean_X,X]),np.tile(y,2),
                               [(tr,va+len(y)) for tr,va in folds])
                p.update({'CleanFit'+name:v[len(y):] for name,v in transfer.items()})
            p.update(fit(p,X,y,folds))
            if kind=='clean':
                for i,key in enumerate(ids):
                    detail.append(dict(**meta,id=key,fold=fold[i],group=g[i],label=y[i],active=int(k[i]),
                                       direction=int(d[i]),**{n:v[i] for n,v in p.items()}))
            for name,v in p.items():
                loss = (v-y)**2
                gain = (p['SAIP']-y)**2-loss
                metrics.append(dict(**meta,method=name,brier=loss.mean(),auroc=roc_auc_score(y,v),
                                    ap=average_precision_score(y,v),gain=gain.mean(),
                                    wins=sum(int(gain[va].mean()>1e-12) for _,va in folds)))
    save('diagnostics.csv',diag)
    save('metrics.csv',metrics)
    save('oof.csv',detail)


if __name__=='__main__':
    main()

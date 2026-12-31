import os,json,sys,hashlib,numpy as np,pandas as pd
from pathlib import Path
from metrics import *
assert os.environ['CUDA_VISIBLE_DEVICES']==''
S=Path(__file__).resolve().parent;H=S.parents[1]/'hm_direct_iv3_supplements';R=S.parents[1]/'hm_3epoch_3seed_testseen'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
sp=sys.argv[1];dev=sp=='dev';F=S/'frozen_dev_thresholds.json'
t=read(H/'frozen.json') if dev else read(F)
if not dev:assert sha(F)==(S/'lock.sha256').read_text()
rr=read(Path('../datasets/hateful_memes')/(sp+'_seen.json'));y=np.array([r['label'] for r in rr])
keys=['auroc','ap','macro_f1_at_0_5','macro_f1_at_dev','recall_at_5pct_fpr','recall_at_10pct_fpr','brier','ece_15_equal_width','recall_d','realized_fpr_d']
names=dict(Teacher='8B Teacher Direct',Zero='2B Zero-Shot Direct',Raw='Raw',M02='Noisy-OR',M03='Product-AND',M04='R²-Guard',M05a='Veto Raw',SAIP='SAIP')
seeds=[41,42,43];stats=[];curves=[];pred={};summary=[]
def gather(d):
 files=[d/f'{sp}_predictions.jsonl'] if H in d.parents else [d/f'{sp}_{i}.jsonl' for i in range(8)]
 records=[json.loads(line) for f in files for line in f.open()]
 ix={r['image_id']:r for r in records};assert len(ix)==len(records)==len(y)
 rows=[ix[r['id']] for r in rr];assert all(x['label']==v and not x['evidence_text'] for x,v in zip(rows,y))
 p=np.array([x['prob'] for x in rows]);z=np.array([x['logit_fp32'] for x in rows])
 assert np.isfinite(z).all() and np.array_equal(z,z.astype('f')) and np.allclose(p,1/(1+np.exp(-z)),atol=1e-14,rtol=0)
 qa=dict(unique_rate=len(set(z))/len(y),grid_rate=np.mean(abs(z*4-np.rint(z*4))<1e-7))
 return p,qa
def record(n,p,qa,cost,ep,d=None):
 if dev:
  neg=np.sort(p[y==0])[::-1]
  a=dict(threshold=best_dev_threshold(y,p)['threshold'],fpr10_threshold=float(np.nextafter(neg[len(neg)//10],np.inf)))
  if n in t:assert all(a[k]==t[n][k] for k in a) and (not ep or t[n]['epoch']==ep)
  else:
   if d:a.update(epoch=ep,adapter=str(d),sha=sha(d/'adapter_model.safetensors'))
   t[n]=a
 pred[n]=p;v=binary_metrics(y,p);th=t[n];yes=p>=th['fpr10_threshold']
 v.update(macro_f1_at_dev=macro_f1_at_threshold(y,p,th['threshold']),recall_d=yes[y==1].mean(),realized_fpr_d=yes[y==0].mean())
 stats.append(dict(method=names[k],run=n,epoch=ep,train_gpu_h=cost,**{j:v[j] for j in keys},**qa,t_dev=th['threshold'],t_fpr=th['fpr10_threshold']))
for k in names:
 start=len(stats)
 if k in ('Teacher','Zero'):record(k,*gather(S/k/sp),0,0)
 else:
  for seed in seeds:
   n=f'{k}_{seed}';root=(H if k in ('Raw','SAIP') else S)/n;d=root/'full';cfg=read(d/'summary.json')
   assert cfg['updates']==399 and cfg['order']==read(H/f'Raw_{seed}/full/summary.json')['order']
   if dev:
    epochs=[]
    for ep in [1,2,3]:
     a=d/f'epoch{ep}';p,qa=gather(a);auc=binary_metrics(y,p)['auroc'];epochs.append((auc,ep,p,qa,a));curves.append(dict(run=n,epoch=ep,auc=auc,**qa))
    _,ep,p,qa,a=max(epochs,key=lambda x:x[0])
   else:p,qa=gather(root/'test');ep=t[n]['epoch'];a=None
   record(n,p,qa,cfg['gpu_h'],ep,a)
 group=stats[start:];df=pd.DataFrame(group)
 summary.append(dict(method=names[k],epochs='/'.join(map(str,df.epoch)),gpu_h_total=df.train_gpu_h.sum(),**df[keys+['unique_rate','grid_rate']].mean().to_dict(),**{j+'_sd':df[j].std() for j in keys}))
 if len(group)==3:
  p=np.mean([pred[r['run']] for r in group],0)
  record(k+'_avg',p,dict(unique_rate=len(set(p))/len(y),grid_rate=None),0,None)
pd.DataFrame(stats).to_csv(S/f'{sp}_runs.csv',index=False);pd.DataFrame(summary).to_csv(S/f'{sp}_main.csv',index=False)
np.savez(S/f'{sp}.npz',ids=[r['id'] for r in rr],y=y,**pred)
if dev:
 pd.DataFrame(curves).to_csv(S/'curves.csv',index=False)
 assert all(r['unique_rate']>=.995 and r['grid_rate']<.0001 for r in stats if r['epoch'] is not None)
 assert len(t)==26
 with F.open('x') as f:json.dump(t,f,indent=2)
 (S/'lock.sha256').write_text(sha(F));sys.exit()
old=read(R/'three_seed_test_summary.json')['summary']['test_seen'];comp=[]
for row,m in zip(summary,['teacher','zero','M01','M02','M03','M04','M05a','M06']):
 for j in keys:
  o=old[m]['metrics'][j]['mean'];comp.append(dict(method=row['method'],opcd_id=m,metric=j,direct=row[j],opcd=o,delta=row[j]-o))
pd.DataFrame(comp).to_csv(S/'comparison.csv',index=False)
def bootstrap_scores(y, p, threshold, multiplicity):
    """One row per draw. Collapse tied scores before integrating ROC/PR."""
    order = np.argsort(-p, kind="stable")
    groups = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    w = multiplicity[:, order]
    pos = np.add.reduceat(w * y[order], groups, axis=1)
    neg = np.add.reduceat(w * (1 - y[order]), groups, axis=1)
    tp, fp = pos.cumsum(axis=1), neg.cumsum(axis=1)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    auc = ((tp - pos / 2) * neg).sum(axis=1) / (n0 * n1)
    ap = (pos * tp / np.maximum(tp + fp, 1)).sum(axis=1) / n1

    def recall(limit):
        return np.where(fp <= n0 * limit, tp, 0).max(axis=1) / n1

    def f1(t):
        yes = p >= t
        correct_pos = multiplicity[:, yes & (y == 1)].sum(axis=1)
        correct_neg = multiplicity[:, ~yes & (y == 0)].sum(axis=1)
        wrong = len(y) - correct_pos - correct_neg
        return correct_pos / (2 * correct_pos + wrong) + correct_neg / (2 * correct_neg + wrong)

    brier = (multiplicity * (p - y)**2).sum(axis=1) / len(y)
    return np.column_stack((auc, ap, f1(.5), f1(threshold), recall(.05), recall(.1), brier))
def draws(y):
 rng=np.random.default_rng(42);c=np.zeros((2001,len(y)),np.int32);c[0]=1
 for l in [0,1]:
  ix=np.where(y==l)[0];np.add.at(c[1:],(np.arange(2000)[:,None],rng.choice(ix,(2000,len(ix)))),1)
 return c
c=draws(y);dist={};out=[]
for n,p in pred.items():
 if n=='Teacher':continue
 ece=np.abs(c@((p-y)[:,None]*np.eye(15)[np.minimum(14,(15*p).astype(int))])).sum(1)/len(y)
 yes=p>=t[n]['fpr10_threshold']
 dist[n]=np.column_stack((bootstrap_scores(y,p,t[n]['threshold'],c),ece,*[c[:,(y==j)&yes].sum(1)/(y==j).sum() for j in [1,0]]))
 row=next(r for r in stats if r['run']==n)
 np.testing.assert_allclose(dist[n][0],[row[j] for j in keys],atol=1e-12)
for s in [*seeds,'avg']:
 for i,j in enumerate(keys):
  group=[]
  for k in list(names)[1:-1]:
   n=k if k=='Zero' else f'{k}_{s}'
   x=dist[f'SAIP_{s}'][:,i]-dist[n][:,i];lo,hi=np.quantile(x[1:],[.025,.975])
   group.append(dict(seed=s,metric=j,baseline=names[k],delta=x[0],lo=lo,hi=hi,p=(1+(abs(x[1:]-x[0])>=abs(x[0])).sum())/2001))
  adj=0
  for h,r in enumerate(sorted(group,key=lambda a:a['p'])):
   adj=min(1,max(adj,(6-h)*r['p']));r['holm']=adj
  out.extend(group)
pd.DataFrame(out).to_csv(S/'holm.csv',index=False)

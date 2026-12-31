from data_review import *
import numpy as np,ast
node=next(x for x in ast.parse(Path('training/evade_pc_opcd_fixed/pc_objectives.py').read_text()).body if getattr(x,'name','')=='witness_or_logits')
exec(ast.unparse(node))
from scipy.special import expit
from metrics import binary_metrics
R=Path('results');H=S.parent/'hm'
old=read(R/'hm_direct_iv3_supplements/targets.json')
P={r['image_id']:r['z_P'] for f in (R/'hm_singlep_opcd/cache/train').glob('p?.jsonl') for r in lines(f)}
Y={r['image_id']:r['z_Y'] for r in lines(R/'hm_8row_seed42/teacher_cache/train/scores.jsonl')}
assert len(Y)==8500 and Y.keys()==P.keys() and all(abs(old['SAIP'][i]-expit((Y[i]-.85*max(Y[i]-P[i],0))/4))<1e-12 for i in Y)
save(H/'targets.json',dict(Hard={i:expit(min(Y[i],P[i])/4) for i in Y},Raw10=old['Raw'],SAIP10=old['SAIP']))
for sp in ['train','dev']:
 rr=rows(sp)
 fs=(R/'evade_offline_rule_seed42').glob('no_evidence_?.jsonl') if sp=='train' else (R/'evade_reviewer_supplements/task4_fp32_dev_cache').glob('?.jsonl')
 cache={r['id']:r['logits'] for f in fs for r in lines(f)}
 z=np.array([cache[r['id']] for r in rr]);a=z[:,0];b=z[:,1:];assert b.shape==(len(rr),24)
 w=witness_or_logits(z,.75)[:,0];m=b.max(1);v=np.where(a<m,w,a)
 u=expit(a/4)>expit(b/4).sum(1)
 l=np.zeros(sum(u));h=l+100
 def gap(t):return expit(a[u]/4-t/.25)-expit(b[u]/4+t[:,None]/.75).sum(1)
 for _ in range(80):
  t=(l+h)/2;g=gap(t);l=np.where(g>0,t,l);h=np.where(g>0,h,t)
 assert (abs(gap(l))<1e-12).all()
 v[u]=a[u]-16*l
 print(sp,len(a),sum(a<m),sum(u),sum(v!=w))
 def odds(x):return 4*(x-np.log(-np.expm1(x)))
 obj=dict(Hard=m,Frechet=v,ProductAND=odds(-np.logaddexp(0,-b/4).sum(1)))
 if sp=='train':
  old=read(R/'evade_ablation_seed42/E07/rule_cache.json')
  assert max(abs(w-[old['logits'][r['id']] for r in rr]))<1e-10
  for k,x in obj.items():save(S/f'M_OffKD_{k}.json',dict(train_sha256=read(data/'manifest.json')['splits']['train']['sha256'],logits=dict(zip([r['id'] for r in rr],x))))
 else:
  obj.update(Raw=a,Witness=w,NoisyOR=-odds(-np.logaddexp(0,b/4).sum(1)))
  save(S/'static.json',{k:binary_metrics(np.array([r['label'] for r in rr]),expit(x/4)) for k,x in obj.items()})

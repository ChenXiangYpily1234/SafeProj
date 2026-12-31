import json,numpy as np,ast,os
from pathlib import Path
from scipy.special import expit,logit
from scipy.optimize import brentq
assert os.environ['CUDA_VISIBLE_DEVICES']==''
R=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
def save(p,x):p.write_text(json.dumps(x,allow_nan=False))
exec(ast.unparse(next(x for x in ast.parse(Path('training/evade_pc_opcd_fixed/pc_objectives.py').read_text()).body if getattr(x,'name','')=='witness_or_logits')))
def targets(ids,p,s,m,tag,rhos):
 return {f'R8_{tag}_'+k:dict(zip(ids,v,strict=True)) for k,v in dict(LogitMix=m,ShrinkMix_050=(p+m)/2,**{'ShrinkSAIP_'+k:p+r*(s-p) for k,r in rhos.items()}).items()}
h=list(map(json.loads,open('results/hm_singlep_opcd/cache/train/scores.jsonl')))
ids=[v['image_id'] for v in h];assert len(set(ids))==len(h)==8500
z,b=np.array([[v['z_Y'],v['z_P']] for v in h]).T
p=expit(z/4);s=expit((z-.85*np.maximum(z-b,0))/4)
old=read('results/hm_direct_iv3_supplements/targets.json')
for k,v in [('Raw',p),('SAIP',s)]:np.testing.assert_allclose(v,[old[k][i] for i in ids],rtol=0,atol=1e-12)
save(R/'hm/targets.json',targets(ids,p,s,expit((.15*z+.85*b)/4),'HM',dict(DevRho=.9287970577102789,**{'050':.5})))
ids=[r['id'] for r in read('../datasets/evade-bench/train.json')]
cache={r['id']:r['logits'] for f in Path('results/evade_offline_rule_seed42').glob('no_evidence_?.jsonl') for r in map(json.loads,open(f))}
x=np.array([cache[i] for i in ids]);assert x.shape==(7332,25)
z=x[:,0];b=x[:,1:];p=expit(z/4)
def project(a):return expit(witness_or_logits(np.c_[z+a,b],.75)[:,0]/4)
s=project(0);m=expit((.25*z+.75*b.max(1))/4)
d=targets(ids,p,s,m,'EVADE',{'050':.5,'075':.75,'025':.25})
goal=((p+s)/2).mean();info={}
for k,f in [('P1_Shift',lambda v:expit(logit(s)+v)),('P3_MeanConstrained',project)]:
 v=brentq(lambda v:f(v).mean()-goal,-100,100,xtol=1e-14)
 assert abs(f(v).mean()-goal)<1e-14
 info[k]=[v,f(v).mean(),goal];d['R8_EVADE_'+k+'_050']=dict(zip(ids,f(v)))
save(R/'evade/constraints.json',info)
for k,v in d.items():save(R/'evade'/(k+'.json'),dict(train_sha256=read('../datasets/evade-bench/manifest.json')['splits']['train']['sha256'],logits=v))
for pair in ['InternVL3','Qwen25VL']:
 a=np.load(R/(pair+'_train.npz'));assert list(a['ids'])==ids
 z=a['x'][:,0];b=a['x'][:,1:];w=np.array(read('results/evade_pc_opcd_v3_audit_fixed/frozen_training_config.json')['pgm_weights'])
 eps=np.finfo(float).eps;u=np.log1p(-np.clip(expit(b),eps,1-eps)).sum(1)
 d=dict(Raw=a['Raw'],NoisyOR=expit((np.log(-np.expm1(u))-u)/4),R2Guard=expit(z/4+(np.logaddexp(0,b/4)-np.logaddexp(0,b/4-w)).sum(1)),VetoRaw=z,SAIP=a['SAIP'],Shrink050=(a['Raw']+a['SAIP'])/2)
 path=R/'family'/pair;path.mkdir(exist_ok=True)
 save(path/'targets.json',{k:dict(zip(ids,v)) for k,v in d.items()})

from pathlib import Path
import json,os,math,numpy as np,pandas as pd
from scipy.special import expit,logit
assert os.environ['CUDA_VISIBLE_DEVICES']==''
D=Path(__file__).parent;R=Path('results');F=R/'math_track_c_final_closure';B=F/'blind'
read=lambda p:json.loads(p.read_text())
lines=lambda p:list(map(json.loads,p.open()))
def tests(groups,pairs,names):
 out=[]
 for a,b in pairs:
  diff=groups[a]-groups[b]
  for i,m in enumerate(names):
   u=diff[:,i];lo,hi=np.quantile(u[1:],[.025,.975])
   out.append(dict(left=a,right=b,metric=m,d=u[0],lo=lo,hi=hi,p=(1+(abs(u[1:]-u[0])>=abs(u[0])).sum())/2001))
 for name in names:
  prev=0
  for i,x in enumerate(sorted([r for r in out if r['metric']==name],key=lambda x:x['p'])):
   x['holm']=prev=max(prev,min(1.,x['p']*(len(pairs)-i)))
 return out
def draws(y):
 rng=np.random.default_rng(42);c=np.zeros((2001,len(y)),np.int32);c[0]=1
 for l in [0,1]:
  ix=np.where(y==l)[0];np.add.at(c[1:],(np.arange(2000)[:,None],rng.choice(ix,(2000,len(ix)))),1)
 return c
def f1ece(p,y,t,c):
 def f(th):
  tp=c@((p>=th)*y);tn=c@((p<th)*(1-y));e=c.sum(1)-tp-tn
  return tp/(2*tp+e)+tn/(2*tn+e)
 ece=np.abs(c@((p-y)[:,None]*np.eye(15)[np.minimum(14,(p*15).astype(int))])).sum(1)/c.sum(1)
 return np.stack([f(.5),f(t),ece],1)
def e11():
 X=R/'evade_lora_final_supplements';K=X/'part2_direct_kd_8row';H=R/'evade_reviewer_supplements/task2_offpolicy'
 T=read(K/'all_thresholds.json');rr=read(Path('../datasets/evade-bench/test_seen.json'));y=np.array([r['label'] for r in rr]);c=draws(y)
 methods=['E20','Raw','NoisyOR','R2Guard','EVADEDecomp','Veto','SAIP'];allm={};summ=[]
 for name in methods:
  ps=[];key='E20' if name=='E20' else 'M_OffKD_'+name
  for seed in (41,42,43):
   k=key if key=='E20' else key+'_'+str(seed)
   root=X/'part1_direct_refs' if key=='E20' else H if name in ['Raw','SAIP'] else K
   idx={r['image_id']:r for r in lines(root/k/'test_predictions.jsonl')};assert len(idx)==2000 and all(idx[r['id']]['label']==r['label'] for r in rr)
   p=np.array([idx[r['id']]['prob'] for r in rr]);ps.append(p)
   allm.setdefault(str(seed),{})[name]=f1ece(p,y,T[k]['threshold'],c)
  allm.setdefault('mean',{})[name]=np.mean([allm[str(s)][name] for s in (41,42,43)],0)
  allm.setdefault('avg',{})[name]=f1ece(np.mean(ps,0),y,T[key if key=='E20' else key+'_avg']['threshold'],c)
 for scope,group in allm.items():
  for r in tests(group,[('SAIP',x) for x in methods[:-1]],['F1_05','F1_dev','ECE']):
   summ.append(dict(scope=scope,**r))
   if r['right']=='NoisyOR' and scope in ['mean','avg']:print(scope,r)
 pd.DataFrame(summ).to_csv(D/'E11.csv',index=False)
def e10():
 from tokenizers import Tokenizer
 t=Tokenizer.from_file('../models/Qwen3-4B/tokenizer.json')
 dev=lines(R/'math_prm800k_seed42/data/dev.jsonl');candidates=lines(B/'inputs.jsonl')[3400:]
 def features(rows):return np.array([[np.log(len(r['steps'])),np.log1p(len(t.encode('\n\n'.join(r['steps']),add_special_tokens=False).ids))] for r in rows])
 a=features(dev);b=features(candidates);idx=np.unique([r['group'] for r in dev],return_inverse=True)[1]
 def center(x):return x-(np.bincount(idx,x)/np.bincount(idx))[idx]
 methods={};params=[]
 for seed in (41,42,43):
  k=f'KD_SAIP_Unnorm_{seed}';z=np.fromfile(Path(read(F/'all_frozen_dev_thresholds.json')['models'][k]['folder'])/'dev.f32','f').astype(float)
  x=np.fromfile(B/k/'scores.f32','f')[3400:].astype(float).reshape(500,8)
  assert np.isfinite(z).all() and len(z)==500
  for tag,T in [('base',1),('T0.5',.5),('T2',2)]:
   assert np.array_equal(x==x.max(1,keepdims=True),x/T==(x/T).max(1,keepdims=True))
   methods.setdefault(tag,[]).append(x/T)
  for tag,cols in [('steps',[0]),('tokens',[1]),('joint',[0,1])]:
   w=np.linalg.lstsq(np.stack([center(a[:,j]) for j in cols],1),center(z),rcond=None)[0]
   params.append([seed,tag,w.tolist()]);methods.setdefault(tag,[]).append(x-(b[:,cols]@w).reshape(500,8))
 (D/'E10_dev_fit.json').write_text(json.dumps(params))
 y=np.array(read(B/'labels.json')['math']);M=np.vstack([np.ones(500),np.random.default_rng(42).multinomial(500,np.full(500,.002),2000)])/500
 res=[];groups={}
 for k,arr in methods.items():
  mask=np.array(arr)==np.max(arr,axis=2,keepdims=True);credit=(mask*y).sum(2)/mask.sum(2)
  if k=='base':base=credit.copy()
  res.append(dict(method=k,s41=credit[0].mean(),s42=credit[1].mean(),s43=credit[2].mean(),bon=credit.mean(),sd=credit.mean(1).std(ddof=1),changed=(np.argmax(arr,2)!=np.argmax(methods['base'],2)).mean()))
  groups[k]=(M@credit.mean(0))[:,None]
 groups['ZeroShot']=(M@np.fromfile(B/'ZeroShot/credit.f64','d'))[:,None]
 out=tests(groups,[(a,t) for a in ('steps','tokens','joint') for t in ('base','ZeroShot')],['BoN8'])
 print(pd.DataFrame(res));pd.DataFrame(res).to_csv(D/'E10.csv',index=False);pd.DataFrame(out).to_csv(D/'E10_tests.csv',index=False)
if __name__=='__main__':e10();e11()

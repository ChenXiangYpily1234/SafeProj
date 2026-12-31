import os,json,ast,numpy as np,pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
A=Path(__file__).parent;N=A/'part1_noise_stress';R=Path('results');M=R/'math_prm800k_seed42/data'
read=lambda p:json.loads(p.read_text())
lines=lambda p:list(map(json.loads,p.open()))
for path,k in [('math_saip/replay','project'),('evade_pc_opcd_fixed/pc_objectives','witness_or_logits')]:
 exec(ast.unparse(next(n for n in ast.parse(Path('training/'+path+'.py').read_text()).body if getattr(n,'name',None)==k)))
def metrics(y,p):
 return dict(AUC=roc_auc_score(y,p),AP=average_precision_score(y,p),Brier=np.mean((p-y)**2),ECE=np.abs(np.bincount(np.minimum(14,(15*p).astype(int)),weights=p-y)).sum()/len(y))
def targets(ds,z,b):
 T=3 if ds=='Math' else 4
 d={'Raw':z}
 for a in [.5,.75,.85,1.]:
  d[str(a)]=witness_or_logits(np.c_[z,b],a)[:,0] if ds=='EVADE' else np.array([project(x,u,a) for x,u in zip(z,b)])
 if ds=='EVADE':
  eps=np.finfo(float).eps;l=np.log1p(-np.clip(expit(b),eps,1-eps)).sum(1);d['NoisyOR']=(np.log(-np.expm1(l))-l)
 if ds=='Math':
  d['ProductAND']=np.array([np.prod(expit(u/3)) for u in b])
  d['R2Guard']=z+3*np.array([np.log((1+expit(u/3))/2).sum() for u in b])
  d['MinStep']=np.array(list(map(min,b)))
 return d
def probs(d,T):return {k:expit(v/T) if k!='ProductAND' else v for k,v in d.items()}
def qa(v):
 v=np.asarray(v);u=len(np.unique(v))/v.size;g=np.mean(abs(4*v-np.rint(4*v))<1e-7)
 return [u,g,'PASS' if u>=.995 and g<.0001 else 'FLAG']
def loadimg(ds,sp,name):
 if ds=='HM':
  if name=='Qwen3':
   p={r['image_id']:r['z_P'] for f in (R/'hm_singlep_opcd/cache'/sp).glob('p?.jsonl') for r in lines(f)}
   return {r['image_id']:[r['z_Y'],p[r['image_id']]] for r in lines(R/'hm_8row_seed42/teacher_cache'/sp/'scores.jsonl')}
  if name=='InternVL3':return {r['id']:[r['y'],r['p']] for f in (R/'hm_direct_iv3_supplements/iv').glob('?.jsonl') for r in lines(f)}
  return {r[0]:r[2:4] for i in range(8) for r in read(R/f'hm_cross_model_lora/{name}/dev{i}.json')}
 if name!='Qwen3':return {r['id']:r['z'] for f in (R/f'evade_cross_model/{name}/cache_dev').glob('?.jsonl') for r in lines(f)}
 fs=(N/'evade/fp32').glob('?.jsonl') if sp=='train' else (R/'evade_reviewer_supplements/task4_fp32_dev_cache').glob('?.jsonl')
 return {r['id']:r['logits'] for f in fs for r in lines(f)}
def noisy(b,kind,v,s):
 rng=np.random.default_rng(s)
 return [perturb(u,kind,v,rng) for u in b] if isinstance(b,list) else perturb(b,kind,v,rng)
def perturb(u,k,v,rng):return u+rng.normal(0,v,u.shape) if k=='sigma' else u*np.where(rng.random(u.shape)<v,-1,1)
if __name__=='__main__':
 cal=[];scan=[];quality=[]
 for ds in ['HM','EVADE','Math']:
  hm=ds=='HM';ev=ds=='EVADE';T=3 if ds=='Math' else 4
  if hm or ev:
   data=Path('../datasets')/('hateful_memes' if hm else 'evade-bench')
   for sp in ['train','dev_seen']:
    rr=read(data/(sp+'.json'));ids=[r['id'] for r in rr]
    for name in (['Qwen3'] if sp=='train' else ['InternVL3','Qwen35','Qwen25VL']+(['InternVL25','InternVL3_14B'] if ev else [])+['Qwen3']):
     cache=loadimg(ds,sp,name);assert set(cache)==set(ids)
     x=np.array([cache[i] for i in ids]);z=x[:,0];b=x[:,1:]
     for j,col in enumerate(x.T):quality.append([ds,name,sp,j,*qa(col)])
     if sp=='train':
      folder=N/ds.lower();folder.mkdir(exist_ok=True);obj={}
      for kind,v in [('flip',.2 if hm else .15),('sigma',2.)]:
       d=targets(ds,z,noisy(b,kind,v,101))
       for k in (['0.85','0.5','1.0'] if hm else ['0.75','0.5','1.0','NoisyOR']):
        key=kind+k
        if hm:obj[key]=dict(zip(ids,expit(d[k]/4)))
        else:(folder/f'M_OffKD_{key}.json').write_text(json.dumps(dict(train_sha256=read(data/'manifest.json')['splits']['train']['sha256'],logits=dict(zip(ids,d[k])))))
      if hm:(folder/'targets.json').write_text(json.dumps(obj))
      continue
     variants=dict(original=(z,b),shift=(z,b-b.mean(0)+z.mean()),standard=(z,(b-b.mean(0))/b.std(0)*z.std()+z.mean()))
     if hm and (A/f'{name}_blank.json').exists():
      h,p=read(A/f'{name}_blank.json');variants['blank']=(z-h,b-p)
     for mode,(a,c) in variants.items():
      gap=np.maximum(0,a-c[:,0] if hm else abs(c.max(1)-a))
      pred=probs(targets(ds,a,c),4);y=np.array([r['label'] for r in rr])
      raw=metrics(y,pred['Raw']);sa=metrics(y,pred['0.85' if hm else '0.75'])
      assert raw['AUC']==metrics(y,expit(z/4))['AUC']
      cal.append(dict(ds=ds,teacher=name,mode=mode,VR=np.mean(gap>0),VM_z=gap.mean(),raw_shift_delta=0,**{'Raw_'+k:v for k,v in raw.items()},**sa,delta_pp=100*(sa['AUC']-raw['AUC']),gate=sa['AUC']-raw['AUC']>=.01 and sa['Brier']<raw['Brier']))
   pd.DataFrame(cal).to_csv(A/'calibration.csv',index=False)
  else:
   rs=lines(R/'math_prm800k_3routes_eval/C_cache/dev/scores.jsonl');labels={r['id']:r['label'] for r in lines(M/'annotations.jsonl')}
   z=np.array([r['overall'] for r in rs]);b=[np.array(r['steps']) for r in rs];y=np.array([labels[r['id']] for r in rs])
   for j,col in enumerate([z,np.concatenate(b)]):quality.append([ds,'Qwen3','dev',j,*qa(col)])
  assert len(y)==500
  for kind,levels in [('sigma',[0,.5,1,1.5,2,3]),('flip',[0,.1,.2,.3])]:
   for v in levels:
    for s in range(101,106):
     for k,p in probs(targets(ds,z,noisy(b,kind,v,s)),T).items():scan.append(dict(ds=ds,noise=kind,level=v,method=k,seed=s,**metrics(y,p)))
 pd.DataFrame(quality,columns='ds teacher split channel unique grid status'.split()).to_csv(A/'cache_qa.csv',index=False)
 df=pd.DataFrame(scan);df.to_csv(N/'runs.csv',index=False)
 g=df.groupby(['ds','noise','level','method'])[['AUC','AP','Brier','ECE']].agg(['mean','std']);g.columns=['_'.join(c) for c in g.columns];g.to_csv(N/'scan.csv')

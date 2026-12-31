from devreport import *
import pandas as pd,sys
S=Path(__file__).resolve().parent
models={};curves=[]
for seed in SEEDS:
 for method,lab in [('KD_'+m,None) for m in read(S/'math/preregister.json')['methods']]:
  name=variant(method,seed);q=[]
  if lab:
   f=Path('results/math_track_c_baselines_supplement')/f'seed{seed}'/lab/'full'
   cfg=read(f/'train_config.json')
   assert all(cfg[k]==v for k,v in dict(seed=seed,updates=248,global_batch=64,temperature=3,rollouts_per_prompt=4,omega=.5,evidence_weight=.5,teacher='Qwen3-8B',student='Qwen3-4B',graph=True,warmup=10,learning_rate=5e-5,suffix='</think><answer>\n').items())
   assert [r['batch_sha256'] for r in rows(f/'train_log.jsonl')]==list(map(sig,batches(seed)))
  else:
   f=S/'math'/name/'full';summary=read(f/'summary.json')
   if summary['reason']=='unidirectional_collapse':
    old=rows(f/'log.jsonl')
    f=S/'math/fixed248'/name/'full';summary=read(f/'summary.json')
    new=rows(f/'log.jsonl')
    assert all(all(a[k]==b[k] for k in ('batch_sha256','lr','loss','gradient_norm')) for a,b in zip(old,new))
   assert summary['steps']==248 and summary['order']==sig(list(map(sig,batches(seed)))) and summary['reason'] is None
  for step in (62,124,186,248):
   cp=f/(('epoch' if lab else 'step')+str(step))
   if lab:
    rr=rows(cp/'dev/ordered.jsonl');assert [r['id'] for r in rr]==ids
    p,z=(np.array([r[k] for r in rr]) for k in ['prob','logit_fp32'])
   else:p,z=loadscore(cp)
   m,_=assess(p,z);q.append(dict(name=name,step=step,folder=str(cp),**m))
  best=min(q,key=lambda x:(x['brier'],x['step']));cp=Path(best['folder'])
  if lab:assert read(f.parent/'curve.json')['selected']['step']==best['step']
  for r in q:curves.append(dict(**r,selected=r==best))
  models[name]=dict(best,adapter_sha=checksum(cp/'adapter_model.safetensors'))
  print(name,best['step'],best['passed'])
if 'dry' not in sys.argv:
 pd.DataFrame(curves).to_csv(S/'curves.csv',index=False)
 with (S/'math_models.json').open('x') as file:json.dump(models,file,indent=2)

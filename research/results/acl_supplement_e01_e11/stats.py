import json,sys,os,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from metrics import binary_metrics,best_dev_threshold,macro_f1_at_threshold
assert os.environ['CUDA_VISIBLE_DEVICES']==''
ds,sp=sys.argv[1:];S=Path(__file__).parent/ds;hm=ds=='hm';dev=sp=='dev';read=lambda p:json.loads(p.read_text())
old=Path('results/hm_direct_iv3_supplements' if hm else 'results/evade_reviewer_supplements/task2_offpolicy')
freeze='frozen.json' if hm else 'frozen_dev_thresholds.json'
refs=read(old/freeze);t={} if dev else read(S/'all_thresholds.json')
rows=read(Path('../datasets')/('hateful_memes' if hm else 'evade-bench')/(sp+'_seen.json'));y=np.array([r['label'] for r in rows]);n=len(y)
assert n==(500 if dev else 1000 if hm else 2000)
def gather(d,reuse):
 files=[d/f'{sp}_predictions.jsonl'] if reuse else [d/f'{sp}_{j}.jsonl' for j in range(8)]
 a=[r for f in files for r in map(json.loads,f.open())];ix={r['image_id']:r for r in a};assert len(ix)==n==len(a)
 a=[ix[r['id']] for r in rows];assert [r['label'] for r in a]==y.tolist()
 z=np.array([r['logit_fp32'] for r in a]);p=np.array([r['prob'] for r in a])
 assert np.isfinite(z).all() and np.array_equal(z,z.astype('f')) and np.allclose(p,1/(1+np.exp(-z)),rtol=0,atol=1e-12)
 m=binary_metrics(y,p);m.update(unique=len(set(z))/n,grid=np.mean(abs(z*4-np.rint(z*4))<1e-7))
 return m,p
out=[];pred=[];curves=[]
for seed in [42,41,43]:
 for base in (['Raw','SAIP','ProductAND_post'] if ds=='ordered' else ['Raw','SAIP','Hard','Raw10','SAIP10'] if hm else ['Raw','SAIP','Hard','Frechet','ProductAND']):
  reuse=base in ('Raw','SAIP');k=('' if hm else 'M_OffKD_')+base+'_'+str(seed);folder=(old if reuse else S)/k
  if (folder/'train/stop.json').exists():continue
  cfg=read(folder/('full' if hm else 'train')/'summary.json')
  assert cfg['updates']==(399 if hm else 58)
  if base=='Raw':order=cfg['order'];prompt=cfg['prompt']
  assert cfg['order']==order and cfg['prompt']==prompt
  if dev:
   opts=[]
   for e in ([1,2,3] if hm else [1]):
    loc=folder/f'full/epoch{e}' if hm else folder
    m,p=gather(loc,reuse);opts.append((m,p,e,loc));curves.append(dict(method=base,seed=seed,epoch=e,**m))
   m,p,e,loc=max(opts,key=lambda x:x[0]['auroc'])
   th=best_dev_threshold(y,p)['threshold']
   if reuse:
    assert abs(th-refs[k]['threshold'])<1e-12 and (not hm or e==refs[k]['epoch']);th=refs[k]['threshold']
   t[k]=dict(threshold=th,epoch=e,adapter=str(loc if hm else folder/'train'))
  else:
   th=t[k]['threshold'];e=t[k]['epoch'];m,p=gather(folder/'test' if hm else folder,reuse)
  pred.append(p)
  out.append(dict(dataset=ds,method=base,seed=seed,source='archive' if reuse else 'new',epoch=e,threshold=th,AUROC=m['auroc'],AP=m['ap'],F1_05=m['macro_f1_at_0_5'],F1_dev=macro_f1_at_threshold(y,p,th),R5=m['recall_at_5pct_fpr'],R10=m['recall_at_10pct_fpr'],Brier=m['brier'],ECE=m['ece_15_equal_width'],unique=m['unique'],grid=m['grid'],GPU_h=0 if reuse else cfg['gpu_h']))
if dev:
 pd.DataFrame(curves).to_csv(S/'epochs.csv',index=False)
 for name,obj in [('all_thresholds.json',t),(freeze,{k:v for k,v in t.items() if (S/k).exists()})]:
  with (S/name).open('x') as f:json.dump(obj,f,indent=2)
pd.DataFrame(out).to_csv(S/(sp+'.csv'),index=False)

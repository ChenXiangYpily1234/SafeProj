from matrix import *
from concurrent.futures import ThreadPoolExecutor
import os,pandas as pd
assert os.environ['CUDA_VISIBLE_DEVICES']==''
rows=[];audit=[]
def put(ds,category,file,h,field):
 rows.append(dict(ds=ds,category=category,file=str(file),gpu_h=float(h),source=field))
def check(f):
 p=Path(f);key=p.parts[1]
 if not f.endswith('.json') or p.stat().st_size>12000000:return
 try:d=read(p)
 except Exception:return
 if not isinstance(d,dict):return
 costs={k:v for k,v in d.items() if 'gpu' in k.lower() and isinstance(v,(float,int))}
 audit.append(dict(file=f,fields=json.dumps(costs)))
 ds='HM' if key.startswith('hm') or '/hm/' in f or '/part1_hm' in f else 'Math' if key.startswith('math') or '/math/' in f else 'EVADE' if 'evade' in f else None
 if not ds:return
 if p.name=='cache_summary.json' and 'timing' in d:put(ds,'cache',p,d['timing']['gpu_hours_sum'],'per-rank')
 elif p.name=='train_summary.json' or (p.name=='summary.json' and ('updates' in d or 'steps' in d) and p.parent.name in ['train','full','smoke']):
  if 'train_s' in d:put(ds,'train',p,d['train_s']/450,'train_s x8')
  else:
   for k in ['training_gpu_hours','gpu_hours','gpu_h']:
    if k in costs:put(ds,'train',p,costs[k],k);break
with ThreadPoolExecutor(6) as pool:list(pool.map(check,(A/'cost_paths.txt').read_text().splitlines()))
for p in (R/'hm_singlep_opcd/cache').glob('*/time?.json'):put('HM','cache',p,read(p)['seconds']/3600,'rank')
for i in read(R/'math_prm800k_3routes_eval/costs.json')['runs']:
 if '_cache/' in i['path']:put('Math','cache',i['path'],i['hours'],'3routes_eval costs')
for name,folder in read(R/'evade_reviewer_supplements/task1_fp32_reeval/inventory.json')['available'].items():
 if not folder:continue
 p=Path(folder)/'rank0.jsonl'
 if p.exists():
  seq=list(map(json.loads,p.open()))
  if seq and 'elapsed_seconds' in seq[0]:put('EVADE','train',p,seq[-1]['elapsed_seconds']/450,'rank0 cumulative elapsed_seconds x8')
for p in (R/'evade_reviewer_supplements/task4_fp32_dev_cache').glob('?.json'):put('EVADE','cache',p,read(p)['seconds']/3600,'rank')
df=pd.DataFrame(rows).sort_values('file').drop_duplicates('file')
df.to_csv(A/'cost_detail.csv',index=False);pd.DataFrame(audit).sort_values('file').to_csv(A/'cost_inventory.csv',index=False)
print(df.groupby(['ds','category']).gpu_h.agg(['sum','size']).to_csv(A/'cost_summary.csv'))

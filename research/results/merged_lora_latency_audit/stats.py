import numpy as np,json,csv,sys,math
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent
def get(p):return json.loads(p.read_text())
def readj(k):return get(D/(k+'.json'))
a=get(R/'math_track_c_final_closure/all_frozen_dev_thresholds.json')['models']
thresholds={'Math_'+k:a[k+'_SAIP_Unnorm_42']['threshold'] for k in ('OP','KD')}
thresholds['HM_KD']=get(R/'hm_direct_iv3_supplements/frozen.json')['SAIP_42']['threshold']
thresholds['EVADE_KD']=get(R/'evade_reviewer_supplements/task2_offpolicy/frozen_dev_thresholds.json')['M_OffKD_SAIP_42']['threshold']
refs=dict(Math=get(R/'math_track_c_final_closure/latency.json')['results']['Probes']['mean'],HM=2483.556152166275,EVADE=3994.463255314331)
stats=[];eq=[];raw=[];diff=[]
for task,hist in refs.items():
 ids=readj(task+'_ids')[10:]
 teacher=readj(task+'_teacher')['mean']
 for name in [task+'_teacher']+[k+'_'+mode for k in thresholds if k.startswith(task+'_') for mode in ('unmerged','merged')]:
  v=readj(name)
  assert v['n']==(20 if name=='Math_KD_unmerged' else len(ids))
  stats.append(dict(name=name,**{k:v[k] for k in ['n','mean','p50','p95','throughput','GB']},vs_teacher=teacher/v['mean'],vs_history=hist/v['mean'],vs_unmerged=readj(name.replace('_merged','_unmerged'))['mean']/v['mean'] if name.endswith('_merged') and name!='Math_KD_merged' else None))
  for i,(ms,z) in enumerate(zip(v['ms'],v['z'])):raw.append(dict(name=name,index=i+1,id=ids[i],ms=ms,z=z))
for name,t in thresholds.items():
 ids=readj(name.split('_')[0]+'_ids')[10:]
 x=np.array(readj(name+'_unmerged')['z']);y=np.array(readj(name+'_merged')['z'])[:len(x)]
 err=np.abs(x-y);cut=math.log(t/(1-t))
 flip=(x>=0)!=(y>=0);ft=(x>=cut)!=(y>=cut)
 for i in range(len(x)):diff.append(dict(name=name,index=i+1,id=ids[i],before=x[i],after=y[i],abs_diff=err[i],flip05=bool(flip[i]),flip_dev=bool(ft[i])))
 for n in sorted({20,len(x)}):
  eq.append(dict(name=name,n=n,max_abs_diff=err[:n].max(),mean_abs_diff=err[:n].mean(),agreement=1-flip[:n].mean(),flips=int(flip[:n].sum()),threshold=t,agreement_dev=1-ft[:n].mean(),flips_dev=int(ft[:n].sum())))
cost={f.stem:(float(f.read_text())-float(f.with_suffix('.start').read_text()))/3600 for f in D.glob('*.end')}
for k,rows in dict(timing=stats,equivalence=eq,requests=raw,differences=diff).items():
 with (D/(k+'.csv')).open('x') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
with (D/'audit.json').open('x') as f:json.dump(dict(timing=stats,equivalence=eq,gpu_h=cost,total=sum(cost.values()),refs=refs,kd_math_paired20_speed=readj('Math_KD_unmerged')['mean']/np.mean(readj('Math_KD_merged')['ms'][:20])),f,indent=2)

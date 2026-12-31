"""Separate three noninterchangeable measures: batched cache work, serial multi-probe
teacher request latency and one-pass merged student deployment."""
from common import *
def profile():
 checkref();X=R/'merged_lora_latency_audit';m=R/'math_track_c_final_closure';ev=R/'evade_reviewer_supplements'
 v=table(X/'timing.csv');out1=[];metrics={}
 for r in v:
  k=r['name'];a=read(X/(k+'.json'));ms=np.array(a['ms']);n=len(ms)
  assert n==int(r['n']) and abs(np.mean(ms)-float(r['mean']))<1.e-10
  d=k.split('_')[0];model=k.removesuffix('_merged').removesuffix('_unmerged')
  cp=read(X/(model+'_source.json')) if 'teacher' not in k else {}
  out1.append(dict(key=k,dataset=d,setting='one pass',n=n,unit='ms/request',mean_ms=ms.mean(),P50_ms=np.median(ms),P95_ms=np.quantile(ms,.95),peak_GB=a['GB'],input_index=rel(X/(d+'_ids.json')),timing_file=rel(X/(k+'.json')),sha256=digest(X/(k+'.json')),checkpoint=cp.get('path',N),source_cp_sha=cp.get('sha256',N),evaluation='single L20Y, measured incl request overhead, 10 warm-up'))
  metrics[k]=ms.mean()
 a=read(m/'latency.json');ids=read(X/'Math_ids.json');xx=readids('PB','dev')
 assert [xx[i] for i in a['order']]==ids and len(ids)==110
 t=a['results']['Probes'];ms=np.array(t['measurements'])
 assert len(ms)==100 and abs(ms.mean()-t['mean'])<1.e-10
 out1.append(dict(key='Math_stepwise',dataset='Math',setting='overall plus every step, generation cap 128',n=len(ms),unit='ms/request',mean_ms=ms.mean(),P50_ms=np.median(ms),P95_ms=np.quantile(ms,.95),peak_GB=t['GB'],input_index=rel(X/'Math_ids.json'),timing_file=rel(m/'latency.json'),sha256=digest(m/'latency.json'),checkpoint=N,source_cp_sha=N,evaluation='independent serial probe benchmark, same PRM Dev 100, 10 warm-up, includes generation'))
 metrics['Math_stepwise']=ms.mean()
 ids=read(ev/'benchmark_ids.json');assert ids['warmup']+ids['measured']==read(X/'EVADE_ids.json')
 for tag in ['25Probe','Raw','M_OffKD_SAIP_42']:
  paths=[ev/f'latency_{tag}_{i}.json' for i in range(8)];data=[read(f) for f in paths]
  assert all(d['rank']==j and len(d['ms'])==25 for j,d in enumerate(data))
  ms=np.array([x for d in data for x in d['ms']])
  key='EVADE_old_'+tag;metrics[key]=np.mean(ms)
  out1.append(dict(key=key,dataset='EVADE',setting=tag,n=len(ms),unit='ms/request',mean_ms=ms.mean(),P50_ms=np.median(ms),P95_ms=np.quantile(ms,.95),peak_GB=N,input_index=rel(ev/'benchmark_ids.json'),timing_file='|'.join(map(str,paths)),sha256=sourcehash(paths)[0],checkpoint=N,source_cp_sha=N,evaluation='8 ranks, each times 25 individual requests after 10 warm-ups. Separate from batch phase. '+str(data[0]['device'])))
 dump('checks/timing_observations.csv',out1)
 rows=[]
 for k in ['Math_KD_merged','Math_OP_merged','EVADE_KD_merged','HM_KD_merged']:
  ds=k.split('_')[0];ref=ds+'_teacher'
  multi={'Math':'Math_stepwise','EVADE':'EVADE_old_25Probe'}.get(ds)
  for x in ([ref,multi] if multi else [ref]):
   r=next(r for r in v if r['name']==k)
   ratio=metrics[x]/metrics[k];reported=float(r['vs_history' if x==multi else 'vs_teacher'])
   rows.append(dict(student=k,comparison=x,reference_ms=metrics[x],student_ms=metrics[k],speedup=ratio,reported=reported,absolute_error=abs(ratio-reported),same_ids=True,same_profiling_run=x==ref,unit='ms/request',protocol='same session one-pass' if x==ref else 'cross-run measured, cost of different work; excludes caching throughput',checkpoint='historical SAIP_Unnorm seed42, not P21' if ds=='Math' else 'warmup6 SAIP_42, not Raw10/SAIP10 seen branch' if ds=='HM' else 'M_OffKD_SAIP_42'))
   print(k,x,ratio,reported)
 dump('checks/latency_ratios.csv',rows)
 d=[v for v in table(R5/'E31_cost.csv') if v['method'] in ('S2','S4','S5','S8')]
 ref=float(next(v['gpu_s'] for v in d if v['method']=='S4'))
 for v in d:v.update(H_L=v['H']+'/'+v['R'],reduction_pct=100*(1-float(v['gpu_s'])/ref),unit='GPU-s/Train trajectory',source=rel(R5/'E31_cost.csv'))
 dump('checks/cache_costs.csv',d)
if __name__=='__main__':profile()

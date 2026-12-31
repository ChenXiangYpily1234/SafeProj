"""Strict E2. Same teacher endpoints, same rank topology as S3, S4, S8 and P21.
Only unmatched continuous or mixed-budget controls. No Test metrics read.
"""
from targets import *
from datetime import datetime,timezone
def main():
 checkref();root=D/'stage_c/e2';root.mkdir(exist_ok=True)
 g={r['setting']:r for r in table(D/'gate_audit.csv')}
 ids=readids('PB','train')
 cells=[('PB512_512','M3','R8_Math512_ShrinkSAIP_DevRho','rounded target and 8 ranks'),
        ('PB512_512','M4','R8_Math512_ShrinkSAIP_Prox','inverted rounded direct target and clip, 8 ranks'),
        ('PB512_128','M3',M,'no matching continuous Direct'),
        ('PB512_128','M4','PB512128_Prox','training label mismatch L512 not L128'),
        ('PB512_128','M2','R7_P2_SAIP_512_128','valid historical target, 8 ranks change dropout stream from matching 6-rank Raw and Full')]
 tar=[dict(i=i,id=v) for i,v in enumerate(ids)]
 jobs=[];diag=[]
 for k,method,old,why in cells:
  s=SET[k];a,b,idx1,ar,pairs=train(k);assert ids==idx1
  assert all(i['mismatched_f32']==0 for i in ar)
  r=.5 if method=='M2' else float(g[k]['r_plain' if method=='M3' else 'r_prox'])
  w=a+r*(b-a);name='E2'+k+'_'+method
  for row,v in zip(tar,w,strict=True):row[name]=v
  for prev in ([old] if not method=='M2' else [old,'PB512128_Half']):
   if prev==M:continue
   vv=column(pbfile(prev),prev,ids)
   for alt in (['PB512_128','PB512_512'] if prev.startswith('PB512128') else [k]):
    x,y=train(alt)[:2];expected=x+r*(y-x)
    diff=abs(vv-expected)
    diag.append(dict(setting=k,method=method,archived_column=prev,source=rel(pbfile(prev)),source_sha=digest(pbfile(prev)),hypothesized_projection=alt,rho=r,rank_count=8,n_train=len(ids),mae=np.mean(diff),max_abs=max(diff),different_fp32=int(np.sum(expected.astype('f')!=vv.astype('f'))),vector_match_fp32=vhash(expected,'<f4')==vhash(vv,'<f4'),archived_hash_fp32=vhash(vv,'<f4'),expected_hash_fp32=vhash(expected,'<f4'),reason=why))
  for seed in SEEDS:
   ref=R5/f'formal/KD_S3_{seed}/full';details=read(ref/'summary.json')
   jobs.append(dict(experiment='E2',setting=k,teacher=s.teacher,student=s.student,H=s.H,L=s.L,T=s.T,alpha=s.alpha,method=name,policy=method,rho=r,seed=seed,train_order=details['order'],train_ids=ihash(ids),train_cache=tag_hash(pairs),target_f64=vhash(w),target_f32=vhash(w,'<f4'),entry='training/saip6/kd.py',gpus=6,planned_steps=248,protocol='R5/R6 K0 64x128 0.05 BF16/FP32 AdamW 5e-5 global64 10-warmup, min Dev Brier 62/124/186/248',action=why,status='NOT_RUN',source=rel(root/'formal'/('KD_'+name+'_'+str(seed))/'full'),estimate_train_gpu_h=details['gpu_h'],estimate_test_gpu_h=float(read(ref/'step124/dev.json')['elapsed'])*6.8/600))
 assert len(set(v['target_f32'] for v in jobs))==len(cells)
 if (root/'targets_paired.csv').exists():
  assert read(root/'manifest.json')['target_hash']==digest(root/'targets_paired.csv')
  for r in jobs:assert vhash(column(root/'targets_paired.csv',r['method'],ids))==r['target_f64']
 else:
  dump('stage_c/e2/targets_paired.csv',tar)
  dump('stage_c/e2/planned.csv',jobs)
  dumpjson('stage_c/e2/manifest.json',dict(utc=str(datetime.now(timezone.utc)),target_hash=digest(root/'targets_paired.csv'),jobs_hash=digest(root/'planned.csv'),reference=digest(D/'registration.sha256'),no_teacher_inference=True))
 dump('checks/pb_continuous_source.csv',diag)
 print('Planned math E2',len(jobs),'train+PB GPUh estimate',sum(r['estimate_train_gpu_h']+r['estimate_test_gpu_h'] for r in jobs))
 for v in diag:print(v['archived_column'],v['hypothesized_projection'],v['different_fp32'],v['max_abs'])
if __name__=='__main__':main()

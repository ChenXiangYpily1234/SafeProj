"""Resolve the T21 single-channel discrepancy for exactly the two affected IV pairs.
Only the effective training labels are derived. No inference on the teachers.
"""
from targets import *
from datetime import datetime,timezone
import random
PAIRS=('InternVL25','InternVL3_14B')
base=D/'stage_c/e7_iv'
entry=Path('training/evade_cross_model/ivrun_ablation.py')
def fulltrace(cp):
 # Some logs also retain an earlier two-step smoke; keep its location and use the final complete run.
 logs=lines(cp/'log.jsonl');start=max(i for i,r in enumerate(logs) if r['step']==1)
 tail=logs[start:]
 assert len(tail)==262 and sum(v['rows'] for v in tail)==7332
 assert all(i+1==r['step'] for i,r in enumerate(tail))
 return tail,start
def freeze():
 checkref();plan=[];diag=[];files={};reg=[]
 gate={r['setting']:r for r in table(D/'gate_audit.csv')}
 for pair in PAIRS:
  k='EVADE_'+pair;d=R/'evade_cross_model'/pair
  cfg=SET[k];assert cfg.T==4 and cfg.alpha==.75
  a,b,ids,ar,files0=train(k)
  assert ar[0]['mismatched_f32']==0 and ar[2]['mismatched_f32']>0
  q=a+(b-a);assert vhash(q,'<f4')==vhash(b,'<f4')
  old=read(d/'train_targets.json')
  assert all(a[i]==old[j][0] for i,j in enumerate(ids))
  new={v:[float(a[j]),float(q[j])] for j,v in enumerate(ids)}
  dest=out(base/pair/'training_labels.json')
  if not dest.exists():dumpjson(dest,new)
  else:assert read(dest)==new
  files[rel(dest)]=digest(dest)
  extra=[(f'array_{j}',[old[v][j] for v in ids]) for j in range(4)]+[(p.name,[w[t] for t in ids]) for p in sorted((d/'grid_targets').glob('T*.json')) for w in [read(p)]]
  for name,x in extra:
   diff=np.abs(q-x)
   n=int(np.sum(q.astype('f')!=np.array(x,'f')))
   assert n>0
   diag.append(dict(setting=k,file_or_column=name,N=len(diff),mean_abs_difference=np.mean(diff),max_abs_difference=np.max(diff),mismatched_f32_vs_full=n))
  models=list(read(d/'phase0.json').values());prompts=d/'choices.json'
  for seed in SEEDS:
   orig=d/f'multiseed_ablation/RawKD_{seed}/full/epoch1'
   trace,prefix=fulltrace(orig)
   order=ids.copy();random.Random(seed).shuffle(order)
   prev=read(orig/'summary.json')
   assert (prev['batch_per_rank'],prev['world_size'],prev['target_index'],prev['rows'])==(4,7,0,7332)
   for pol in ('RawKD','FullSAIP'):
    name=pol+'_'+str(seed);raw=pol=='RawKD';w=a if raw else q
    plan.append(dict(experiment='E7',setting=k,method=name,seed=seed,policy='M0' if raw else 'M1',rho=0. if raw else 1.,gate=gate[k]['C'],teacher=cfg.teacher,student=cfg.student,model_source=rel(d/'phase0.json'),student_folder=models[1]['path'],choice_ids=str(read(prompts)['ids']),teacher_cache_hash=tag_hash(files0),alpha=cfg.alpha,T=cfg.T,rubric=cfg.rubric,entry=rel(entry),entry_sha=digest(entry),gpus=7,planned_steps=262,protocol='7 ranks, batch 28, AdamW 5e-5, rank64 alpha128, bf16, one epoch, no early stop, fixed final checkpoint',train_ids=ihash(ids),train_order=ihash(order),target_f64=vhash(w),target_f32=vhash(w,'<f4'),source=rel(orig) if raw else M,old_adapter_sha=digest(orig/'adapter_model.safetensors') if raw else N,prior_trace_prefix=prefix if raw else N,action='reuse if two-step Raw trace and archived Dev outputs match' if raw else 'true OR24 Full. T21 used an unprojected channel',estimate_train_gpu_h=prev['seconds']*7/3600,status='NOT_RUN'))
   reg.append(dict(pair=pair,seed=seed,method='RawKD',source=rel(orig),dev=rel(orig.parents[1]/'dev/1/dev_predictions.jsonl'),sha=digest(orig/'adapter_model.safetensors')))
 for p in [entry,Path('training/hateful_memes/internvl/backend.py'),R/'evade_opcd_inference_2048/prompts/policy_library.txt',EV/'manifest.json']+[R/'evade_cross_model'/pair/file for pair in PAIRS for file in ['phase0.json','choices.json']]:
  files[rel(p)]=digest(p)
 if not (base/'manifest.json').exists():
  dump(base/'planned.csv',plan);dump('checks/iv_label_eligibility.csv',diag)
  dumpjson(base/'raw_checkpoints.json',reg)
  files[rel(base/'planned.csv')]=digest(base/'planned.csv')
  files[rel(base/'raw_checkpoints.json')]=digest(base/'raw_checkpoints.json')
  dumpjson(base/'manifest.json',dict(utc=str(datetime.now(timezone.utc)),inputs=files,settings=PAIRS,scope='E7 exploratory repair, historical T21 Dev known. E4 screening and E6 families unchanged. No independent hold-out claim.',hypothesis='For the two T21 EVADE InternVL pairs with a single unprojected training column, evaluate actual OR24 endpoints. Both accepted and rejected configurations included. No search. Test Brier primary, AUROC secondary. Report Dev separately, no deletion.',runtime='Use exact archived 7-worker script. Inspect all original Raw checkpoints on Dev before Test. Only repeat Raw when Dev logits or initial training numerical trace cannot be reproduced. Retain original checks. One epoch, no Test selection.',cost='3+3 Full. Up to 6 protocol repairs to Raw, only if mismatch. Additional E7, no teacher generation. One job at a time 7 GPUs.'))
 check()
 print('E7 IV repair',len(plan),'slots. Max GPU hours training',sum(v['estimate_train_gpu_h'] for v in plan))
def check():
 for p,h in read(base/'manifest.json')['inputs'].items():assert digest(p)==h,p
if __name__=='__main__':freeze()

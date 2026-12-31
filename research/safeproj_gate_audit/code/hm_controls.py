"""Additional HM runtime controls. Match the existing continuous arms without re-selecting their rho.
Archive controls are used directly only if the actual two-update trace matches exactly.
"""
from common import *
from datetime import datetime,timezone
base=D/'stage_c/continuous/hm_controls'
prev=D/'stage_c/e2_hm_no_cudnn'
registry=D/'stage_c/locks/hm_controls.json'
selection=registry.with_name('hm_controls_dev.json')
arms={'Raw':('Raw10',0.),'Half':('R8_HM_ShrinkSAIP_050',.5),'Full':('SAIP10',1.)}
def freeze(f,obj):
 if f.exists():assert read(f)==obj,f
 else:dumpjson(f,obj)
def locked():
 v=read(base/'registered.json')
 for f,h in v['files'].items():assert digest(f)==h,f
 m=read(base/'manifest.json')
 assert digest(base/'targets.json')==m['target_hash'] and digest(base/'planned.csv')==m['plan_hash']
 return v
def plan():
 from targets import train
 checkref()
 if (base/'registered.json').exists():return locked()
 assert not (D/'stage_c/locks/hm_continuous.json').exists()
 assert not read(prev/'match_41.json')['matched_first_two']
 ids0=table(D/'checks/observation_training_identity.csv');idx0={r['uid']:r for r in ids0}
 vec={};planrows=[]
 a,b,ids,_,pairs=train('HM_Qwen3')
 orig=table(prev/'planned.csv');cached=orig[0]['train_cache']
 assert orig[0]['train_ids']==ihash(ids)
 s=read(prev/'HMBF_M3_41/full/summary.json');assert s['updates']==399
 fset=[Path(__file__),D/'code/train_hm_controls.py',D/'code/run_hm_controls.sh',D/'code/train_hm.py',
       D/'code/hm_sdpa.py',D/'code/targets.py',D/'code/hm_eval.py',D/'code/run_hm_extra.sh',D/'code/bootstrap.py',
       prev/'environment.json',prev/'planned.csv',prev/'binding.json',prev/'match_41.json',D/'stage_c/continuous/weights_lock.json',
       R8/'hm/train.py',R/'acl_supplement_e01_e11/hm/train.py',Path('training/hm_saip_opcd/train_three.py'),Path('training/hm_saip_opcd/protocol.py')]
 for label,(col,rho) in arms.items():
  name='KHM'+label
  q=a+rho*(b-a);vec[name]=dict(zip(ids,q.tolist(),strict=True))
  for seed in SEEDS:
   ref=idx0[f'HMrescored__{col}_{seed}'];cp=Path(ref['checkpoint_path']);archive=cp.parent
   refp=Path(ref['target_source']);assert ref['target_column']==col
   d=read(refp)[col];u=np.array([d[k] for k in ids])
   assert len(d)==len(ids)==8500 and max(abs(q-u))<2e-14
   assert vhash(u,'<f4')==vhash(q,'<f4')==ref['target_vector_hash']
   sm=read(archive/'summary.json');lt=lines(archive/'log.jsonl')
   assert len(lt)==sm['updates']==399 and sm['prompt']==s['prompt']
   p=next(r for r in orig if r['method']==f'HMBF_M3_{seed}')
   assert '|'.join(sm['order'])==p['train_order']
   assert digest(cp/'adapter_model.safetensors')==ref['adapter_sha256']
   fset.extend([refp,archive/'summary.json',archive/'log.jsonl'])
   planrows.append(dict(experiment='E2 HM runtime control',setting='HM_Qwen3',method=name,policy=label,seed=seed,rho=rho,
       train_ids=ihash(ids),train_cache=cached,target_f64=vhash(q),target_f32=vhash(q,'<f4'),train_order=p['train_order'],
       entry=rel(R8/'hm/train.py'),gpus=8,planned_steps=399,protocol=p['protocol']+', no_cudnn 4.57.3 paired',
       archive_uid=ref['uid'],archive_cp=rel(cp),archive_sha=ref['adapter_sha256'],archive_dir=rel(archive),
       old_targets=rel(refp),old_column=col,max_abs_vs_archive=max(abs(q-u)),mismatched_f32=int(np.sum(q.astype('f')!=u.astype('f'))),
       action='Train if and only if two initial archived updates differ. Reuse on exact equality.',status='NOT_RUN',estimate_train_gpu_h=s['gpu_h']))
 assert len({vhash(list(w.values()),'<f4') for w in vec.values()})==3
 dumpjson(base/'targets.json',vec);dump(base/'planned.csv',planrows)
 freeze(base/'manifest.json',dict(target_hash=digest(base/'targets.json'),plan_hash=digest(base/'planned.csv')))
 fset.extend([base/'targets.json',base/'planned.csv',base/'manifest.json'])
 obj=dict(utc=datetime.now(timezone.utc).isoformat(),
  evidence='After observing archive scores and a different M3 trace with the same FP32-cast target. Before any new HM continuous Test scoring. All endpoints retained regardless of outcome.',
  test='Exploratory, historical cohorts. No refitting of rho or reuse of the exploratory results to tune the gate. Does not overwrite the predeclared primary analysis.',
  rule='Use archived student if both initial step records match exactly on loss, gradient norm, learning rate, high and low proportions and step for the same targets and batch order. Otherwise train that target on the same kernel as M3/M4, CT, CS. Same warmup and selection. Compare 7 arms and archived controls on seen and unseen. Brier primary, AUROC secondary. Three seeds, stratified content cluster bootstrap (10000), descriptive intervals only.',
  controls=list(arms),continuous=['direct','prox','teacher_tail','student_tail'],seeds=list(SEEDS),max_new=9,
  budget_train_gpu_h=sum(r['estimate_train_gpu_h'] for r in planrows),reference='first complete no_cudnn run. Estimate excludes smoke, evaluation and synchronization outside training.',
  files={rel(f):digest(f) for f in sorted(set(fset))})
 freeze(base/'registered.json',obj);locked()
 print(obj['utc'],len(planrows),obj['budget_train_gpu_h'],digest(base/'registered.json'))
def select():
 from samples import yget,vision,parts,roc_auc_score,calibration
 locked()
 env=read(base/'environment.json')
 for p in [prev,D/'stage_c/continuous/hm']:
  other=read(p/'environment.json')
  assert {k:v for k,v in env.items() if k!='launcher'}=={k:v for k,v in other.items() if k!='launcher'}
 reg={};chosen={};rows=[];checks=[];y=yget('HM','dev')
 for r in table(base/'planned.csv'):
  name=r['method']+'_'+r['seed'];folder=base/name
  match=read(base/f'match_{name}.json')
  old=Path(r['archive_dir']);smoke=lines(folder/'smoke/log.jsonl')
  reuse=lines(old/'log.jsonl')[:2]==smoke
  assert reuse==match['matched_first_two'] and reuse!=match['train']
  use=old if reuse else folder/'full'
  init=read(folder/'smoke/initial.json')['sha'];ref=prev/('HMBF_M4_'+r['seed'])/'full'
  assert init==read(ref/'initial.json')['sha']
  if reuse:assert not (folder/'full').exists()
  else:assert init==read(use/'initial.json')['sha']
  sm=read(use/'summary.json');logs=lines(use/'log.jsonl')
  assert sm['updates']==len(logs)==399 and logs[:2]==smoke and r['train_order']=='|'.join(sm['order'])
  assert [i['lr'] for i in logs]==[i['lr'] for i in lines(ref/'log.jsonl')]
  checks.append(dict(name=name,archive=r['archive_uid'],rho=r['rho'],seed=r['seed'],target_f32=r['target_f32'],initial_sha=init,matched=reuse,action='REUSED' if reuse else 'TRAINED',
                     **{f'{src}_{key}{t+1}':record[t][key] for src,record in [('archive',match['archived']),('current',smoke)] for t in range(2) for key in ('loss','norm','high','low','lr')}))
  entries=[]
  for j in [1,2,3]:
   cp=use/f'epoch{j}';z,mt=vision('HM','dev',parts(cp,'dev'))
   assert mt['labels_embedded']==500
   entries.append(dict(name=name,policy=r['policy'],seed=int(r['seed']),rho=r['rho'],epoch=j,cp=rel(cp),auc=roc_auc_score(y,z),brier=meanrisk(expit(z),y),logit_f32_hash=vhash(z,'<f4'),training='REUSED' if reuse else 'TRAINED',adapter_sha256=digest(cp/'adapter_model.safetensors'),orders=r['train_order'],init=init,uid=r['archive_uid'] if reuse else 'HMkernel__'+name,archive_uid=r['archive_uid'],**calibration(y,z)))
  best=max(entries,key=lambda v:v['auc'])
  for e in entries:e['selected']=e is best
  rows.extend(entries);chosen[name]=best
  if reuse:assert best['cp']==r['archive_cp'] and best['adapter_sha256']==r['archive_sha']
  else:reg[name]=dict(adapter=best['cp'],sha256=best['adapter_sha256'])
  print(name,best['epoch'],best['training'])
 assert len(chosen)==9 and len(rows)==27
 dump('checks/hm_kernel_checkpoint_selection.csv',rows);dump('checks/hm_kernel_updates.csv',checks)
 freeze(registry,reg);freeze(selection,chosen)
 p=base/'selection.json'
 meta=dict(registration=digest(base/'registered.json'),registry=digest(registry),records=digest(selection),epochs=digest(D/'checks/hm_kernel_checkpoint_selection.csv'),checks=digest(D/'checks/hm_kernel_updates.csv'))
 if not p.exists():freeze(p,dict(utc=datetime.now(timezone.utc).isoformat(),**meta))
 t=read(p);t.pop('utc');assert t==meta
def results():
 from samples import collect,same,Source
 locked()
 lock=read(base/'selection.json')
 assert digest(registry)==lock['registry'] and digest(selection)==lock['records']
 obs=[]
 for name,j in read(selection).items():
  if j['training']=='REUSED':continue
  cp=Path(j['cp']);b=D/'stage_c/hm_eval'/name
  assert j['adapter_sha256']==digest(cp/'adapter_model.safetensors')
  for shard in range(8):
   m=read(b/f'check_{shard}.json')
   assert m['checkpoint_sha256']==j['adapter_sha256'] and Path(m['source']).resolve()==cp.resolve()
   for sp in ['dev','test','unseen']:assert m[sp]['output_sha256']==digest(b/f'{sp}_{shard}.jsonl')
  obs.append(Source('HMkernel','HM',name,cp,same(b,['dev','test','unseen']),origin='TRAINED',note='E2 supplementary controls, no_cudnn matched training, common evaluation and max Dev AUROC'))
 if obs:collect(obs,'hm_kernel')
 print('new controls',len(obs))
if __name__=='__main__':dict(plan=plan,select=select,results=results,check=locked)[sys.argv[1]]()

"""Read the exact runs for Figure 4a-b. Preserve K=4 and their different verdict semantics.
Never substitute these historical students for a Direct-KD arm.
"""
from student_lineage import *
from gates import project,scalar
from sklearn.metrics import roc_auc_score
from stability import experiment,weights,FRACTIONS
HM_OP=R/'hm_3epoch_3seed_testseen'
EV_OP=R/'evade_reviewer_supplements/task1_fp32_reeval'
PB_OP=R/'math_prm800k_track_c_qwen3_4b'
C=R/'math_prm800k_3routes_eval/C_cache'
ENTRIES={x['sha256']:x['path'] for x in table(D/'checks/source_catalog.csv') if x['path'].endswith('.py') and not x['path'].startswith('backup_before')}
BIND={'HM':('M01','M06'),'EVADE':('Vanilla','F02'),'PB':('OP_Vanilla','OP_SAIP_Unnorm')}
PAPER={'HM':((70.07,.346),(75.68,.217)),'EVADE':((59.01,.310),(62.04,.227)),'PB':((89.19,.144),(89.57,.132))}
def pathhash(path,expect):
 assert digest(path)==expect,(path,expect)
 return expect
def get_pb(sp):
 p=C/sp/'scores.jsonl'
 w=read(PB_OP/'track_c_waiver.json')
 assert w['passed'] and w['cache'][sp]['sha256']==digest(p)
 rows=lines(p);ids=readids('PB',sp);assert [x['id'] for x in rows]==ids
 z=np.array([r['overall'] for r in rows])
 xx=np.full((len(z),max(len(r['steps']) for r in rows)),np.inf)
 for i,r in enumerate(rows):xx[i,:len(r['steps'])]=r['steps']
 return project(z,xx,.75,3,'AND')
def pb_archive():
 a,b=get_pb('dev');y=yget('PB','dev')
 t=scalar(a,b,y)
 dump('checks/opcd_track_c_gate.csv',[dict(setting='archive_TrackC_128_128',route='OPCD K=4, exploratory. Not an E4 candidate',cache=rel(C/'dev/scores.jsonl'),sha256=digest(C/'dev/scores.jsonl'),**t)])
 s=[];m=[]
 for f in FRACTIONS:
  rec,mx,e=experiment('legacy_TrackC_128_128','PB',a,b,y,weights('PB','dev',f),f,'group','K=4 historical cache, post hoc only')
  s.append(rec);m+=mx
 dump('checks/opcd_track_c_stability.csv',s)
 dump('checks/opcd_track_c_transition.csv',m)
 wa=read(PB_OP/'track_c_waiver.json')
 assert digest(C.parent/'code/c_cache.py') in json.dumps(wa)
 assert 'LIMIT=128' in (C.parent/'code/c_cache.py').read_text()
 src=PB_OP/'shared/projections_c.jsonl';raw=C/'train/scores.jsonl'
 v=lines(src);assert [x['id'] for x in v]==ids0('PB')
 both=get_pb('train');info={}
 for n,j in enumerate(['raw','U']):
  q=expit(np.array([row[j] for row in v])/3.)
  assert abs(q-both[n]).max()<1e-13
  info[n]=(q,src,raw,sha(json.dumps([digest(src),digest(raw),3,'C'],separators=(',',':')).encode()))
 return info
def indexvalues(ds,sp,p):
 rows=lines(p);ids=readids(ds,sp);y=yget(ds,sp)
 rows=ordered(rows,ids,'id' if ds=='PB' else 'image_id')
 if 'label' in rows[0]:assert np.array_equal([int(v['label']) for v in rows],y)
 z=np.array([float(v['logit_fp32']) for v in rows]);q=expit(z)
 assert np.max(abs(q-[v['prob'] for v in rows]))<1e-7
 return z
def load(ds,arm,seed,tier,info):
 key=arm+'_'+str(seed);alpha=(.85 if ds=='HM' else .75) if tier else N
 method='Full SAIP verdict' if tier else 'Vanilla'
 teacher,student=('Qwen3-8B','Qwen3-4B') if ds=='PB' else ('Qwen3-VL-8B-Instruct','Qwen3-VL-2B-Instruct')
 target=N;tv=None;cache=N;src=M;tmp=3 if ds=='PB' else 4;policy='final step';step=58;cp_sha=M
 train_dtype='BF16 backbone, FP32 decision'
 if ds=='HM':
  pin=read(HM_OP/'frozen_hm_3seed_dev_thresholds.json')[key]
  cp=Path(pin['adapter']);cfg=cp.parent/'train_config.json'
  cp_sha=pathhash(cp/'adapter_model.safetensors',pin['weights_sha256'])
  r=read(cfg)
  assert r['rollouts']==4 and r['seed']==seed and r['method']==arm and r['decision_temperature']==4 and r['evidence_loss']=='token_rkl'
  assert r['decision_loss']==('binary_fkl' if tier else 'raw_overall_binary_fkl')
  pdev=cp/'dev_predictions.jsonl';ptest=HM_OP/'blind'/key/'test_predictions.jsonl'
  src=ENTRIES.get(r['signature']['trainer_sha256'],M)
  if tier:
   assert r['alpha']==alpha
   target=R/'hm_singlep_opcd/targets.json';pathhash(target,r['signature']['targets_sha256'])
   tv=jsoncol(target,'M06',ids0(ds));cache=G['HM_Qwen3']['train_cache_sha256']
  step=pin['epoch']*133;policy='max Dev seen AUROC'
  desc='token reverse KL + '+('fixed Single P /4, binary FKL' if tier else 'rollout-conditioned teacher verdict /4, binary FKL')
  rubric='SINGLE'
 elif ds=='EVADE':
  cp=Path(read(EV_OP/'inventory.json')['available'][key]);cfg=cp/'train_config.json'
  assert (cp/'adapter_model.safetensors').is_file()
  r=read(cfg)
  assert r['rollouts']==4 and r['seed']==seed and r['updates']==58
  pdev=EV_OP/key/'dev_predictions.jsonl';ptest=EV_OP/key/'test_predictions.jsonl'
  src='training/evade_high_batch/train.py'
  if tier:
   assert r['saip_variant']==arm and r['offline_target']=='E07' and r['witness_alpha']==alpha and r['rule_temperature']==tmp and r['decision']=='fkl'
   target=R/'evade_ablation_seed42/E07/rule_cache.json'
   cache=pathhash(target,r['offline_rule_cache_sha256'])
   tv=expit(jsoncol(target,'logits',ids0(ds))/4)
  else:
   assert r['decision']=='vanilla' and not r.get('offline_rule_cache_sha256')
   tmp=N
  desc='rollout evidence + '+('fixed OR24 E07 /4 binary FKL' if tier else 'online Vanilla verdict loss')
  rubric='OR24'
 else:
  pin=read(BL.parent/'opcd_pins.json')[key];cp=Path(pin['folder']);cfg=cp.parent/'train_config.json'
  cp_sha=pathhash(cp/'adapter_model.safetensors',pin['adapter_sha'])
  pdev=cp/'dev/ordered.jsonl';pathhash(pdev,pin['scores_sha'])
  ptest=BL/key/'scores.f32';pathhash(ptest,read(ptest.parent/'metrics.json')['sha'])
  src=str(PB_OP/'code/train_math_c.py')
  r=read(cfg)
  assert r['repeats']==4 and r['loss']=='OPCD' and r['seed']==seed and r['temperature']==3 and r['method']==('U' if tier else 'R')
  assert r['alpha']==(.75 if tier else None)
  tv,target,raw,sig=info[tier]
  assert sig==r['signature']['targets']
  cache=h(raw)
  if h(Path(src))!=r['signature']['script']:src=ENTRIES.get(r['signature']['script'],M)
  step=pin['step'];policy='min Dev Brier with early tie'
  desc='Track C 128/128 evidence reverse KL + cached '+('unnormalized AND' if tier else 'Raw')+' verdict /3 binary FKL'
  rubric='AND'
 e=dict(uid='OPCD_'+ds+'__'+key,dataset=ds,setting=ds+'_OPCD',route='OPCD',K=4,seed=seed,method=method,arm=arm,record_type='K4 historical student',experiment_status='REUSED',evidence='verified Test predictions and K=4 training configuration',eligible_scope='Figure 4ab only, excluded from Direct-KD',historical_exposure='historical test',test_used_for_tuning=M,objective_definition=desc,loss=desc,cache_version='Track C' if ds=='PB' else ('fixed verdict cache' if tier else 'online only'),teacher_cache_hash=cache,target_source=str(target),target_file_sha256=h(target) if target!=N else N,train_index=rel(D/indexpath(ds,'train')),training_id_hash=ihash(ids0(ds)),training_dtype=train_dtype,train_root=rel(anchor(cp)),checkpoint_path=rel(cp),checkpoint_policy=policy,chosen_step=step,adapter_path=rel(cp/'adapter_model.safetensors'),adapter_sha256=cp_sha,temperature=tmp,T=tmp,H=128 if ds=='PB' else N,L=128 if ds=='PB' and tier else N,alpha=alpha,rho=tier if tier or ds=='PB' else N,rubric=rubric if tier else N,entry=src,entry_sha256=h(Path(src)) if src!=M else M,configuration_sha256=h(cfg),run_record=rel(cfg),target_vector_hash=vhash(tv) if tv is not None else N,target_hash_scope='verdict probabilities, float64 before casting. No evidence rollouts in hash' if tv is not None else 'conditional online, no fixed vector',world_size=r.get('gpu_count',8 if ds=='PB' else M),training_steps=r['updates'],LoRA_rank=r['lora_rank'],LoRA_alpha=r['lora_alpha'],LoRA_dropout=r['lora_dropout'],learning_rate=r['learning_rate'],warmup_updates=r.get('warmup_updates',r.get('warmup',M)),batch_size=r['global_batch'],scheduler=r.get('scheduler',M),optimizer=r.get('optimizer',M),**{'lambda':N})
 setmodel(e,'teacher',teacher);setmodel(e,'student',student)
 if tv is not None:
  k={'HM':'HM_Qwen3','EVADE':'EVADE_Qwen3','PB':'PB128_128'}[ds]
  ref=stored(tier_mapping(k)[tier*2],ids0(ds))
  e['K0_verdict_mismatch_1e12']=int((abs(tv-ref)>1e-12).sum());e['K0_verdict_max_error']=abs(tv-ref).max()
 for sp,p in [('dev',pdev),('test',ptest)]:
  y=yget(ds,sp);ids=readids(ds,sp)
  if ds=='PB' and sp=='test':
   z=np.fromfile(p,dtype='<f4').astype(float);assert len(z)==7400;z=z[:len(y)]
   assert ids==[str(x['id']) for x in lines(BL/'inputs.jsonl')[:3400]]
  else:z=indexvalues(ds,sp,p)
  yield dict(**e,split=sp,n=len(y),sample_hash=ihash(ids),labels_hash=vhash(y,'u1'),prediction_path=rel(p),prediction_bundle_hash=h(p),logit_hash_f32=vhash(z,'<f4'),evaluation_protocol='archived uncalibrated, FP32 logit, AUROC midrank',Brier=meanrisk(expit(z),y),AUROC=roc_auc_score(y,z))
def main():
 checkref()
 info=pb_archive();obs=[];summ=[]
 for ds,arms in BIND.items():
  for i,arm in enumerate(arms):
   recs=[v for seed in SEEDS for v in load(ds,arm,seed,i,info)]
   obs+=recs
   t=[v for v in recs if v['split']=='test']
   a,b=[np.mean([v[k] for v in t]) for k in ('AUROC','Brier')]
   ra,rb=PAPER[ds][i];ok=abs(a*100-ra)<.005 and abs(b-rb)<.0005
   s=dict(dataset=ds,arm=arm,K=4,seed_count=len(t),AUROC=a,Brier=b,Fig4_AUROC_pct=ra,Fig4_Brier=rb,rounding_match=ok,verdict_mismatch_K0=t[0].get('K0_verdict_mismatch_1e12',N),source=t[0]['cache_version'])
   print(s,flush=True);summ.append(s)
 dump('checks/opcd_bound.csv',obs)
 dump('checks/opcd_fig4.csv',summ)
if __name__=='__main__':main()

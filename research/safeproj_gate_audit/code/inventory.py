"""Run and evaluation census. Keep formula, source, training, evaluation and
selection identities separate. Unresolved CP roots are not experimental results.
"""
from student_lineage import *
from datetime import datetime,timezone
import random
FRONT='record_type uid run_id dataset split setting method seed route K experiment_status evidence eligible_scope teacher_model teacher_revision student_model student_revision H L T temperature alpha lambda rho rubric cache_version teacher_cache_hash objective_definition objective_hash target_vector_hash target_hash_scope training_dtype optimizer learning_rate LoRA_rank LoRA_alpha LoRA_dropout batch_size training_steps warmup_updates world_size scheduler train_order train_index training_id_hash sample_id_index problem_id_index content_group_index test_used_for_tuning historical_exposure checkpoint_policy chosen_step checkpoint_path prediction_path evaluation_protocol entry entry_sha256 target_source target_file_sha256'.split()
MAPPING={'seed':'seed','T':'T temperature decision_temperature','alpha':'alpha','rho':'rho','lambda':'lambda','optimizer':'optimizer','LoRA_rank':'lora_rank r','LoRA_alpha':'lora_alpha','LoRA_dropout':'lora_dropout','batch_size':'global_batch batch batch_size','training_steps':'updates steps training_steps','world_size':'world_size gpu_count','learning_rate':'learning_rate lr','warmup_updates':'warmup_updates warmup_steps warmup','scheduler':'scheduler','weight_decay':'weight_decay','training_dtype':'training_dtype dtype','train_order':'order order_hash','K':'rollouts K','teacher_model':'teacher teacher_path teacher_model','student_model':'student student_path student_model base_model_name_or_path','method':'method name','dataset':'dataset','split':'split','objective_definition':'target_definition objective decision_loss','chosen_step':'best_step','checkpoint_policy':'checkpoint_selection','teacher_revision':'teacher_revision','student_revision':'student_revision'}
def pack(row,ds,sp):
 if ds in ('HM','EVADE','PB') and sp not in [M,N]:
  p=rel(D/indexpath(ds,sp));assert Path(p).is_file()
  row.update(sample_id_index=p,problem_id_index=p if ds=='PB' else N,content_group_index=p if ds!='PB' else N,problem_id_or_content_group_index=p)
def objective(e):
 if e.get('objective_definition',M)==M:return M
 if e['objective_definition']==N:return N
 keys=['route','K','loss','objective_definition','T','alpha','rho','rubric','target_vector_hash','target_input_hash_f64','target_column','entry_sha256']
 return sha(json.dumps({k:str(e.get(k,M)) for k in keys},sort_keys=True,ensure_ascii=False).encode())
def run_key(root):return sha(('run\n'+str(root)).encode())[:20]
def observations_core():
 db=recs();used=set();rows=[];extra=[]
 for (uid,split),v in db.items():
  if split!='dev':continue
  cp=Path(v['checkpoint']);fam=v['family']
  arm=v['name'].rsplit('_',1)[0] if v['seed']!=N else v['name']
  row=dict(uid=uid,family=fam,name=v['name'],dataset=v['dataset'],seed=v['seed'],experiment_status=v['origin'],evidence='ID + label alignment and logit hash, protocol bound separately',eligible_scope='fixed students, listed scope only',record_type='aligned student',checkpoint_path=rel(cp),historical_exposure='previously inspected evaluation population, independence unverified',test_used_for_tuning=M,**{'lambda':N})
  bind(row,cp,arm)
  if fam in ('HM35pair','T21Qwen35','T21RawHM35'):
   row.update(seed_role='order seed 41/42/43, Torch and Python global seeds fixed to 42 in qrun_ablation.py')
  if fam.startswith(('T21','R8EVInternVL3','R8EVQwen25VL')) and row.get('train_order',M)==M:
   order=ids0(v['dataset']).copy();random.Random(int(v['seed'])).shuffle(order)
   row.update(train_order=ihash(order),order_provenance='replayed 1-epoch ID order from entry + seed, not an archived digest')
  elif row.get('train_order',M) not in (M,N):
   row['order_provenance']='archived training log or summary' if not fam.startswith('AuditInternVL') else 'seed replay and launch assertion'
  if row['checkpoint_path']==N:
   root=uid;row.update(record_type='reference predictions',eligible_scope='reference only',test_used_for_tuning=N)
  else:
   assert cp.is_dir(),(uid,cp)
   root=rel(anchor(cp));used.add(root)
   weight=next((p for p in (cp/'adapter_model.safetensors',cp/'adapter.safetensors') if p.is_file()),None)
   row['adapter_path']=rel(weight) if weight else M
   if weight is None:row['checkpoint_path']=M
   else:row['adapter_bytes']=weight.stat().st_size
   if Path(root).is_relative_to(D.relative_to(ROOT)):
    row['test_used_for_tuning']='no for new run selection, historical design exposure unresolved'
  row.update(run_id=run_key(root),train_root=root)
  if fam=='AX' or (arm=='SAIP_W50' and fam.startswith('T21')):row.update(eligible_scope='archived diagnostic only, excluded from main comparison')
  if fam=='T21RawHM35':row.update(eligible_scope='retrospective selected Raw only, no matched Full trained')
  elif fam.startswith('T21Ref'):row.update(eligible_scope='re-scored original Raw reference only, retrospective, different initialization or numerical path')
  elif fam.startswith('T21'):row.update(eligible_scope='historical Dev only; verify true training column')
  if fam=='PB' and arm.startswith('R7_P2_'):row.update(eligible_scope='8-worker historical half control only')
  if arm.startswith('R8_Math512_ShrinkSAIP_DevRho'):row.update(eligible_scope='8 workers, rounded weight, diagnostic only')
  if fam=='HMrescored':row.update(eligible_scope='BF16 runtime sensitivity and matched warmup10 seen/unseen')
  if fam=='AuditPB' and arm.startswith('LS'):row.update(eligible_scope='E4 registered conditional comparison, historical cohort')
  if fam.startswith('AuditInternVL'):row.update(eligible_scope='E7 repair, retrospective')
  if arm in ('Raw','SAIP') and fam=='primaryHM':row.update(eligible_scope='warmup6; legacy unseen, not warmup10 comparison')
  if row.get('objective_definition') not in (None,N):
   if row.get('entry') not in (N,M,None):assert Path(row['entry']).is_file()
   assert row.get('target_vector_hash',M)!=M,uid
   row['objective_hash']=objective(row)
  if row.get('runner') not in (N,M,None):row['runner_sha256']=h(Path(row['runner']))
  for sp in ('dev','test','unseen','math391'):
   if (uid,sp) not in db:continue
   o=db[uid,sp];a=dict(row,split=sp)
   pack(a,o['dataset'],sp)
   assert a['sample_id_index']==o['index']
   assert o['checkpoint']==v['checkpoint']
   a.update(prediction_path=o['source_path'],prediction_bundle_hash=o['source_hash'],aligned_npz=rel(D/o['lookup']),logit_hash_f32=o['logit_f32_hash'],sample_hash=o['id_hash'],labels_hash=o['label_hash'],n=o['n'],evaluation_protocol='unscaled logits -> sigmoid; AUROC with midranks; macro F1@Dev; raw ECE15; Platt NLL on original Dev',evaluation_note=o['protocol_note'],label_embedded=o['labels_embedded'],dev_threshold=o['threshold'],platt_a=o['platt_a'],platt_b=o['platt_b'])
   if sp=='math391':a['evaluation_note']+=' | R7 391x8 mask'
   if sp=='test' and o['dataset']=='PB':a['historical_exposure']='PRM Train/PB problem overlap. Retain all. No independence claim'
   rows.append(a)
  extra.append(row)
 return rows,used,extra
def teacher_rows():
 for k,g in G.items():
  ds=g['dataset']
  e=dict(record_type='gate Dev',uid='dev__'+k,run_id=run_key('dev__'+k),dataset=ds,split='dev',setting=k,method='M5=M6' if g['Same_Decision']=='True' else 'see gate_audit',seed=N,route='target only',K=N,experiment_status='VERIFIED',evidence='full precision Dev cache + independent projection',eligible_scope='Dev targets only',H=g['H'],L=g['L'],T=g['T'],temperature=g['T'],alpha=g['alpha'],rho=g['C'],rubric=g['rubric'],cache_version=g['source_version'],teacher_cache_hash=g['cache_hash'],target_source='checks/dev_sources.csv',target_vector_hash=g['Prox_train_sha256_f32'],target_hash_scope='theoretical Train vector cast FP32, separate from execution',train_index=rel(D/indexpath(ds,'train')) if g['train_ids_sha256']!=M else M,training_id_hash=g['train_ids_sha256'],objective_definition='Dev Brier, nearest three tiers after direct or proximal solution',q0_hash=g['q0_sha256'],q1_hash=g['q1_sha256'],training_dtype=N,optimizer=N,learning_rate=N,LoRA_rank=N,LoRA_alpha=N,LoRA_dropout=N,batch_size=N,training_steps=N,warmup_updates=N,world_size=N,scheduler=N,train_order=N,checkpoint_path=N,checkpoint_policy=N,chosen_step=N,prediction_path=N,evaluation_protocol='row average Dev; high precision; record higher on equality per R10',historical_exposure='Dev used for gate',entry=rel(D/'code/gates.py'),entry_sha256=h(D/'code/gates.py'),test_used_for_tuning=M,**{'lambda':1})
  setmodel(e,'teacher',g['teacher']);setmodel(e,'student',g['student']);pack(e,ds,'dev')
  e['objective_hash']=objective(e);yield e
def historical(used):
 meta=read(D/'checks/training_metadata.json');references=table(D/'checks/training_roots.csv')
 for x in references:
  root=x['root']
  if root in used:continue
  rr=[p for p in x['local_records'].split('|') if p!=M]
  ad=[p for p in x['adapters'].split('|') if p!=M]
  data={};conflicts=defaultdict(set)
  for p in rr+ad:
   if p not in meta:continue
   v=meta[p]['metadata']
   for k,z in v.items():
    if (k in ['alpha','rank'] and 'lora_alpha' not in v and 'lora_rank' not in v) or not isinstance(z,(str,float,int,bool)):continue
    conflicts[k].add(str(z));data.setdefault(k,z)
  for k,z in conflicts.items():
   if len(z)>1:data.pop(k,None)
  e=dict(record_type='unbound historic CP/metadata',uid='catalog__'+run_key(root),run_id=run_key(root),train_root=root,experiment_status='MISSING_DATA',evidence=x['record_status'],eligible_scope='not verified, no results inferred from path',run_record=x['local_records'],adapter_config=x['adapters'],checkpoint_candidates=x['candidate_folders'],candidate_file_count=x['weight_files'],conflicting_fields='|'.join(k for k,v in sorted(conflicts.items()) if len(v)>1) or N,configuration_sha256='|'.join(meta[p]['sha256'] for p in rr if p in meta) or M)
  for k,lst in MAPPING.items():
   for t in lst.split():
    if t in data:e[k]=data[t];break
  if 'K' in e:
   try:
    n=int(e['K']);e['route']='rollout training, keep separate' if n>0 else 'K=0, objective unverified'
    if n>0 and 'opcd' in (str(data.get('name',''))+str(data.get('method',''))).lower():e['route']='OPCD'
   except Exception:pass
  if data.get('smoke')==True:e['eligible_scope']='smoke run only'
  if 'T' in e:e['temperature']=e['T']
  if 'cache' in data:e['cache_version']=data['cache']
  if 'student_model' in e and 'base_model_name_or_path' in data:e['student_config_path']=data['base_model_name_or_path']
  if len(rr)==1 and 'objective_definition' in e:e['objective_hash']=objective(e)
  yield e
def separate_branches(used):
 # Direct-KD views never consume these OPCD or reconstructed-cache records.
 for file in ['opcd_bound.csv','rebuilt_bound.csv']:
  for row in table(D/'checks'/file):
   root=row['train_root']
   if root not in (N,M):
    used.add(root)
    row['run_id']=run_key(root)
   else:row['run_id']=run_key(row['uid'])
   pack(row,row['dataset'],row['split'])
   row['objective_hash']=objective(row)
   yield row
def alternate_checkpoints(brief):
 # Extra evaluations map to training runs already in the inventory.
 # Never count an epoch as a new training run or copy its calibrated scores.
 if not (D/'checks/cp_predictions.csv').exists():return
 facts={v['uid']:v for v in brief};scored=defaultdict(list)
 for z in table(D/'checks/cp_predictions.csv'):scored[z['name']].append(z)
 for ds in ['HM','PB']:
  for z in table(D/f'checks/cp_{ds}_plan.csv'):
   if z['selected']=='True':continue
   key=z['name'];cp=Path(z['folder']);data=dict(facts[z['uid']])
   st=int(z['step'])*(133 if ds=='HM' else 1)
   data.update(uid='CP__'+key,checkpoint_path=rel(cp),chosen_step=st,record_type='checkpoint sensitivity',family='E3CP',checkpoint_policy='Dev resampled checkpoints, post hoc',eligible_scope='E3 CP sensitivity only, same train run as '+z['uid'],adapter_config=rel(cp/'adapter_config.json'),adapter_path=rel(cp/'adapter_model.safetensors'),adapter_sha256=z['adapter_sha'],checkpoint_digest_declared=z['adapter_sha'],adapter_bytes=(cp/'adapter_model.safetensors').stat().st_size,aligned_npz=N,dev_threshold=N,platt_a=N,platt_b=N)
   files=[cp/'dev.f32'] if ds=='PB' else parts(cp,'dev')
   data.update(split='dev',n=500,experiment_status='REUSED',sample_hash=ihash(readids(ds,'dev')),labels_hash=vhash(yget(ds,'dev'),'u1'),prediction_path='|'.join(map(rel,files)),prediction_bundle_hash=sourcehash(files)[0],logit_hash_f32=z['train_dev'],evaluation_protocol='training Dev logits for '+z['dev_metric'])
   pack(data,ds,'dev');yield dict(data)
   for x in scored[key]:
    sp=x['split']
    row=dict(data,split=sp,n=x['n'],experiment_status=x['experiment_status'],prediction_path=x['prediction_path'],prediction_bundle_hash=x['prediction_bundle_hash'],sample_hash=x['id_hash'],labels_hash=x['label_hash'],logit_hash_f32=x['logit_hash'],evaluation_protocol='uncalibrated, fixed Test, Brier and AUROC only',Brier=x['Brier'],AUROC=x['AUROC'])
    if ds=='PB':row['historical_exposure']='historical PRM Train/PB problem overlap, no holdout claim'
    pack(row,ds,sp);yield row
def fixed_checkpoints(brief):
 f=D/'checks/final248_predictions.csv'
 if not f.exists():return
 base={r['uid']:r for r in brief}
 for r in table(f):
  if r['action']=='REUSED':continue
  cp=Path(r['folder']);sp=r['split']
  a=dict(base[r['uid']])
  a.update(uid='AuditFinal__'+r['name'],family='E4fixed',split=sp,n=r['n'],checkpoint_path=rel(cp),chosen_step=248,record_type='checkpoint sensitivity',checkpoint_policy='fixed final step 248, post hoc',eligible_scope='E4 fixed final step only, same train run as '+r['uid'],adapter_config=rel(cp/'adapter_config.json'),adapter_path=rel(cp/'adapter_model.safetensors'),adapter_sha256=r['adapter_sha'],checkpoint_digest_declared=r['adapter_sha'],adapter_bytes=(cp/'adapter_model.safetensors').stat().st_size,aligned_npz=N,dev_threshold=N,platt_a=N,platt_b=N,experiment_status=r['experiment_status'],prediction_path=r['prediction_path'],prediction_bundle_hash=r['prediction_bundle_hash'],sample_hash=r['id_hash'],labels_hash=r['label_hash'],logit_hash_f32=r['logit_hash'],evaluation_protocol='uncalibrated, last step, Brier and AUROC only',Brier=r['Brier'],AUROC=r['AUROC'])
  pack(a,'PB',sp)
  yield a
def bind_files(rows):
 # File hash of the selected adapter, independent from training log metadata.
 # Base model snapshots describe the audit host only, not historical training revisions.
 vf=D/'checks/verified_weight_files.csv';mf=D/'checks/local_weight_bundles.csv'
 if not vf.exists() or not mf.exists():return
 checks={v['path']:v for v in table(vf)}
 models={v['model']:v['local_weight_bundle_sha256'] for v in table(mf)}
 for row in rows:
  ap=row.get('adapter_path',M)
  if ap in checks:
   v=checks[ap]
   for field in ('checkpoint_digest_declared','adapter_sha256'):
    assert row.get(field,M) in (M,N,None,v['sha256']),(row['uid'],ap,field)
   assert v['matches'] in (N,'True')
   row.update(adapter_sha256=v['sha256'],adapter_bytes_verified_utc=v['verified_utc'])
  elif row['record_type'] in ('reference predictions','gate Dev'):row.update(adapter_sha256=N,adapter_bytes_verified_utc=N)
  for typ in ['teacher','student']:
   model=row.get(typ+'_model',M)
   row[typ+'_local_bytes_sha256']=N if model==N else models.get(name_model(model),M)
def main():
 checkref();core,used,brief=observations_core();gates=list(teacher_rows())
 separate=list(separate_branches(used))
 old=list(historical(used))
 from archive_evidence import enrich
 enrich(old,brief)
 rows=core+gates+separate+list(alternate_checkpoints(brief))+list(fixed_checkpoints(brief))+old
 bind_files(rows);bind_files(brief)
 cols=FRONT+sorted(set.union(*(set(r) for r in rows))-set(FRONT))
 assert len(cols)==len(set(cols))
 assert len({(r['uid'],r.get('split',M)) for r in rows})==len(rows)
 dump('inventory.csv',rows,cols)
 dump('checks/observation_training_identity.csv',brief)
 print('inventory',len(rows),'core student/reference evaluations',len(core),'uids',len(brief),'training roots bound',len(used),'Dev settings',len(gates),'unbound',len(old))
 print('unbound records are possible checkpoints or metadata, not counts of completed experiments')
if __name__=='__main__':main()

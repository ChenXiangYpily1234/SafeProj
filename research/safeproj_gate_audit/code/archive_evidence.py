"""Recover signed fields on unbound historical roots. Never infer an experiment
from a directory label or promote these rows into a student pairing.
"""
from common import *
from concurrent.futures import ThreadPoolExecutor
def enrich(roots,brief):
 from inventory import objective,pack
 from gates import SET
 meta=read(D/'checks/training_metadata.json')
 source={};script=defaultdict(list)
 for v in table(D/'checks/source_catalog.csv'):
  if v['sha256'] not in (N,M,''):script[v['sha256']].append(v['path'])
 tr={PRM/'train.jsonl':'PB',HM/'train.json':'HM',EV/'train.json':'EVADE'}
 tr={digest(p):(ds,rel(p)) for p,ds in tr.items()}
 for dg,(_,fp) in tr.items():source[fp]=dg
 grids={v['train_root']:v for v in table(D/'checks/legacy_iv_grid.csv')}
 order=defaultdict(set)
 for v in brief:
  if v.get('train_order',M) not in (N,M,''):
   order[str(v['train_order'])].add((v['dataset'],str(v['seed'])))
 members=set((D/'checks/local_paths.txt').read_text().splitlines())
 def files(e):return [p for p in e['run_record'].split('|') if p in meta]
 def load(p):
  assert digest(p)==meta[p]['sha256']
  return p,read(p)
 with ThreadPoolExecutor(max_workers=12) as pool:
  docs=dict(pool.map(load,sorted({p for e in roots for p in files(e)})))
 groups=[];gridcount=0
 idlists={ds:readids(ds,'train') for ds in ('PB','HM','EVADE')}
 idhashes={ds:ihash(t) for ds,t in idlists.items()}
 for e in roots:
  root=e['train_root'];known=defaultdict(set);trace=[]
  for p in files(e):
   raw=docs[p];source[p]=meta[p]['sha256']
   def put(name,value):
    if isinstance(value,(str,bool,int,float)) and str(value) not in ('',N,M) and len(str(value))<512:
     known[name].add(str(value))
   for k in ['arm','loss','seed','repeats','smoke','passed','label','updates','train_sha256','train_code_sha256','target_definition','training_labels_used','gradient_clip','student_temperature','token_loss','decision','replay_sha256','train_steps','rollouts','updates_per_rank','world','dev_only','guard_reason','reason','log_sha256','cache_path','updates_done']:
    put(k,raw.get(k))
   sig=raw.get('signature',None)
   if isinstance(sig,dict):
    keys={'seed':'seed','method':'method','script':'train_code_sha256','trainer_sha256':'train_code_sha256','targets_sha256':'target_signature','targets':'target_signature','train':'train_sha256','train_sha256':'train_sha256','protocol_sha256':'protocol_sha256','common':'protocol_sha256','evaluator':'evaluator_sha256'}
    for k,n in keys.items():put(n,sig.get(k))
   if isinstance(raw.get('name'),str) and 'method' in raw:put('long_name',raw['name'])
  def one(k):
   if len(known[k])!=1:return M
   return next(iter(known[k]))
  def use(key,v):
   if v not in (M,N,'') and e.get(key,M)==M:e[key]=v
  for k in ['smoke','passed','label','long_name','arm','train_sha256','train_code_sha256','target_signature','protocol_sha256','evaluator_sha256','train_steps','updates_per_rank','repeats','guard_reason','gradient_clip','student_temperature','token_loss','decision','dev_only','reason']:
   use('declared_'+k,one(k))
  for n,k in [('method','arm'),('method','method'),('seed','seed'),('world_size','world'),('loss','loss'),('K','rollouts')]:use(n,one(k))
  sha0=one('train_sha256');hh=one('train_code_sha256')
  refs=sorted(script.get(hh,[])) if hh!=M else []
  refs=[p for p in refs if p.endswith('.py')]
  if refs:
   e.update(byte_matching_train_sources='|'.join(refs))
   if len(refs)==1:
    use('entry',refs[0]);use('entry_sha256',hh)
  if sha0 in tr:
   ds,fp=tr[sha0];idxfile=rel(D/indexpath(ds,'train'))
   use('dataset',ds);assert e['dataset']==ds
   e.update(train_index=idxfile,training_id_hash=idhashes[ds],declared_train_source=fp,training_index_note='Signed source index. Subset, smoke or drop-last may use fewer rows. No assertion of an evaluation split.')
  fingerprint=e.get('train_order',M)
  hit=order.get(str(fingerprint),set())
  if len(hit)==1:
   ds,sd=next(iter(hit))
   e.update(order_matches_dataset=ds,order_matches_seed=sd,order_provenance='same stored order signature as an aligned run. Does not prove method, seed or exact subset.')
  if int(e['candidate_file_count'])==1 and e['checkpoint_candidates'] not in ('',M,N) and '|' not in e['checkpoint_candidates']:
   use('checkpoint_path',e['checkpoint_candidates'])
  obj=one('loss')
  if obj not in (M,N):
   if 'OPCD' in obj or ('evidence_RKL' in obj and 'decision_FKL' in obj):
    e['route']='OPCD' if obj=='OPCD' else 'evidence and decision objective'
   elif obj=='BCE':e['route']='BCE; training target or route unverified'
  if one('passed')=='False':
   e.update(experiment_status='FAILED',eligible_scope='explicit passed=false in archived training record, excluded')
  logfile=str(Path(root)/'train_log.jsonl')
  # Repeats alone cannot prove K. Verify the ratio of generated rollouts to
  # prompts on each actual update and check the recorded loss before using it.
  if logfile in members and obj=='OPCD':
   trace=lines(logfile)
   if trace:
    lg=digest(logfile);source[logfile]=lg
    if one('log_sha256')!=M:assert one('log_sha256')==lg
    if all(v.get('prompts',0)>0 and 'rollouts' in v for v in trace):
     seq={v['rollouts']/v['prompts'] for v in trace}
     if len(seq)==1 and float(next(iter(seq))).is_integer():
      use('K',int(next(iter(seq))))
    steps=[v['step'] for v in trace]
    e.update(actual_logged_steps=len(steps),final_logged_step=steps[-1],observed_training_trace=logfile,logged_trace_hash=lg)
    if one('updates')!=M and len(steps)<int(one('updates')) and one('passed')!='True':
     e.update(eligible_scope='partial trace only. No evidence of completion. Excluded from Direct-KD.')
  if root in grids:
   v=grids[root];k=v['setting'];s=SET[k]
   e.update(dataset='EVADE',split='dev',setting=k,method='legacy M06 '+v['target'],K=0,route='K=0, single-column or logit mixture, rank-local training path',teacher_model=s.teacher,student_model=s.student,
       target_source=v['target_source'],target_file_sha256=v['file_hash'],target_vector_hash=v['target_bundle_f32'],target_hash_scope='declared all-row vector, not shared gradient. Rank-0 target hash separately recorded',objective_definition=v['definition'],
       seed=M,declared_seed_design='42+rank in archived source',T=4,temperature=4,post_logit_temperature=v['mix_temperature'],mix_alpha=v['mix_alpha'],mix_lambda=v['mix_lambda'],H=N,L=N,alpha=N,rho=N,rubric='legacy scalar channel, not OR24',teacher_cache_hash=v['teacher_hash'],cache_version='original IV cache. Separate non-projection legacy target path',
       status_note=v['evidence'],world_size=7,training_steps=v['updates_rank0'],batch_size=1,optimizer='AdamW',training_dtype='BF16 base and FP32 logits in archived code',checkpoint_path=v['checkpoint'],checkpoint_policy='rank 0 final epoch, other rank states not bound to this checkpoint',chosen_step=v['updates_rank0'],adapter_path=rel(Path(v['checkpoint'])/'adapter_model.safetensors'),adapter_sha256=v['checkpoint_sha'],checkpoint_digest_declared=v['checkpoint_sha'],prediction_path=v['dev_path'],prediction_bundle_hash=v['dev_sha'],entry=v['source'],entry_sha256=v['source_sha'],
       train_index=rel(D/indexpath('EVADE','train')),training_id_hash=idhashes['EVADE'],train_order=ihash(idlists['EVADE'][::7]),order_provenance='rank 0 traced from archived source; other rank orders see checks/legacy_iv_shards.csv',evaluation_protocol='Dev merge of rank-local outputs; not qualified for fixed-student scores',experiment_status='INCOMPARABLE',record_type='excluded legacy grid',eligible_scope='diagnostic only; different targets and rank-specific states')
   e['lambda']=N;pack(e,'EVADE','dev');gridcount+=1
  if e.get('objective_definition',M) not in (M,N):e['objective_hash']=objective(e)
  groups.append(dict(uid=e['uid'],train_root=root,record_type=e['record_type'],status=e['experiment_status'],scope=e['eligible_scope'],dataset=e.get('dataset',M),has_signed_Train=sha0 in tr,order_witness_matches=len(hit),training_script_matches=len(refs),smoke=one('smoke'),passed=one('passed'),loss=obj,K=e.get('K',M),trace_length=len(trace) if trace else M,configured_updates=one('updates'),evidence=e['run_record']))
 assert gridcount==len(grids)==10
 dump('checks/historical_identity_support.csv',groups)
 dump('checks/legacy_metadata_sources.csv',[dict(path=p,sha256=h) for p,h in sorted(source.items())])
 print('archive signature checks',len(groups),'Train',sum(v['has_signed_Train'] for v in groups),'entries',sum(v['training_script_matches']>0 for v in groups),'orders',sum(v['order_witness_matches']==1 for v in groups),'legacy grid',gridcount,flush=True)
if __name__=='__main__':
 from inventory import historical
 stored=table(D/'inventory.csv');brief=table(D/'checks/observation_training_identity.csv')
 archived={u['train_root'] for u in stored if u['record_type'] in ('unbound historic CP/metadata','excluded legacy grid')}
 used={v['root'] for v in table(D/'checks/training_roots.csv')}-archived
 records=list(historical(used))
 assert len(records)==len(archived)
 enrich(records,brief)

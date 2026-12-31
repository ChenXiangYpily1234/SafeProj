"""Inventory layer 1. Census of source configs, all checkpoints and actual run roots.
A folder name is a locator, never evidence that a particular algorithm ran.
"""
from common import *
from concurrent.futures import ThreadPoolExecutor
KEYS=set('dataset task seed name method experiment protocol teacher student teacher_path student_path teacher_model student_model model teacher_revision student_revision base_model_name_or_path revision target_index target_definition objective training_dtype dtype optimizer lr learning_rate lr_schedule scheduler weight_decay warmup warmup_steps warmup_updates global_batch batch batch_size micro_batch_size world_size gpu_count batch_per_rank max_steps num_steps steps updates epochs rows prompts clips r rank lora_alpha lora_dropout lora_rank K k rollouts decision_temperature T temperature lambda alpha omega rho LoRA cache targets cache_path teacher_cache projection_cache rules split H L budget cap tokens rollouts order order_hash gpu_h seconds wall train_s reason method_key checkpoint checkpoint_path best_checkpoint best_step checkpoint_selection best_epoch step best_dev monitor smoke train_steps training_steps evidence_limit gate selected_step signature peft_version alpha_pattern bias target_modules pair inference_mode decision_loss evidence_loss train_count'.split())
FILES=set('train_config.json train_summary.json summary.json config.json training-summary.json run-config.json run_manifest.json hyperparameters.json'.split())
summ_names=FILES|{'adapter_config.json','weights.json','protocol.json','manifest.json'}
def read_small(r):
 p=Path(r['path'])
 if int(r['bytes'])>6000000:return None
 try:o=read(p)
 except Exception:return None
 if type(o)!=dict:return None
 d={k:v for k,v in o.items() if k in KEYS and (isinstance(v,(float,str,int,bool)) and len(str(v))<=550 or isinstance(v,list) and len(v)<=10 and len(str(v))<1300)}
 if 'prompt' in o and isinstance(o['prompt'],str):d['prompt_sha256']=sha(o['prompt'].encode())
 if p.name=='weights.json':d.update({k:o[k] for k in ('adapter','order','steps') if k in o})
 return dict(path=str(p),sha256=r['sha256'],metadata=d,fields=sorted(o.keys())[:80])
def anchor(p):
 a=Path(p)
 if re.fullmatch(r'(step|epoch|checkpoint)[_-]?\d+',a.name,re.I):a=a.parent
 return a
def gather():
 checkref()
 src=[r for r in table(D/'checks/source_catalog.csv') if Path(r['path']).name in summ_names]
 with ThreadPoolExecutor(max_workers=8) as pool:meta={d['path']:d for d in pool.map(read_small,src) if d}
 dumpjson('checks/training_metadata.json',meta);print('files indexed',len(meta),flush=True)
 cp=table(D/'checks/checkpoint_catalog.csv')
 mounts=defaultdict(list);refs=defaultdict(list)
 for v in cp:mounts[str(anchor(v['folder']))].append(v)
 seen=set()
 for root,rows in sorted(mounts.items()):
  p=Path(root)
  direct=[str(p/n) for n in FILES if str(p/n) in meta]
  adjacent=[str(p.parent/n) for n in FILES if str(p.parent/n) in meta and p.name in ('full','train','smoke','epoch','epochs','checkpoints','A','B','C','adapter','model')]
  below=[]
  for r in rows:below.extend(str(Path(r['folder'])/n) for n in FILES if str(Path(r['folder'])/n) in meta)
  refs[root]=sorted(set(direct+adjacent+below))
  seen.update(refs[root])
 standalone=[]
 for path,rec in sorted(meta.items()):
  p=Path(path);m=rec['metadata']
  if path in seen or p.name not in FILES:continue
  # Include training records with no adapter and failed/smoke summaries.
  if p.name in ('train_config.json','train_summary.json','training-summary.json') or (set(m)&{'steps','updates','train_s','train_steps','best_step','training_steps','batch_per_rank','optimizer'} and set(m)&{'method','seed','student','batch','reason','train_s','gpu_h','optimizer','lr'}):
   t=anchor(p.parent)
   refs[str(t)].append(path);standalone.append(path)
 reports=[]
 for root,sources in sorted(refs.items()):
  rows=mounts[root];folders=sorted(set(r['folder'] for r in rows));ads=sorted(set(r['adapter_config'] for r in rows if r['adapter_config']!=M))
  files=sorted(set(sources))
  reports.append(dict(root=root,weight_files=len(rows),candidate_folders='|'.join(folders) or M,weight_bytes=sum(int(v['nbytes']) for v in rows),adapters='|'.join(ads) or M,local_records='|'.join(files) or M,record_status='training configuration only' if not rows else 'checkpoint present, metadata not bound' if not files else 'checkpoint and adjacent metadata',in_core='unresolved until matched by exact CP + per-sample source'))
 assert sum(r['weight_files'] for r in reports)==len(cp)
 dump('checks/training_roots.csv',reports)
 dump('checks/other_training_metadata.csv',[dict(path=p,sha256=meta[p]['sha256'],fields='|'.join(meta[p]['fields']),metadata=json.dumps(meta[p]['metadata'],ensure_ascii=False)) for p in standalone])
 print('roots',len(reports),'unbound metadata',len(standalone),Counter(r['record_status'] for r in reports))
if __name__=='__main__':gather()

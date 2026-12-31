"""E7 Direct-KD repair. The original T21 training source is loaded read-only.
Preserves 7 ranks, seeds, prompt, label tokens, image transformation, optimizer and
gradient semantics. Only the 24-rule target, output destination and checks differ.
"""
from iv_prepare import *
import iv_runtime
import torch,torch.distributed as dist,gc,time,os
rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
assert world==7
def save_one(p,obj):
 if not rank:
  if p.exists():assert read(p)==obj
  else:dumpjson(p,obj)
 dist.barrier()
def inspect_raw(pair,seed):
 path=base/pair/'check_raw'/f'RawKD_{seed}'
 initial=read(path/'verified_0.json')
 checks=[read(path/f'verified_{i}.json') for i in range(initial['world'])]
 assert sum(r['parts']['dev']['n'] for r in checks)==500
 assert all(digest(path/f'dev_{i}.jsonl')==r['parts']['dev']['digest'] for i,r in enumerate(checks))
 return sum(r['parts']['dev']['different'] for r in checks),max(r['parts']['dev']['max_abs'] for r in checks)
def train(pair,seed,method):
 job=next(v for v in table(base/'planned.csv') if v['setting']=='EVADE_'+pair and v['method']==f'{method}_{seed}')
 raw=method=='RawKD';old=R/'evade_cross_model'/pair/f'multiseed_ablation/RawKD_{seed}/full/epoch1'
 log0,prefix=fulltrace(old)
 dif,maxerr=inspect_raw(pair,seed)
 dest=base/pair/f'{method}_{seed}'
 decision=base/pair/f'raw_match_{seed}.json'
 if raw and decision.is_file() and read(decision)['reuse']:return
 if (dest/'dev/1/metrics.json').is_file():
  fulltrace(dest/'full/epoch1');return
 assert not (dest/'full/epoch1/log.jsonl').is_file(),dest
 os.environ.update(EVADE_IV_PAIR=pair,EVADE_ABLATION_METHOD=method,EVADE_ABLATION_SEED=str(seed),EVADE_WORLD=str(world),EVADE_ABLATION_BATCH='4',EVADE_ABLATION_MAX_TRAIN='0',EVADE_ABLATION_LR='5e-5')
 assert digest(entry)==job['entry_sha'] and rank<7
 def start(params,order,targets,model):
  assert ihash([str(r['id']) for r in order])==job['train_order']
  assert vhash([targets[i][0 if raw else 1] for i in readids('EVADE','train')],'<f4')==job['target_f32']
  if not rank:
   h=hashlib.sha256()
   for p in params:h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
   assert not (dest/'initial.json').is_file()
   rec=dict(seed=seed,method=method,initial_sha=h.hexdigest(),target_sha=job['target_f32'],order=job['train_order'],start=time.time(),params=sum(p.numel() for p in params),model_training=model.training,dropout_train=sum(x.training for x in model.modules() if isinstance(x,torch.nn.Dropout)),source_hash=job['entry_sha'])
   dumpjson(dest/'initial.json',rec)
   if not raw:assert read(base/pair/f'RawKD_{seed}/initial.json')['initial_sha']==rec['initial_sha']
   print('started',pair,seed,rec,flush=True)
  dist.barrier()
 def end_step(number,log_path):
  if number==2:
   dist.barrier()
   if raw:
    data=lines(log_path)
    assert len(data)==2
    fields=('loss_sum','grad_norm','rows','step','seed')
    matches=all(all(a[k]==b[k] for k in fields) for a,b in zip(data,log0[:2],strict=True))
    reuse=not dif and matches
    decision0=dict(seed=seed,pair=pair,dev_different=dif,max_abs=maxerr,step_agreement=matches,reuse=reuse,training='REUSED' if reuse else 'TRAINED_REQUIRED',prefix_records=prefix,archived=log0[:2],current=data)
    save_one(decision,decision0)
    if not rank:print('reuse?',pair,seed,matches,dif,reuse,flush=True)
    if reuse:return True
  if number%25==0 and not rank:print('step',pair,seed,method,number,time.time(),flush=True)
  return False
 code=entry.read_text().split('if __name__ == "__main__":')[0]
 def replace(old,new):
  nonlocal code
  assert code.count(old)==1,old
  code=code.replace(old,new)
 replace('dist.init_process_group("nccl", device_id=device)','assert dist.get_world_size()==7')
 replace('    dist.destroy_process_group()','    dist.barrier()')
 replace('{"RawKD", "SAIP_W50"}','{"RawKD", "FullSAIP"}')
 replace('targets = read(R / "train_targets.json")','targets = read(AUDIT_TARGET)')
 replace('out = R / "multiseed_ablation" / f"{METHOD}_{SEED}"','out = AUDIT_JOB')
 assert code.count('0 if METHOD == "RawKD" else 2')==2
 code=code.replace('0 if METHOD == "RawKD" else 2','0 if METHOD == "RawKD" else 1')
 replace('sigmoid(z_saip_W50/4)','OR24 SAIP alpha=0.75 T=4 q0+(q1-q0)')
 replace('    start = time.monotonic()', '    audit_start(params,order,targets,adapter)\n    start = time.monotonic()')
 replace('    dist.barrier()\n\n    if rank == 0:\n        adapter.save_pretrained', '''        if audit_step(global_start // (WORLD * per_rank) + 1,log_path):
            return
    dist.barrier()

    if rank == 0:
        adapter.save_pretrained''')
 assert 'test_seen' not in code
 ns={'__file__':str(entry.resolve()),'__name__':'iv_e7_train','AUDIT_TARGET':base/pair/'training_labels.json','AUDIT_JOB':dest,'audit_step':end_step,'audit_start':start}
 exec(compile(code,str(entry),'exec'),ns);ns['main']()
 dist.barrier()
 if raw and read(decision)['reuse']:
  assert not (dest/'full/epoch1/adapter_model.safetensors').exists()
 else:
  fulltrace(dest/'full/epoch1')
  assert read(dest/'dev/1/metrics.json')['n']==500
  if not rank:dumpjson(dest/'end.json',dict(end=time.time(),script=sha(code.encode()),adapter=digest(dest/'full/epoch1/adapter_model.safetensors')))
 dist.barrier()
def main():
 checkref();check()
 torch.cuda.set_device(rank);dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
 try:
  save_one(base/'runtime.json',dict(torch=torch.__version__,peft=iv_runtime.peft.__version__,transformers=iv_runtime.transformers.__version__,runner=digest(__file__),dependencies=digest(D/'code/iv_runtime.py'),world=world))
  for pair in PAIRS:
   for seed in SEEDS:
    for m in ['RawKD','FullSAIP']:
     train(pair,seed,m);gc.collect();torch.cuda.empty_cache()
 finally:dist.destroy_process_group()
if __name__=='__main__':main()

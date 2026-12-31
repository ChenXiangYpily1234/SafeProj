"""Read the R8 EVADE probability-input implementation. Write only into this audit.
Smoke at archived Half checks the runtime without creating a new training checkpoint.
"""
import os,sys
import common as audit
audit.checkref()
src=audit.R8/'evade/train.py'
root=audit.D/'stage_c/continuous/anchor/ev'
info=audit.read(root/'manifest.json')
for p in [src,src.parent/'gpu.py',src.parent/'data_review.py',audit.Path(__file__)]:
 assert audit.digest(p)==info['hashes'][audit.rel(p)]
assert audit.digest(root/info['input'])==info['target_hash'] and audit.digest(root/'planned.csv')==info['plan_hash']
spec=audit.table(root/'planned.csv')
arm=spec[0]['method'];target=audit.read(root/info['input'])['logits']
ids=audit.readids('EVADE','train')
assert list(target)==ids and audit.vhash(list(target.values()),'<f4')==spec[0]['target_f32']
check='R8_EVADE_ShrinkSAIP_050'
body=src.read_text().split('\njobs={}',1)[0]
def substitute(old,new):
 global body
 assert body.count(old)==1,old
 body=body.replace(old,new)
substitute('B=S\n','B=DEST\n')
substitute(" path=B/(k+'.json')"," path=(HIST if k==CHECK else B)/(k+'.json')")
substitute(' torch.manual_seed(seed+rank);opt=',""" if not rank:
  hsum=hashlib.sha256()
  for p in params:hsum.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
  save(dest/'init.json',dict(seed=seed,sha=hsum.hexdigest(),n=sum(p.numel() for p in params),start=time.time(),smoke=smoke))
 torch.manual_seed(seed+rank);opt=""")
substitute('  loss=F.binary_cross_entropy_with_logits(z,t,reduction=',"""  assert t.dtype==torch.float32
  RECORD.extend(zip([r['id'] for r in local],t.detach().cpu().tolist()))
  loss=F.binary_cross_entropy_with_logits(z,t,reduction=""")
assert 'run(B,' not in body and 'subprocess' not in body and 'test_' not in body
prog=compile(body,str(src),'exec')
assert sys.argv[1] in ['check','train','dev','test']
# The historical EVADE protocol imports a different module named common.
sys.modules.pop('common')
sys.modules['torchao']=None
sys.path[:0]=[str((audit.ROOT/x).resolve()) for x in (src.parent,'training/evade_rd_opcd','training/hm_saip_opcd')]
from hm_sdpa import set_kernel
import torch,transformers,peft
# Protocol uses only this tokenizer routine. Extract the original function to
# avoid importing HM Parquet preparation and teacher-cache tooling.
import ast,types
decision=audit.ROOT/'training/hateful_memes/rule_consistency/decision.py'
fn,=[n for n in ast.parse(decision.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='choice_token_ids']
sys.path.insert(0,str(audit.ROOT/'training/hateful_memes'))
from common import INTERNVL
assert not INTERNVL
mod=types.ModuleType('rule_consistency.decision');mod.INTERNVL=INTERNVL
exec(compile(ast.Module(body=[fn],type_ignores=[]),str(decision),'exec'),mod.__dict__)
sys.modules[mod.__name__]=mod
from rd_scoring import Protocol
from common import model_for
assert audit.Path(sys.modules['common'].__file__).resolve()==audit.ROOT/'training/hateful_memes/common.py'
if sys.argv[1]=='check':
 p=Protocol()
 assert list(p.choices)==[2753,9454]
 print('validated CPU',torch.__version__,transformers.__version__,peft.__version__,audit.sha(body.encode()))
 sys.exit(0)

stage=sys.argv[1]
# Match the known numerically viable bf16 training runtime, original inference SDPA.
if stage=='train':assert set_kernel('no_cudnn')=='no_cudnn'
import gpu as gx
import torch.distributed as dist
rank=gx.rank
assert audit.Path(gx.__file__).resolve()==audit.ROOT/src.parent/'gpu.py'
assert str(gx.pr.path['2B']).endswith('models/Qwen3-VL-2B-Instruct')
ctx=dict(__name__='evade_anchor',__file__=str(src),DEST=root,HIST=src.parent,CHECK=check,RECORD=[])
def record(p,d):
 assert p.resolve().is_relative_to(root)
 if p.exists():assert audit.read(p)==d,p
 else:audit.dumpjson(p,d)
if stage=='train':exec(prog,ctx)
else:dist.init_process_group('nccl',device_id=gx.dev)
assert dist.get_world_size()==8
try:
 if stage=='train':
  if rank==0:record(root/'runtime.json',dict(torch=torch.__version__,peft=peft.__version__,transformers=transformers.__version__,program=audit.sha(body.encode()),profile='no_cudnn',world=8))
  for job in spec:
   seed=int(job['seed'])
   for key,smoke in [(check,True),(arm,True),(arm,False)]:
    outdir=root/f'{key}_{seed}'/('smoke' if smoke else 'train')
    if (outdir/'summary.json').exists():
     assert (outdir/'verified.json').is_file()
     continue
    assert not (outdir/'log.jsonl').exists()
    rec=ctx['RECORD'];rec.clear()
    ctx['train'](key,seed,smoke)
    assert not (outdir/'stop.json').exists()
    actual=audit.read(outdir/'summary.json');steps=2 if smoke else 58
    assert actual['updates']==steps and actual['order']==job['train_order']
    merged=[None]*8
    dist.all_gather_object(merged,rec)
    if rank==0:
     full=[v for shard in merged for v in shard]
     live=dict(full)
     assert len(full)==len(live)==(256 if smoke else 7332)
     goal=target if key==arm else audit.read(src.parent/(check+'.json'))['logits']
     before=[goal[i] for i in live];after=list(live.values())
     assert audit.vhash(before,'<f4')==audit.vhash(after,'<f4')
     if not smoke:
      assert audit.vhash([live[i] for i in ids],'<f4')==job['target_f32']
     comp=src.parent/f'{check}_{seed}/train'
     init=audit.read(outdir/'init.json')['sha']
     assert init==audit.read(root/f'{check}_{seed}/smoke/init.json')['sha']
     log=audit.lines(outdir/'log.jsonl')
     old=audit.lines(comp/'log.jsonl')
     assert [r['lr'] for r in log]==[r['lr'] for r in old[:steps]]
     assert actual['prompt']==audit.read(comp/'summary.json')['prompt']
     if not smoke:assert log[:2]==audit.lines(outdir.parent/'smoke/log.jsonl')
     proof=dict(seed=seed,method=key,steps=steps,initial_sha=init,observed_n=len(live),training_order=actual['order'],effective_f32=audit.vhash([live[i] for i in ids if i in live],'<f4'),time_end=gx.time.time(),all_finite=all(audit.math.isfinite(r['norm']) and audit.math.isfinite(r['loss']) for r in log),matches_archive_steps=(log==old[:2] if key==check else 'NA'))
     assert proof['all_finite']
     record(outdir/'verified.json',proof)
     print(key,seed,steps,proof['matches_archive_steps'],proof['effective_f32'],flush=True)
    gx.gc.collect();torch.cuda.empty_cache();dist.barrier()
 else:
  jobs=audit.read(root/'inventory.json')['available']
  assert len(jobs)==9 and all(k.startswith('R8_') for k in jobs)
  ck=audit.read(root/'sealed.json')
  assert audit.digest(root/'inventory.json')==ck['jobs']
  if not rank:
   for k,u in jobs.items():assert audit.digest(audit.Path(u)/'adapter_model.safetensors')==ck['hashes'][k]
  if stage=='test':assert audit.digest(root/'frozen_dev_thresholds.json')==audit.read(root/'before_test.json')['thresholds']
  dist.barrier()
  gx.run(root,stage)
finally:
 dist.destroy_process_group()

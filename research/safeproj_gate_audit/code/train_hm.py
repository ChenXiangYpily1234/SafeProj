"""E2. Preserve the R8 training loop and protocol. No writes to the source tree.
Use the archived M3 step trace to decide if a matching runtime control is necessary.
A distinct bf16 proximal control is required as the archived one was FP32.
"""
import common as c
import sys,os,time,gc,hashlib
from pathlib import Path
sys.modules['torchao']=None
if os.environ.get('HM_RUNTIME')=='5.3.0':import compat_t5
sys.path.insert(0,str(c.ROOT/'training/hm_saip_opcd'))
c.checkref()
src=c.R8/'hm/train.py';base=c.D/'stage_c/e2_hm'
manifest=c.read(base/'manifest.json')
assert c.digest(base/'targets.json')==manifest['target_hash'] and c.digest(base/'planned.csv')==manifest['plan_hash']
code=src.read_text().split("if sys.argv[1]=='train':")[0]
def change(old,new):
 global code
 assert code.count(old)==1,old
 code=code.replace(old,new)
change('from load_adapter import restore','')
change('S=Path(__file__).parent','S=AUDIT_OUTPUT_DIR')
change(' torch.manual_seed(seed+rank);opt=',""" if not rank:
  init_sha=hashlib.sha256()
  for p in ps:init_sha.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
  assert not (d/'initial.json').exists(),d
  write(d/'initial.json',dict(sha=init_sha.hexdigest(),seed=seed,method=k,dtypes=sorted(set(str(p.dtype) for p in ps)),trainable=sum(p.numel() for p in ps),start=time.time(),smoke=smoke))
 torch.manual_seed(seed+rank);opt=""")
change('   assert norm>0 and spike<3 and max(hi,lo)<5',"""   if not rank and (updates==0 or (updates+1)%25==0):
    print('step',k,seed,smoke,updates+1,l,norm,time.time(),flush=True)
   assert norm>0 and spike<3 and max(hi,lo)<5""")
change("if not rank:write(d/'summary.json',dict(updates=updates", "if not rank:write(d/'summary.json',dict(end=time.time(),updates=updates")
assert 'test_seen' not in code and 'freeze8' not in code
ns=dict(__file__=str(src),AUDIT_OUTPUT_DIR=base,__name__='hm_e2_training')
exec(compile(code,str(src),'exec'),ns)
import train_three, torch, transformers, peft
train_three.WARMUP_UPDATES=10
rank=ns['rank'];dist=ns['dist']
info=dict(torch=torch.__version__,peft=peft.__version__,transformers=transformers.__version__,train_py=c.digest(src),protocol=c.digest('training/hm_saip_opcd/protocol.py'),adapters=c.digest('training/hm_saip_opcd/train_three.py'),launcher=c.digest(__file__),effective_code=c.sha(code.encode()),warmup=10,world=8)
def publish(path,obj):
 if not rank:
  if path.exists():assert c.read(path)==obj,(path,c.read(path),obj)
  else:c.dumpjson(path,obj)
 dist.barrier()
publish(base/'environment.json',info)
def train(seed,key,smoke):
 d=base/f'{key}_{seed}'/('smoke' if smoke else 'full')
 ns['train'](seed,key,smoke)
 gc.collect();torch.cuda.empty_cache()
 dist.barrier()
 ss=c.read(d/'summary.json');log=c.lines(d/'log.jsonl')
 assert ss['updates']==len(log)==(2 if smoke else 399)
 local=c.read(d/'initial.json')
 if not smoke:
  assert c.lines(d.parent/'smoke/log.jsonl')==log[:2]
  assert local['sha']==c.read(d.parent/'smoke/initial.json')['sha']
 if key=='HMBF_M4':
  assert local['sha']==c.read(base/f'HMBF_M3_{seed}/smoke/initial.json')['sha']
 refdir=c.R8/f'hm/R8_HM_ShrinkSAIP_DevRho_{seed}/full'
 ref=c.read(refdir/'summary.json');oldlog=c.lines(refdir/'log.jsonl')
 assert ss['order']==ref['order'][:len(ss['order'])] and ss['prompt']==ref['prompt']
 assert [r['lr'] for r in log]==[r['lr'] for r in oldlog[:len(log)]]
 return log,oldlog
try:
 for seed in [41,42,43]:
  smoke,archive=train(seed,'HMBF_M3',True)
  matched=smoke==archive[:2]
  report=dict(seed=seed,matched_first_two=matched,archived=archive[:2],current=smoke,train_M3=not matched,rule='Reuse archived M3 if traces are identical. Otherwise paired M3 and M4 in this runtime.')
  publish(base/f'match_{seed}.json',report)
  if not rank:print('control',report,flush=True)
  if not matched:train(seed,'HMBF_M3',False)
  for trial in [True,False]:train(seed,'HMBF_M4',trial)
 dist.barrier()
finally:
 dist.destroy_process_group()

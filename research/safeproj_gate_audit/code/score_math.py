"""E4/E2 scoring. Keep original eight logical shards, sorted lengths and 8-row batches."""
import os,sys,time,datetime
from pathlib import Path
sys.modules['torchao']=None
sys.path.insert(0,'results/math_track_c_final_closure/code')
from shared import *
import evaluator_c as ev,torch,torch.distributed as dist
from peft import PeftModel,get_peft_model_state_dict,set_peft_model_state_dict
from safetensors.torch import load_file
A=Path(os.environ['A']);assert A.parent==Path.cwd()
storage=A/'stage_c/metrics'
group=sys.argv[1];assert group.isidentifier()
roster=read(A/f'stage_c/locks/{group}.json')['jobs']
tasks=sys.argv[2:]
assert set(tasks).issubset({'PB','Math','Dev'}) and tasks
rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
torch.cuda.set_device(rank);torch.manual_seed(42);random.seed(42)
torch.backends.cuda.matmul.allow_tf32=False
torch.use_deterministic_algorithms(True)
dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=datetime.timedelta(minutes=30))
t=ev.tokenizer(ev.S);assert endpoint(t)==endpoint(ev.tokenizer(ev.T))
D=OUT/'blind'
assert sha(D/'inputs.jsonl')==read(D/'manifest.json')['sha']
blind=rows(D/'inputs.jsonl');assert len(blind)==7400
def layout(data,dev=False):
 tokens=[tokseq(ev,t,r) for r in data]
 jobs=[]
 for shard in range(8):
  ix=list(range(shard,len(data),8))
  if not dev:ix.sort(key=lambda i:len(tokens[i]))
  jobs.extend(ix[j:j+8] for j in range(0,len(ix),8))
 assert sorted(sum(jobs,[]))==list(range(len(data)))
 jobs.sort(key=lambda x:max(len(tokens[i]) for i in x)*len(x))
 return tokens,jobs[rank::world]
ds={'PB':blind[:3400],'Math':blind[3400:],'Dev':load('dev')}
seq={k:layout(ds[k],k=='Dev') for k in tasks}
base=ev.model(ev.S);peft=None
def switch(path):
 global peft
 file=path/'adapter_model.safetensors'
 if not rank:assert checksum(file)==read(path/'weights.json')['adapter']==r['adapter_sha']
 if peft is None:peft=PeftModel.from_pretrained(base,str(path),is_trainable=False)
 state=load_file(file,device='cpu')
 res=set_peft_model_state_dict(peft,state)
 actual=get_peft_model_state_dict(peft,save_embedding_layers=False)
 assert not res.unexpected_keys and actual.keys()==state.keys() and all(torch.equal(actual[k].cpu(),v) for k,v in state.items())
 return peft.get_base_model().eval()
@torch.inference_mode()
def score(m,task,f):
 tokens,subset=seq[task]
 z=np.zeros(len(tokens),dtype=np.float32)
 for u in subset:
  z[u]=ev.score(m,t,[tokens[h] for h in u]).tolist()
 assert np.isfinite(z).all()
 a=torch.from_numpy(z).cuda()
 dist.reduce(a,dst=0,op=dist.ReduceOp.SUM)
 if not rank:unique(f,a.cpu().numpy().tobytes())
 dist.barrier()
for r in roster:
 cp=Path(r['folder']);m=switch(cp)
 for task in tasks:
  f=storage/task/(r['name']+'.f32');meta=f.with_suffix('.json')
  if meta.exists():
   assert read(meta)['sha']==sha(f) and read(meta)['adapter']==r['adapter_sha'];continue
  dist.barrier();st=time.monotonic();score(m,task,f)
  if not rank:
   wall=time.monotonic()-st;h=sha(f)
   save(meta,dict(name=r['name'],task=task,n=len(ds[task]),sha=h,adapter=r['adapter_sha'],gpus=world,wall=wall,gpu_h=wall*world/3600,source=sha(Path(ev.__file__)),blind_input=sha(D/'inputs.jsonl')))
   print(task,r['name'],f.stat().st_size,wall,h,flush=True)
  dist.barrier()
dist.destroy_process_group()

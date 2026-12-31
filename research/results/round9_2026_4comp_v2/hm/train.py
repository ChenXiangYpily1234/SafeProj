import losses as r9
from load_adapter import restore
from protocol import *
import sys,os,time,random,math,gc
import torch.distributed as dist, torch.nn.functional as F
from peft import PeftModel
S=Path(__file__).parent
os.environ.update(HM_RUN_SEED='42',HM_RUN_OUT=str(S))
from train_three import adapter_model,build_scheduler
read=lambda p:json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
rank=int(os.environ['LOCAL_RANK']);dev=torch.device('cuda',rank);torch.cuda.set_device(dev)
dist.init_process_group('nccl',device_id=dev);assert dist.get_world_size()==8
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
proc=load_processor(STUDENT);ids=choice_ids(proc);text=render(proc,BASE_PROMPT)
assert ids==(2753,9454)
cache={}
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from collections import deque
pool=ThreadPoolExecutor(1)
image_pool=ThreadPoolExecutor(6)
image_cpu=lru_cache(maxsize=9000)(lambda path:open_image({'image':path}))
def prepare(batch):
 key=tuple(r['id'] for r in batch)
 if key in cache:return key,None
 images=list(image_pool.map(image_cpu,[r['image'] for r in batch]))
 return key,encode_images(proc,[text]*len(batch),images,'cpu')
def batches9(rr,smoke):
 pending=deque()
 def consume():
  b,local,f=pending.popleft()
  key,x=f.result()
  if x is not None:cache[key]=x.to(dev)
  return b,local
 for i in range(0,128 if smoke else 8500,64):
  b=rr[i:i+64];local=b[rank::8]
  pending.append((b,local,pool.submit(prepare,local)))
  if len(pending)>=6:yield consume()
 while pending:yield consume()
def logits(m,batch):
 key=tuple(r['id'] for r in batch)
 if key not in cache:
  cache[key]=encode_images(proc,[text]*len(batch),[open_image(r) for r in batch],dev)
 h=m.get_base_model().model(**cache[key],use_cache=False).last_hidden_state[:,-1]
 z=fp32_binary_head(m,h,ids).diff().flatten()
 assert z.dtype==torch.float32 and torch.isfinite(z).all()
 return z
@torch.inference_mode()
def evaluate(m,d,ds,sp):
 m.eval();rs=ds[rank::8]
 with (d/f'{sp}_{rank}.jsonl').open('x') as f:
  for i in range(0,len(rs),12):
   b=rs[i:i+12]
   for r,z in zip(b,logits(m,b).tolist(),strict=True):
    print(json.dumps(dict(image_id=r['id'],label=r['label'],logit_fp32=z,prob=1/(1+math.exp(-z)),is_truncated=False,evidence_text='')),file=f)
 dist.barrier()
def train(seed,k,smoke):
 d=S/f'{k}_{seed}'/('smoke' if smoke else 'full');d.mkdir(parents=True,exist_ok=True)
 if (d/'summary.json').exists():return
 if not smoke:assert read(d.parent/'smoke/summary.json')['updates']==2
 torch.cuda.reset_peak_memory_stats();torch.manual_seed(seed);m,ps=adapter_model(load_model(STUDENT,dev));m.gradient_checkpointing_disable()
 for p in ps:dist.broadcast(p.data,0)
 torch.manual_seed(seed+rank);opt=torch.optim.AdamW(ps,lr=5e-5,weight_decay=.01);schedule=build_scheduler(opt,399)
 rr=rows('train',labels=False);t=r9.cache('HM')
 updates=hi=lo=spike=0;orders=[];seconds=0
 for ep in range(3):
  random.Random(seed+ep).shuffle(rr);orders.append(hashlib.sha256(json.dumps([r['id'] for r in rr]).encode()).hexdigest())
  m.train();dist.barrier();start=time.monotonic()
  for b,local in batches9(rr,smoke):
   opt.zero_grad(set_to_none=True)
   z=logits(m,local);loss=r9.objective(k,z,z.new_tensor([t[r['id']] for r in local]),4).sum()/len(b)
   assert torch.isfinite(loss);loss.backward()
   g=torch.cat([p.grad.flatten() for p in ps]);dist.all_reduce(g)
   for p,v in zip(ps,g.split([p.numel() for p in ps])):p.grad=v.view_as(p)
   norm=torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True).item()
   p=z.detach().sigmoid();a=torch.stack([loss.detach(),(p>.99).sum()/len(b),(p<.01).sum()/len(b)])
   dist.all_reduce(a);l,x,y=a.tolist()
   hi=hi+1 if x>.95 else 0;lo=lo+1 if y>.95 else 0;spike=spike+1 if norm>100 else 0
   if not rank:
    with (d/'log.jsonl').open('a') as f:print(json.dumps(dict(step=updates+1,norm=norm,loss=l,high=x,low=y,lr=opt.param_groups[0]['lr'])),file=f)
   assert norm>0 and spike<3 and max(hi,lo)<5
   opt.step();schedule.step();updates+=1
   if smoke and updates==2:break
  torch.cuda.synchronize();dist.barrier();seconds+=time.monotonic()-start
  if smoke:break
  out=d/f'epoch{ep+1}'
  if not rank:
   m.save_pretrained(out,safe_serialization=True,save_embedding_layers=False)
   print(seed,k,updates,seconds,flush=True)
  dist.barrier();evaluate(m,out,rows('dev_seen'),'dev')
 r9.peak(d,rank)
 if not rank:write(d/'summary.json',dict(updates=updates,peak_bytes_rank0=torch.cuda.max_memory_allocated(),gpu_h=seconds*8/3600,order=orders,prompt=text))
 dist.barrier()
if sys.argv[1]=='train':
 for seed in [41,42,43]:
  for k in ['R9_HM_KD_'+m for m in r9.methods]:
   import train_three
   train_three.WARMUP_UPDATES=10
   for smoke in [True,False]:
    train(seed,k,smoke);gc.collect();torch.cuda.empty_cache()
if not rank:
 import subprocess
 write(S/'inventory.json',dict(available={f'{k}_{s}':None for k in ['R9_HM_KD_'+m for m in r9.methods] for s in [41,42,43]}))
 subprocess.run([sys.executable,str(S.parent/'freeze8.py'),'hm'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
dist.barrier()
cache.clear()
for name,v in read(S/'frozen_dev_thresholds.json').items():
 out=S/name/'test';out.mkdir(exist_ok=True)
 for tag,ds in [('test',read(DATA/'test_seen.json')),('unseen',read(Path('results/acl_arr_rebuttal_exp/supplement/hm1593.json')))]:
  if (out/f'{tag}_{rank}.jsonl').exists():continue
  if tag=='test' or 'm0' not in globals():m0=restore(load_model(STUDENT,dev),v['adapter']).eval()
  evaluate(m0,out,ds,tag)
 if 'm0' in globals():del m0
 torch.cuda.empty_cache()
dist.destroy_process_group()

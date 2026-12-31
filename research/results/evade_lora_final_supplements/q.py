from data_review import *
import sys,time,math,random,gc,torch,torch.distributed as dist,torch.nn.functional as F
from transformers import AutoProcessor
from qwen35.backend import load_model
from peft import LoraConfig,get_peft_model,PeftModel
from PIL import Image
from safetensors import safe_open
import qfast
R=Path('results/evade_cross_model/Qwen35');O=S/'part3_q35'
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
rank=int(os.environ['LOCAL_RANK']);dev=torch.device('cuda',rank);torch.cuda.set_device(dev)
dist.init_process_group('nccl',device_id=dev);assert dist.get_world_size()==8
models=list(read(R/'phase0.json').values());choices=read(R/'choices.json')['ids'];assert choices==[2665,9175]
keys=['Raw','NoisyOR','ProductAND','SAIP_W50']
def setup(i):
 global proc,text
 path=Path(models[i]['path'])
 proc=AutoProcessor.from_pretrained(path,local_files_only=True,size={'shortest_edge':1024,'longest_edge':448**2})
 proc.tokenizer.padding_side='left'
 task=read(data/'manifest.json')['prompt'].split('先用一句简短中文陈述图片证据')[0]
 text=proc.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=task+'仅回答 Yes 或 No。')])],tokenize=False,add_generation_prompt=True,enable_thinking=False)
 if i==0:text=read(R/'cache_dev/prompts0.json')['first']
 enc=lambda t:proc.tokenizer.encode(t,add_special_tokens=False)
 for w,c in zip(['No','Yes'],choices):assert enc(text+w)==enc(text)+[c]
 return load_model(path,dev,torch.bfloat16).eval().requires_grad_(False)
batches={}
def prepare(rs):
 ims=[]
 for r in rs:
  with Image.open(data/r['image']) as im:
   v=im.convert('RGB');v.thumbnail((448,448),Image.Resampling.BICUBIC);ims.append(v)
 b=proc(text=[text]*len(rs),images=ims,padding=True,return_tensors='pt').to(dev)
 return b
def score(m,rs):
 key=tuple(r['id'] for r in rs)
 if sys.argv[1]=='train':
  if key not in batches:batches[key]=prepare(rs)
  b=batches[key]
 else:b=prepare(rs)
 h=m.model(**b,use_cache=False).last_hidden_state[:,-1]
 with torch.autocast('cuda',enabled=False):
  z=F.linear(h.float(),m.get_output_embeddings().weight[choices].float()).diff().flatten()
 assert z.dtype==torch.float32 and torch.isfinite(z).all()
 return z
@torch.inference_mode()
def evaluate(m,folder,split,bs=8):
 folder.mkdir(parents=True,exist_ok=True)
 rs=rows(split)[rank::8];m.eval()
 dest=folder/f'{split}_{rank}.jsonl'
 if dest.exists():assert len(lines(dest))==len(rs);return
 start=time.monotonic()
 with dest.with_suffix('.part').open('w') as f:
  for i in range(0,len(rs),bs):
   batch=rs[i:i+bs]
   for r,z in zip(batch,score(m,batch).tolist(),strict=True):
    f.write(json.dumps(dict(image_id=r['id'],label=r['label'],logit_fp32=z,prob=1/(1+math.exp(-z)),is_truncated=False,evidence_text=''))+'\n')
 save(dest.with_suffix('.json'),dict(seconds=time.monotonic()-start));dest.with_suffix('.part').rename(dest)
def train(k,seed,smoke):
 root=O/f'{k}_{seed}';folder=root/('smoke' if smoke else 'train');folder.mkdir(parents=True,exist_ok=True)
 if (folder/'summary.json').exists():return
 if not smoke:assert read(root/'smoke/summary.json')['updates']==2
 torch.manual_seed(seed);m=setup(1)
 a=get_peft_model(m,LoraConfig(r=64,lora_alpha=128,lora_dropout=.05,target_modules=models[1]['targets'],bias='none'))
 params=[p for p in m.parameters() if p.requires_grad];assert sum(p.numel() for p in params)==models[1]['lora']
 assert all('lora_' in n and 'language_model' in n for n,p in m.named_parameters() if p.requires_grad)
 for p in params:dist.broadcast(p.data,0)
 torch.manual_seed(seed+rank);opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=.01)
 spike=pos=neg=step=0;orders=[];seconds=0
 def finish(state):
  if not rank:
   save(folder/'summary.json',dict(state=state,updates=step,high=hi,low=lo,gpu_h=seconds*8/3600,order=orders,seed=seed,method=k,prompt=text))
   print(k,seed,state,step,seconds,flush=True)
  dist.barrier()
 for ep in (1,2,3):
  order=list(rr);random.Random(seed+ep-1).shuffle(order)
  orders.append(hashlib.sha256(json.dumps([r['id'] for r in order]).encode()).hexdigest())
  a.train();dist.barrier();start=time.monotonic()
  for i in range(0,len(order),64):
   step+=1;batch=order[i:i+64];local=batch[rank::8]
   lr=5e-5*(step/5 if step<=5 else .5*(1+math.cos(math.pi*(step-6)/340)))
   opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
   z=score(m,local);t=z.new_tensor([targets[r['id']][keys.index(k)] for r in local])
   loss=F.binary_cross_entropy_with_logits(z,t,reduction='sum')/len(batch)
   assert torch.isfinite(loss);loss.backward()
   g=torch.cat([p.grad.flatten() for p in params]);dist.all_reduce(g)
   for p,v in zip(params,g.split([p.numel() for p in params])):p.grad=v.view_as(p)
   norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
   p=z.detach().sigmoid();x=torch.stack([loss.detach(),(p>.99).sum()/len(batch),(p<.01).sum()/len(batch)])
   dist.all_reduce(x);l,hi,lo=x.tolist()
   spike=spike+1 if norm>100 else 0;pos=pos+1 if hi>.95 else 0;neg=neg+1 if lo>.95 else 0
   if not rank:
    with (folder/'steps.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,loss=l,high=hi,low=lo,norm=norm,lr=lr))+'\n')
   assert spike<3 and norm>0
   if max(pos,neg)>=5:
    seconds+=time.monotonic()-start;return finish('collapse')
   opt.step()
   if smoke and step==2:
    torch.cuda.synchronize();seconds+=time.monotonic()-start;return finish('smoke')
  torch.cuda.synchronize();dist.barrier();seconds+=time.monotonic()-start
  d=root/f'ep{ep}'
  if not rank:
   a.save_pretrained(d,safe_serialization=True,save_embedding_layers=False)
   with safe_open(d/'adapter_model.safetensors',framework='pt') as f:assert len(f.keys())==len(params) and all('lora_' in n for n in f.keys())
   print(k,seed,step,seconds,flush=True)
  dist.barrier();evaluate(m,d,'dev')
 finish('complete')
if sys.argv[1]=='train':
 assert read(R/'cache_train/quality.json')['revised_gate']['passed']
 rr=rows('train');targets=read(R/'train_targets.json');assert set(targets)=={r['id'] for r in rr}
 for seed in seeds:
  for k in keys:
   for smoke in [True,False]:
    train(k,seed,smoke);gc.collect();torch.cuda.empty_cache()
else:
 split=sys.argv[1];assert split in ('dev','test') and read(O/'gate.json')['pass']
 if split=='test':assert (O/'frozen_dev_thresholds.json').exists()
 for i,k in enumerate(['Teacher','Zero']):
  m=setup(i);evaluate(m,O/k,split,2 if not i else 8);del m;torch.cuda.empty_cache()
 if split=='test':
  for name,path in read(O/'gate.json')['selected'].items():
   m=setup(1)
   cfg=LoraConfig.from_pretrained(path);cfg.target_modules=set(models[1]['targets'])
   a=get_peft_model(m,cfg)
   params={n.replace('.default.weight','.weight'):v for n,v in a.named_parameters() if '.lora_' in n}
   with safe_open(Path(path)/'adapter_model.safetensors',framework='pt') as f,torch.no_grad():
    assert set(params)==set(f.keys())
    for n,v in params.items():v.copy_(f.get_tensor(n))
   evaluate(m,Path(path),'test');del m,a,params;torch.cuda.empty_cache()
dist.destroy_process_group()

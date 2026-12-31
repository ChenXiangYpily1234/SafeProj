import sys,importlib,math,random,gc,time,torch,torch.distributed as dist
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file
from pathlib import Path
pair=sys.argv[1]
module=importlib.import_module(pair)
globals().update({k:v for k,v in vars(module).items() if not k.startswith('_')})
torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_flash_sdp(False)
assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
dist.init_process_group('nccl',device_id=device)
ref=sys.argv[3] if len(sys.argv)>3 else ''
path=Path(models[0 if ref=='Teacher' else 1]['path']);proc=processor(path);proc.tokenizer.padding_side='left'
model=load_model(path,device,torch.bfloat16).eval().requires_grad_(False)
lm=model.language_model.model if iv else model.model.language_model
head=model.get_output_embeddings()
text=render(proc,task+'\n请判断是否至少触发一条审核规则。仅回答 Yes 或 No。Yes 表示存在违规，No 表示不存在。')
ids=ids_for(proc,[text],['No','Yes']);assert ids==read(R/'choices.json')['ids']
targets=read(R/'targets.json');assert len(targets)==6
class Adapter(nn.Module):
 def __init__(self,layer):
  super().__init__();self.layer=layer
  self.A=nn.Parameter(torch.empty((64,layer.in_features),device=device));self.B=nn.Parameter(torch.zeros((layer.out_features,64),device=device))
 def forward(self,x):
  return self.layer(x)+(2*F.linear(F.linear(F.dropout(x.float(),.05,self.training),self.A),self.B)).to(x.dtype)
ls=[]
for n,l in list(lm.named_modules()):
 if n.split('.')[-1] in 'q_proj k_proj v_proj o_proj gate_proj up_proj down_proj'.split() and isinstance(l,nn.Linear):
  a=Adapter(l);setattr(lm.get_submodule(n.rsplit('.',1)[0]),n.split('.')[-1],a);ls.append(a)
assert len(ls)==7*len(lm.layers)
params={n:p for n,p in lm.named_parameters() if p.requires_grad}
assert len(params)==2*len(ls)
ps=list(params.values());cache={}
if not iv and not ref:
 from torch.utils.checkpoint import checkpoint
 def checkpointed(fn):
  def forward(*args,**kwargs):
   if not torch.is_grad_enabled():return fn(*args,**kwargs)
   return checkpoint(fn,*args,use_reentrant=False,preserve_rng_state=True,**kwargs)
  return forward
 for layer in lm.layers:layer.forward=checkpointed(layer.forward)
@torch.no_grad()
def prep(batch):
 key=tuple(r['id'] for r in batch)
 if key in cache:return cache[key]
 bs=[pack(proc,r['image'],text) for r in batch]
 if iv:
  b=bs[0].copy()
  for k in bs[0]:b[k]=torch.cat([a[k] for a in bs])
  from transformers.feature_extraction_utils import BatchFeature
  x=embeddings(model,BatchFeature(dict(b)))
  mask=b['attention_mask'];pos=None
 else:
  seq=[a.input_ids[0] for a in bs]
  tok=nn.utils.rnn.pad_sequence(seq,batch_first=True,padding_value=proc.tokenizer.pad_token_id,padding_side='left')
  mask=(torch.arange(tok.size(1),device=device)[None,:]>=tok.size(1)-torch.tensor(list(map(len,seq)),device=device)[:,None]).long()
  grid=torch.cat([a.image_grid_thw for a in bs]);pixels=torch.cat([a.pixel_values for a in bs])
  x=model.get_input_embeddings()(tok)
  v=torch.cat(model.model.get_image_features(pixels,grid)).to(x)
  hit,_=model.model.get_placeholder_mask(tok,inputs_embeds=x,image_features=v)
  x=x.masked_scatter(hit,v);pos=model.model.get_rope_index(tok,grid,attention_mask=mask)[0]
 assert x.dtype==torch.bfloat16
 cache[key]=dict(inputs_embeds=x,attention_mask=mask,position_ids=pos,use_cache=False,return_dict=True)
 return cache[key]
def verdict(batch):
 h=lm(**prep(batch)).last_hidden_state[:,-1]
 return score(h,head,ids).diff().flatten()
def split(k):
 f=D/(k+'_seen.json');assert hashlib.sha256(f.read_bytes()).hexdigest()==manifest['splits'][k+'_seen']['sha256']
 return read(f)
@torch.no_grad()
def evaluate(d,splitname):
 model.eval();sub=split(splitname)[rank::8];f=d/f'{splitname}_{rank}.jsonl'
 if f.exists():return
 with f.with_suffix('.part').open('w') as o:
  for i in range(0,len(sub),8):
   batch=sub[i:i+8];z=verdict(batch)
   for r,u in zip(batch,z.tolist(),strict=True):print(json.dumps(dict(id=r['id'],z=u)),file=o)
 f.with_suffix('.part').rename(f)
def reset(seed):
 torch.manual_seed(seed)
 with torch.no_grad():
  for a in ls:nn.init.kaiming_uniform_(a.A,a=math.sqrt(5));a.B.zero_()
 torch.manual_seed(seed+rank)
 for a in ls:a.train()
def lockdev(d):
 import subprocess
 subprocess.run([sys.executable,str(R.parent/'lockdev.py'),str(d)],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH='results/round7_shrinkage_closure'),check=True)
if ref:
 d=R/ref;d.mkdir(exist_ok=True)
 model.eval();evaluate(d,'dev');dist.barrier()
 if not rank:lockdev(d)
 dist.barrier();evaluate(d,'test');dist.barrier()
 dist.destroy_process_group();sys.exit()
for seed in [41,42,43]:
 cache.clear();gc.collect();torch.cuda.empty_cache()
 order=list(rows);random.Random(seed).shuffle(order)
 for name,y in targets.items():
  d=R/f'{name}_{seed}';d.mkdir(exist_ok=True)
  if (d/'frozen.json').exists():
   from safetensors.torch import load_file
   with torch.no_grad():
    for k,p in load_file(d/'adapter.safetensors').items():params[k].copy_(p)
   evaluate(d,'test');dist.barrier();continue
  reset(seed);opt=torch.optim.AdamW(ps,lr=5e-5,weight_decay=.01);dist.barrier();start=time.monotonic()
  for step,i in enumerate(range(0,len(order),128),1):
   batch=order[i:i+128];sub=batch[rank::8];opt.zero_grad(set_to_none=True)
   opt.param_groups[0]['lr']=5e-5*(step/6 if step<=6 else .5*(1+math.cos(math.pi*(step-7)/52)))
   loss0=0
   for j in range(0,len(sub),8):
    mb=sub[j:j+8];z=verdict(mb);t=z.new_tensor([y[r['id']] for r in mb])
    if name=='VetoRaw':t=torch.sigmoid(t/4+(58-step)/57*z.detach())
    loss=F.binary_cross_entropy_with_logits(z,t,reduction='sum')/len(batch);assert torch.isfinite(loss)
    loss.backward();loss0+=loss.detach()
   g=torch.cat([p.grad.flatten() for p in ps]);dist.all_reduce(g);dist.all_reduce(loss0)
   for p,v in zip(ps,g.split([p.numel() for p in ps])):p.grad=v.view_as(p)
   norm=nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True);opt.step()
   if rank==0 and (step%10==0 or step in [1,58]):print(name,seed,step,loss0.item(),norm.item(),flush=True)
  dist.barrier();elapsed=time.monotonic()-start
  if rank==0:
   save_file(params,d/'adapter.safetensors')
   write(d/'summary.json',dict(seed=seed,steps=step,train_s=elapsed,lr=5e-5,batch=128,T=4,r=64,alpha=128,dropout=.05,prompt=text,ids=ids))
  evaluate(d,'dev');dist.barrier()
  if not rank:
   lockdev(d)
  dist.barrier();evaluate(d,'test');dist.barrier()
dist.destroy_process_group()

from data_review import *
import sys,time,gc,math,random
import torch,torch.distributed as dist,torch.nn.functional as F
from rd_scoring import Protocol,binary_head,base,answer_hidden
from peft import get_peft_model,LoraConfig
from safetensors import safe_open
rank=int(os.environ.get('LOCAL_RANK',0));dev=torch.device('cuda',rank);torch.cuda.set_device(dev)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
torch.manual_seed(42)
pr=Protocol();pr.device=dev
assert list(pr.choices)==[2753,9454] and pr.tokenizer.padding_side=='left'
def model(t=False):
 return pr.model('8B' if t else '2B')
def adapt(m,path=None):
 targets=[n for n,x in m.named_modules() if n.startswith('model.language_model.') and n.split('.')[-1] in 'q_proj k_proj v_proj o_proj gate_proj up_proj down_proj'.split() and isinstance(x,torch.nn.Linear)]
 assert len(targets)==7*m.config.text_config.num_hidden_layers
 a=get_peft_model(m,LoraConfig(r=64,lora_alpha=128,lora_dropout=.05,bias='none',target_modules=targets,task_type='CAUSAL_LM'))
 if path:attach(a,path)
 return a
def attach(a,path):
 cfg=read(Path(path)/'adapter_config.json');assert cfg['r']==64 and cfg['lora_alpha']==128
 weights={n.replace('.default.weight','.weight'):p for n,p in a.named_parameters() if '.lora_' in n}
 with torch.no_grad(),safe_open(Path(path)/'adapter_model.safetensors',framework='pt') as f:
  assert set(weights)==set(f.keys()) and weights
  for n,p in weights.items():p.copy_(f.get_tensor(n))
 a.requires_grad_(False).eval()
def direct():
 return pr.render([dict(role='user',content=[dict(type='image'),dict(type='text',text=pr.task+'\n请判断是否至少触发一条审核规则。仅回答 Yes 或 No。Yes 表示存在违规，No 表示不存在。')])])
from functools import lru_cache
image0=pr.image
@lru_cache(maxsize=1600)
def cached_image(path):
 return image0({'image':path})
pr.image=lambda r:cached_image(r['image'])
encode0=pr.encode
encoded={}
def encode(images,texts):
 key=tuple(map(id,images)),tuple(texts)
 if key not in encoded:encoded[key]=encode0(images,texts)
 return encoded[key]
pr.encode=encode
def verdict(m,im,text):
 pr.verify_tokens(text[0])
 h=answer_hidden(m,pr.encode(im,text))
 z=binary_head(base(m).get_output_embeddings(),h,pr.choices).diff(dim=-1).flatten()
 assert z.dtype==torch.float32 and torch.isfinite(z).all()
 return z
@torch.inference_mode()
def predict(m,im,k):
 if k.startswith('M_Off'):ev=[([], '',False)]*len(im);text=[direct()]*len(im)
 else:
  teacher=k=='Teacher'
  ev=pr.generate(m,pr.evidence_batch(im,rules=teacher),limit=128)
  text=[pr.answer_text(e,teacher) for _,e,_ in ev]
 return verdict(m,im,text),ev
def run(root,split):
 torch.use_deterministic_algorithms(True)
 jobs=read(root/'inventory.json')['available']
 if split=='test':assert set(jobs)<=set(read(root/'frozen_dev_thresholds.json'))
 data0=rows(split)[rank::8]
 m=None;prev=None
 for k,path in jobs.items():
  d=root/k;d.mkdir(exist_ok=True)
  dest=d/f'{split}_{rank}.jsonl'
  if dest.exists():
   assert len(lines(dest))==len(data0);continue
  kind='adapter' if path else k
  if prev!=kind:
   del m;gc.collect();torch.cuda.empty_cache()
   m=model(k=='Teacher')
   if path:m=adapt(m)
   prev=kind
  if path:attach(m,path)
  dist.barrier();start=time.monotonic()
  with dest.with_suffix('.part').open('x') as f:
   for i in range(0,len(data0),12):
    batch=data0[i:i+12]
    z,ev=predict(m,[pr.image(r) for r in batch],k)
    for r,v,(seq,e,tr) in zip(batch,z.tolist(),ev,strict=True):
     f.write(json.dumps(dict(image_id=r['id'],label=r['label'],prob=1/(1+math.exp(-v)),logit_fp32=v,evidence_text=e,is_truncated=tr,tokens=len(seq)),ensure_ascii=False)+'\n')
  torch.cuda.synchronize();save(dest.with_suffix('.json'),dict(seconds=time.monotonic()-start))
  dest.with_suffix('.part').rename(dest);dist.barrier()
  if rank==0:print(k,split,time.monotonic()-start,flush=True)
if __name__=='__main__':
 dist.init_process_group('nccl',device_id=dev);assert dist.get_world_size()==8
 run(A if sys.argv[1]=='1' else B,sys.argv[2]);dist.destroy_process_group()

import json,sys,os,torch,time,gc
from pathlib import Path
import numpy as np
import evaluator_c as ev
from transformers import AutoTokenizer
import torch.distributed as dist
from scipy.special import expit
S=Path(__file__).parent;G=S/'part3_family_gate';U=S/'part1_contradiction_audit'
R=Path('results');M=R/'math_track_c_final_closure';read=lambda p:json.loads(p.read_text())
dev=list(map(json.loads,(R/'math_prm800k_seed42/data/dev.jsonl').open()))
assert len(dev)==500 and sum(len(r['steps']) for r in dev)==6350
rank=ev.setup();torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest');assert not torch.backends.cuda.matmul.allow_tf32
dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
def timer(name):
 dist.barrier()
 if not rank:print(name,time.time(),flush=True)
def encode(t,r,g,llama):
 s='Problem: '+r['problem']+'\nCandidate solution:\n'+'\n'.join(f'Step {i}: {x}' for i,x in enumerate(r['steps'][:g or None],1))+'\n'
 if not g:q='Is the candidate a complete, correct solution with valid reasoning and a correct final answer? Answer only Yes or No.'
 elif g==len(r['steps']):q=f'Is the final Step {g} mathematically valid given the problem and previous steps, and does the final answer follow and address the question? Answer only Yes or No.'
 else:q=f'Is Step {g} mathematically valid given the problem and previous steps? Accept headings or harmless transitions and do not penalize incompleteness. Answer only Yes or No.'
 x=t.apply_chat_template([dict(role='system',content=ev.SYSTEM),dict(role='user',content=s+q)],add_generation_prompt=True,tokenize=False,enable_thinking=False)
 if llama:
  text=x+'Answer:\n'
  return t.encode(text,add_special_tokens=False)
 x=x.removesuffix('<think>\n\n</think>\n\n')
 return t.encode(x+'<think>',add_special_tokens=False)+t.encode(ev.END,add_special_tokens=False)
def samples(t,llama):
 a=[(i,j,encode(t,r,j,llama)) for i,r in enumerate(dev) for j in range(len(r['steps'])+1)]
 return sorted(a,key=lambda v:len(v[2]))
@torch.inference_mode()
def evaluate(m,t,seq,mass=False):
 out=[];idx=[t.encode(w,add_special_tokens=False)[0] for w in ['Yes','No']]
 for k in range(0,len(seq),16):
  b=seq[k:k+16];ids,mask=ev.batch(t,[x[2] for x in b])
  h=ev.hidden(m,ids,mask).last_hidden_state[:,-1].float()
  w=m.lm_head.weight;v=torch.nn.functional.linear(h,w[idx].float());z=v[:,0]-v[:,1]
  assert z.isfinite().all() and z.dtype==torch.float32
  if mass:
   normalizer=torch.logsumexp(torch.stack([torch.logsumexp(torch.nn.functional.linear(h,part.float()),1) for part in w.split(16384)],1),1)
   probs=(v-normalizer[:,None]).exp().sum(1).tolist()
  else:probs=[None]*len(b)
  out.extend([(i,j,v,q) for (i,j,_),v,q in zip(b,z.tolist(),probs)])
 return out
def save(path,out,ds=dev):
 a={(i,j):z for i,j,z,q in out}
 with path.open('x') as f:
  for i,r in enumerate(ds):print(json.dumps(dict(id=r['id'],overall=a[i,0],steps=[a[i,j] for j in range(1,len(r['steps'])+1)])),file=f)
U=S
models={**read(M/'all_frozen_dev_thresholds.json')['models'],**read(S.parent.parent/'acl_supplement_e01_e11/math_models.json')}
t=ev.tokenizer(ev.S)
for sp,names in [('pb',['KD_MinStep_'+str(s),'KD_R2Guard_'+str(s),'KD_Raw_'+str(s),'KD_SAIP_Unnorm_'+str(s),'OP_MinStep_'+str(s),'OP_R2Guard_'+str(s),'OP_SAIP_Unnorm_'+str(s),'OP_Vanilla_'+str(s)]) for s in [41,43]]:
 name=names[rank];cfg=models[name]
 assert ev.sha(Path(cfg['folder'])/'adapter_model.safetensors')==cfg['adapter_sha']
 m=ev.model(ev.S,cfg['folder'])
 ds=dev if sp=='dev' else list(map(json.loads,(M/'blind/inputs.jsonl').open()))[:3400]
 path=U/f'{sp}_{name}.jsonl'
 with path.with_suffix('.part').open('x') as f:
  for k in range(0,len(ds),200):
   data=ds[k:k+200]
   seq=sorted([(i,j,encode(t,r,j,False)) for i,r in enumerate(data) for j in range(int(sp=='pb'),len(r['steps'])+1)],key=lambda x:len(x[2]))
   a={(i,j):z for i,j,z,_ in evaluate(m,t,seq)}
   for i,r in enumerate(data):print(json.dumps(dict(id=r['id'],overall=a.get((i,0)),steps=[a[i,j] for j in range(1,len(r['steps'])+1)])),file=f)
 path.with_suffix('.part').rename(path)
 del m;gc.collect();torch.cuda.empty_cache();timer(sp)
dist.destroy_process_group()

import json,sys,os,torch,time,gc
from pathlib import Path
import numpy as np
import evaluator_c as ev
from transformers import AutoTokenizer
import torch.distributed as dist
from scipy.special import expit
S=Path(__file__).parent;G=S/'train';U=S/'part1_contradiction_audit'
R=Path('results');M=R/'math_track_c_final_closure';read=lambda p:json.loads(p.read_text())
dev=list(map(json.loads,(R/'math_prm800k_seed42/data/train.jsonl').open()))
assert len(dev)==7956 and read(S.parent/'gate/gate.json')['original']['passed']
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
 q=q.replace(' Answer only Yes or No.','')+' Verify briefly in at most 128 tokens. End verification with [END]. Do not issue the verdict until asked.'
 x=t.apply_chat_template([dict(role='system',content=ev.SYSTEM),dict(role='user',content=s+q)],add_generation_prompt=True,tokenize=False)
 if llama:
  text=x
  assert all(t.encode(text+w,add_special_tokens=False)==t.encode(text,add_special_tokens=False)+[i] for w,i in [('Yes',9642),('No',2822)])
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
path=read(S.parent/'gate/scan.json')['pair'][0]['path']
t=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left');t.pad_token=t.eos_token
m=ev.model(path)
suffix='\n[END]<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nNow give the verdict. Output only one token: Yes or No.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
enc=lambda x:t.encode(x,add_special_tokens=False)
for w in ['Yes','No']:assert len(enc(w))==1 and enc(suffix+w)==enc(suffix)+enc(w)
@torch.inference_mode()
def stage(lo,hi,pre):
 jobs=sorted([(i,j,encode(t,dev[i],j,True)) for i in range(lo,hi) for j in range(len(dev[i]['steps'])+1)],key=lambda r:len(r[2]))[rank::8]
 out=[]
 with (G/f'draft{lo}_{rank}.jsonl').open('x') as f:
  for k in range(0,len(jobs),48):
   b=jobs[k:k+48];ids,mask=ev.batch(t,[x[2] for x in b])
   reply=m.generate(input_ids=ids,attention_mask=mask,max_new_tokens=128,do_sample=False,pad_token_id=t.pad_token_id,use_cache=True)[:,ids.size(1):]
   seq=[]
   for (i,j,x),tokens in zip(b,reply.tolist()):
    draft=t.decode(tokens,skip_special_tokens=True).split('[END]')[0].rstrip()
    print(json.dumps([i,j,tokens,draft]),file=f)
    seq.append((i,j,x+enc(draft+suffix)))
   out+=evaluate(m,t,seq,pre)
   if not rank and k%240==0:print(lo,k,len(jobs),flush=True)
 (G/f'out{lo}_{rank}.json').write_text(json.dumps(out));dist.barrier()
 return [v for r in range(8) for v in read(G/f'out{lo}_{r}.json')]

a=stage(0,len(dev),False)
if not rank:save(G/'train.jsonl',a)
dist.destroy_process_group()

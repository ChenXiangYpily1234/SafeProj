import json,sys,os,torch,time,gc
from pathlib import Path
import numpy as np
import evaluator_c as ev
from transformers import AutoTokenizer
import torch.distributed as dist
from scipy.special import expit
S=Path(__file__).parent;G=S/'gate';U=S/'part1_contradiction_audit'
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
 x=t.apply_chat_template([dict(role='system',content=ev.SYSTEM),dict(role='user',content=s+q+' Output a single token: Yes or No. Do not add any spaces, explanation or punctuation.')],add_generation_prompt=True,tokenize=False,enable_thinking=False)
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
def llama():
 timer('llama')
 path=read(G/'scan.json')['pair'][0]['path']
 t=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left');t.pad_token=t.eos_token
 m=ev.model(path)
 jobs=samples(t,True)[rank::8];out=evaluate(m,t,[x for x in jobs if x[0]<50],True)
 (G/f'mass{rank}.json').write_text(json.dumps(out));dist.barrier()
 allrows=[r for i in range(8) for r in read(G/f'mass{i}.json')]
 a=[np.mean([r[3] for r in allrows if bool(r[1])==flag]) for flag in [False,True]]
 if not rank:
  print('mass',a,flush=True);(G/'mass.json').write_text(json.dumps(dict(overall=a[0],steps=a[1],passed=bool(min(a)>=.95))))
 if min(a)>=.95:
  out+=evaluate(m,t,[x for x in jobs if x[0]>=50]);(G/f'dev{rank}.json').write_text(json.dumps(out));dist.barrier()
  if not rank:save(G/'dev.jsonl',[r for i in range(8) for r in read(G/f'dev{i}.json')])
 timer('llama_end')
def math():
 timer('math')
 name=['ZeroShot','OP_Vanilla_42','OP_ProductAND_42','OP_MinStep_42','OP_SAIP_Unnorm_42','KD_Raw_42','KD_R2Guard_42','KD_SAIP_Unnorm_42'][rank]
 cfg=read(M/'all_frozen_dev_thresholds.json')['models'][name]
 if cfg['folder']:assert ev.sha(Path(cfg['folder'])/'adapter_model.safetensors')==cfg['adapter_sha']
 t=ev.tokenizer(ev.S);m=ev.model(ev.S,cfg['folder'])
 assert [t.encode(x)[0] for x in ['Yes','No']]==[9454,2753]
 jobs=samples(t,False)
 assert all(p==ev.prompt(t,dev[i],'direct')+t.encode(ev.END) for i,j,p in jobs if j==0)
 save(U/('Math_'+name+'.jsonl'),evaluate(m,t,jobs))
 timer('math_end')
if 'gate' in sys.argv:llama()
gc.collect();torch.cuda.empty_cache()
if 'math' in sys.argv:math()
dist.destroy_process_group()

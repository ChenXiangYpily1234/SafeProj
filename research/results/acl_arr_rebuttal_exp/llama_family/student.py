import json,torch
from pathlib import Path
from transformers import AutoTokenizer
def llama_init(ev):
 ev.S=json.loads((Path(__file__).parent.parent/'gate/scan.json').read_text())['pair'][1]['path']
 t=AutoTokenizer.from_pretrained(ev.S,local_files_only=True,padding_side='left');t.pad_token=t.eos_token
 assert [t.encode(w,add_special_tokens=False) for w in ['Yes','No']]==[[9642],[2822]]
 def head(m,t,h):
  v=torch.nn.functional.linear(h.float(),m.lm_head.weight[[9642,2822]].float())
  assert v.dtype==torch.float32 and not torch.backends.cuda.matmul.allow_tf32
  return v[:,0]-v[:,1]
 ev.head=head
 return t
def tok_llama(ev,t,r):
 s='Problem: '+r['problem']+'\nCandidate solution:\n'+'\n'.join(f'Step {i}: {x}' for i,x in enumerate(r['steps'],1))+'\n'
 q='Is the candidate a complete, correct solution with valid reasoning and a correct final answer? Answer only Yes or No.'
 text=t.apply_chat_template([dict(role='system',content=ev.SYSTEM),dict(role='user',content=s+q)],add_generation_prompt=True,tokenize=False)
 enc=lambda x:t.encode(x,add_special_tokens=False)
 x=enc(text)
 assert all(enc(text+w)==x+[i] for w,i in [('Yes',9642),('No',2822)])
 return x

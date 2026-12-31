from protocol import *
import os,sys,time
import torch.nn.functional as F
pair='Qwen25VL';d=Path('results/hm_cross_model_lora')/pair
iv=pair=='InternVL25'
rank=int(os.environ['LOCAL_RANK']);dev=torch.device('cuda',rank)
torch.cuda.set_device(rank);torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
info=list(json.loads((d/'phase0.json').read_text()).values())
prompts=json.loads(Path('results/hm_direct_iv3_supplements/iv/time0.json').read_text())['prompts']
assert prompts[0]==OVERALL_PROMPT
if iv:from internvl.backend import Processor,load_model,embeddings
else:
 from transformers import AutoProcessor
 if pair=='Qwen35':from qwen35.backend import load_model
 else:
  from transformers import Qwen2_5_VLForConditionalGeneration
  def load_model(path,device,dtype):return Qwen2_5_VLForConditionalGeneration.from_pretrained(path,dtype=dtype,device_map={'':device},local_files_only=True)
def setup(i):
 global proc,ids,model
 p=Path(info[i]['path'])
 proc=Processor(p) if iv else AutoProcessor.from_pretrained(p,local_files_only=True,size={'shortest_edge':1024 if pair=='Qwen35' else 3136,'longest_edge':448**2})
 proc.tokenizer.padding_side='left'
 if iv:proc.chat_template=proc.chat_template.rstrip('\n')+'\n'
 ids=[info[i]['tokenizer'][-1][a] for a in ('No','Yes')]
 enc=lambda x:proc.tokenizer.encode(x,add_special_tokens=False)
 for t in prompts+[BASE_PROMPT]:
  for w,j in zip(['No','Yes'],ids):assert enc(fmt(t)+w)==enc(fmt(t))+[j]
 model=load_model(p,dev,torch.bfloat16).eval().requires_grad_(False)
def fmt(t):
 if iv:return proc.chat_template.replace('{prompt}',t)
 return proc.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=t)])],tokenize=False,add_generation_prompt=True,enable_thinking=False)
def score(rs,t,mass=False):
 if iv:
  b=proc.encode(DATA,rs,dev,None,t)
  h=model.language_model.model(inputs_embeds=embeddings(model,b),attention_mask=b.attention_mask,use_cache=False).last_hidden_state[:,-1]
 else:
  b=proc(text=[fmt(t)]*len(rs),images=[open_image(r) for r in rs],padding=True,return_tensors='pt').to(dev)
  h=model.model(**b,use_cache=False).last_hidden_state[:,-1]
 head=model.get_output_embeddings()
 v=F.linear(h.float(),head.weight[ids].float(),None if head.bias is None else head.bias[ids].float())
 assert v.dtype==torch.float32 and torch.isfinite(v).all()
 z=v.diff().flatten()
 if not mass:return z
 den=torch.logsumexp(F.linear(h.float(),head.weight.float(),None if head.bias is None else head.bias.float()),1)
 return z,(v.logsumexp(1)-den).exp()

if __name__=='__main__':
 assert json.loads((Path(__file__).parent/'hm_gate.lock.json').read_text())['data']['released']
 if (Path(__file__).parent/f'hm/train{rank}.json').exists():sys.exit(0)
 setup(0)
 rs=rows('train',labels=False)[rank::8]
 out=[]
 with torch.inference_mode():
  for j in range(0,len(rs),1):
   batch=rs[j:j+1]
   y,p=[score(batch,t) for t in prompts]
   out.extend(zip([r['id'] for r in batch],y.tolist(),p.tolist(),strict=True))
 with (Path(__file__).parent/f'hm/train{rank}.json').open('x') as f:json.dump(out,f)

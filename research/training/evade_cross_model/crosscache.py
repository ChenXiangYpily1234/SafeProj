import os,sys,json,time,hashlib,copy,string
from pathlib import Path
import torch
from PIL import Image
from torch.nn.functional import linear
pair,stage=sys.argv[1:3]
iv=pair=='InternVL3_14B'
R=Path('results/evade_cross_model')/pair
D=Path('../datasets/evade-bench')
def read(p):return json.loads(p.read_text())
def write(p,x):p.with_suffix('.tmp').write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False));p.with_suffix('.tmp').replace(p)
rank=int(os.environ['LOCAL_RANK'])
assert int(os.environ['WORLD_SIZE'])==8 and stage in ('mass','dev','train')
torch.backends.cudnn.allow_tf32=False;torch.cuda.set_device(rank);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
device=torch.device('cuda',rank)
models=list(read(R/'phase0.json').values())
manifest=read(D/'manifest.json')
split='train' if stage=='train' else 'dev_seen'
if stage=='train':assert read(R/'gate.json')['passed']
p=D/(split+'.json')
assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest['splits'][split]['sha256']
rows=read(p)
assert len(rows)==(7332 if stage=='train' else 500)
rules=Path('results/evade_opcd_inference_2048/prompts/policy_library.txt').read_text()
task=manifest['prompt'].split('先用一句简短中文陈述图片证据')[0]
if iv:from internvl.backend import Processor,load_model,embeddings
else:
 from transformers import AutoProcessor
 from transformers import Qwen2_5_VLForConditionalGeneration
 def load_model(path,device,dtype):
  return Qwen2_5_VLForConditionalGeneration.from_pretrained(path,dtype=dtype,device_map={'':device},local_files_only=True)
def processor(path):
 if iv:return Processor(path)
 return AutoProcessor.from_pretrained(path,local_files_only=True,size={'shortest_edge':256*28*28,'longest_edge':768*768},min_pixels=256*28*28,max_pixels=768*768)
def render(proc,text):
 if iv:return proc.chat_template.replace('{prompt}',text).rstrip('\n')+'\n'
 return (proc.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=text)])],tokenize=False,add_generation_prompt=True,enable_thinking=False))
def pack(proc,path,text):
 with Image.open(D/path) as img:
  rgb=img.convert('RGB')
 if iv:
  w,h=rgb.size
  best=float('inf')
  for a,b in sorted([(i,j) for i in range(1,5) for j in range(1,5) if i*j<=4],key=lambda t:t[0]*t[1]):
   diff=abs(w/h-a/b)
   if diff<best or (diff==best and w*h>.5*448**2*a*b):nx,ny,best=a,b,diff
  scaled=rgb.resize((448*nx,448*ny))
  tiles=[scaled.crop((448*i,448*j,448*(i+1),448*(j+1))) for j in range(ny) for i in range(nx)]
  if len(tiles)>1:tiles.append(rgb.resize((448,448)))
  full=text.replace('<image>','<img>'+'<IMG_CONTEXT>'*(proc.image_tokens*len(tiles))+'</img>')
  batch=proc.tokenizer(full,return_tensors='pt')
  from transformers.feature_extraction_utils import BatchFeature
  return BatchFeature(dict(batch,pixel_values=torch.stack([proc.transform(t) for t in tiles]))).to(device)
 return proc(text=[text],images=[rgb],return_tensors='pt').to(device)
def forward(model,b,use_cache):
 if iv:return model.language_model.model(inputs_embeds=embeddings(model,b),attention_mask=b.attention_mask,use_cache=use_cache,return_dict=True)
 return model.model(**b,use_cache=use_cache,return_dict=True)
def score(h,head,ids):
 with torch.autocast('cuda',enabled=False):
  out=linear(h.float(),head.weight[ids].float(),None if head.bias is None else head.bias[ids].float())
  assert out.dtype==torch.float32 and torch.isfinite(out).all()
  return out
def probe_texts(proc,words):
 base=task+'\n完整平台规则如下：\n'+rules+'\n'
 events=['判断是否至少触发一条审核规则。']+[f'仅判断规则 {i} 是否触发。遵循其适用和豁免条件，其他规则违规不代表本条违规。' for i in string.ascii_uppercase[:24]]
 return [render(proc,base+x+f'仅回答 {words[1]} 或 {words[0]}。') for x in events]
def ids_for(proc,texts,words):
 enc=lambda x:proc.tokenizer.encode(x,add_special_tokens=False)
 ids=[]
 for w in words:
  v=enc(texts[0]+w)[-1]
  assert all(enc(t+w)==enc(t)+[v] for t in texts)
  ids.append(v)
 return ids
def branch_cache(past,n):
 if iv:return tuple(tuple(t.expand(n,-1,-1,-1) for t in l) for l in past)
 out=copy.copy(past);out.layers=[]
 for layer in past.layers:
  l=copy.copy(layer)
  if hasattr(l,'conv_states'):
   for key in ('conv_states','recurrent_states'):
    setattr(l,key,{k:t.repeat_interleave(n,0) for k,t in getattr(l,key).items()})
  else:l.batch_repeat_interleave(n)
  out.layers.append(l)
 return out
def probes(model,proc,image,texts,ids):
 common=os.path.commonprefix(texts).rsplit('\n',1)[0]+'\n'
 tok=proc.tokenizer
 enc=lambda s:tok.encode(s,add_special_tokens=False)
 start=enc(common)
 full=[enc(t) for t in texts]
 while not all(f[:len(start)]==start for f in full):start.pop()
 b=pack(proc,image,texts[0])
 prefix=b.input_ids.shape[1]-len(full[0])+len(start)
 assert prefix>256 and b.input_ids[0,prefix:].tolist()==full[0][len(start):]
 for name in ('input_ids','attention_mask','mm_token_type_ids'):
  if name in b:b[name]=b[name][:,:prefix]
 initial=forward(model,b,True)
 suffix=[f[len(start):] for f in full]
 outputs=[]
 for j in range(0,25,8 if not iv else 25):
  seq=suffix[j:j+(8 if not iv else 25)];n=len(seq)
  lengths=torch.tensor(list(map(len,seq)),device=device)
  x=torch.nn.utils.rnn.pad_sequence([torch.tensor(t,device=device) for t in seq],batch_first=True,padding_value=tok.pad_token_id)
  mask=(torch.arange(prefix+x.size(1),device=device)[None,:]<prefix+lengths[:,None]).long()
  pos=torch.arange(prefix,prefix+x.size(1),device=device)[None,:].expand(n,-1)
  if not iv:pos=pos+initial.rope_deltas.reshape(1,1)
  llm=model.language_model.model if iv else model.model.language_model
  h=llm(input_ids=x,attention_mask=mask,position_ids=pos,past_key_values=branch_cache(initial.past_key_values,n),use_cache=True,return_dict=True).last_hidden_state
  logits=score(h[torch.arange(n,device=device),lengths-1],model.get_output_embeddings(),ids)
  outputs.extend(logits.diff().flatten().tolist())
 return outputs
@torch.inference_mode()
def main():
 out=R/('mass' if stage=='mass' else 'cache_'+stage);out.mkdir(exist_ok=True)
 idx=1 if stage=='mass' and rank>=4 else 0
 path=Path(models[idx]['path']);proc=processor(path)
 model=load_model(path,device,torch.bfloat16).eval().requires_grad_(False)
 head=model.get_output_embeddings()
 if stage=='mass':
  data={}
  for words in [('No','Yes'),('否','是')]:
   ts=probe_texts(proc,words) if idx==0 else [render(proc,task+f'仅回答 {words[1]} 或 {words[0]}。')]
   ids=ids_for(proc,ts,words);mass=[]
   for r in rows[:50][rank%4::4]:
    h=forward(model,pack(proc,r['image'],ts[0]),False).last_hidden_state[:,-1]
    top=score(h,head,ids).logsumexp(-1)
    norm=torch.stack([linear(h.float(),w.float()).logsumexp(-1) for w in head.weight[:len(proc.tokenizer)].split(8192)]).logsumexp(0)
    mass.append((top-norm).exp().item())
   data[words[1]]=dict(ids=ids,mass=mass)
  write(out/f'{rank}.json',data);return
 choice=read(R/'choices.json');ts=probe_texts(proc,choice['words']);ids=ids_for(proc,ts,choice['words']);assert ids==choice['ids']
 write(out/f'prompts{rank}.json',dict(first=ts[0],last=ts[-1],ids=ids))
 torch.cuda.synchronize();t=time.monotonic()
 file=out/f'{rank}.jsonl'
 done=[json.loads(x)['id'] for x in file.read_text().splitlines()] if file.exists() else []
 assert done==[r['id'] for r in rows[rank::8][:len(done)]]
 timer=out/f'time{rank}.json'
 prev=read(timer)['seconds'] if timer.exists() else 0
 with file.open('a',buffering=1) as f:
  for j,r in enumerate(rows[rank::8]):
   if j<len(done):continue
   z=probes(model,proc,r['image'],ts,ids)
   assert len(z)==25
   f.write(json.dumps(dict(id=r['id'],z=z),allow_nan=False)+'\n')
   write(timer,dict(seconds=prev+time.monotonic()-t))
   if j%20==0:print(rank,j,time.monotonic()-t,flush=True)
 torch.cuda.synchronize();write(out/f'time{rank}.json',dict(seconds=prev+time.monotonic()-t))
if __name__=='__main__':main()

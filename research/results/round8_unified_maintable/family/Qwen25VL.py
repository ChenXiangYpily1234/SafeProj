import os,sys,json,time,hashlib,copy,string
from pathlib import Path
import torch
from PIL import Image
from torch.nn.functional import linear
pair,stage=sys.argv[1:3]
iv=pair=='InternVL3_14B'
R=Path(__file__).parent/pair
D=Path('../datasets/evade-bench')
def read(p):return json.loads(p.read_text())
def write(p,x):p.with_suffix('.tmp').write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False));p.with_suffix('.tmp').replace(p)
rank=int(os.environ['LOCAL_RANK'])
assert int(os.environ['WORLD_SIZE'])==8 and stage in ('mass','dev','train')
torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.cuda.set_device(rank);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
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

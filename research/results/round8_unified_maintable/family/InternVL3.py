import os,sys,json,time,hashlib,copy,string
from pathlib import Path
import torch
from PIL import Image
from torch.nn.functional import linear
pair,stage=sys.argv[1:3]
iv=pair=='InternVL3'
R=Path(__file__).parent/pair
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
 from qwen35.backend import load_model,strip_default_thinking
def processor(path):
 if iv:return Processor(path)
 return AutoProcessor.from_pretrained(path,local_files_only=True,size={'shortest_edge':1024,'longest_edge':448**2})
def render(proc,text):
 if iv:return proc.chat_template.replace('{prompt}',text).rstrip('\n')+'\n'
 return (proc.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=text)])],tokenize=False,add_generation_prompt=True,enable_thinking=False))
def pack(proc,path,text):
 with Image.open(D/path) as img:
  rgb=img.convert('RGB');rgb.thumbnail((448,448),Image.Resampling.BICUBIC)
 if iv:
  full=text.replace('<image>','<img>'+'<IMG_CONTEXT>'*proc.image_tokens+'</img>')
  batch=proc.tokenizer(full,return_tensors='pt')
  from transformers.feature_extraction_utils import BatchFeature
  return BatchFeature(dict(batch,pixel_values=proc.transform(rgb).unsqueeze(0))).to(device)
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

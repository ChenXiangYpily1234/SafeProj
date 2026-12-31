from base import *
import ast,types,itertools
from transformers import AutoTokenizer
assert os.environ['CUDA_VISIBLE_DEVICES']==''
def take(f,names):
 return '\n'.join(ast.unparse(n) for n in ast.parse(f.read_text()).body if getattr(n,'name','') in names or isinstance(n,ast.Assign) and getattr(n.targets[0],'id','') in names)
model=Path(js(C.parent/'phase0_audit.json')['models']['pairs'][0][0]);assert model.name=='Qwen3-8B'
t=AutoTokenizer.from_pretrained(model,local_files_only=True,padding_side='left')
cc=take(C/'c_cache.py',['SYSTEM','CONTEXT','MIDDLE','FINAL','WHOLE','user','SUFFIX'])+'\n'+take(C/'workflow.py',['endpoint'])
c=types.ModuleType('protocol');exec(cc,c.__dict__)
enc=lambda s:t.encode(s,add_special_tokens=False)
llama=distill=False
src=O/'teacher.py';exec(take(src,['prompt']))
suffix=c.endpoint(t);assert suffix==[151668,27,9217,397] and enc('</think>')==[151668]
assert [enc(s) for s in ['Yes','No']]==[[9454],[2753]]
data=list(map(json.loads,itertools.islice(open(B/'inputs.jsonl'),3400)))
hol={v['i']:v for f in (O/'PB512').glob('overall*.json') for v in js(f)}
for i,row in enumerate(data):assert len(prompt(row,0))==hol[i]['prompt']
dev=list(map(json.loads,open('results/math_prm800k_seed42/data/dev.jsonl')))
idx=read(V/'dev_index.csv');assert [a['id'] for a in dev]==[a['id'] for a in idx]
hist={}
for sub in ['new','pilot']:
 for f in (V/sub).glob('steps*.json'):
  for v in js(f):
   if v['cap']==512:hist[v['i'],v['j']]=v
assert len(hist)==6350
for i,row in enumerate(dev):
 for g in range(1,len(row['steps'])+1):
  assert len(prompt(row,g))==hist[i,g]['prompt'],(i,g)
for old in [Path('training/saip3/teacher.py'),Path('training/saip5/teacher.py')]:
 scope=dict(globals());exec(take(old,['prompt']),scope)
 for row in dev[:10]:
  for g in (1,len(row['steps'])):assert prompt(row,g)==scope['prompt'](row,g)
print('verified original 3400 holistic + 6350 dev prefix lengths and template ids',flush=True)
decoder=src.read_text().split('def now():',1)[1].split('@torch.inference_mode()\ndef main():')[0]
decoder='def now():'+decoder
decoder=decoder.replace('result.append(dict(**','result.append(dict(stop=("cap" if n==cap else "think" if drafts[ix][n]==151668 else "eos"),**')
decoder=decoder.replace('full=torch.nn.functional.linear(hidden.float(),weight)','').replace('mass=(logit.logsumexp(1)-full.logsumexp(1)).exp()','mass=torch.ones_like(z)').replace('mass=ma,','')
decoder=decoder.replace('for start in range(0,B,8):','for start in range(0,B,8):')
helpers=take(C/'evaluator.py',['batch'])+'\n'+next(ast.unparse(n) for n in ast.parse((C/'c_cache.py').read_text()).body if isinstance(n,ast.Assign) and 'locked.hidden' in ast.unparse(n.targets[0]))
(D/'engine.txt').write_text(helpers+'\n'+decoder)
conf=dict(model=str(model),weights_and_tokenizer=sha(D/'model.sha256'),template=digest((cc+take(src,['prompt'])).encode()),engine=sha(D/'engine.txt'),decoder_source=sha(src),suffix=suffix,pair=[9454,2753],vocab=len(t),eos=t.eos_token_id,cap=512,backbone='BF16',readout='FP32 two rows',tf32=False,greedy=True,dev_prefixes=6350,pb_holistic=3400)
write('config.json',conf)
tasks=[];seq=[]
for i,r in enumerate(data):
 for g in range(1,len(r['steps'])+1):
  tokens=prompt(r,g)
  fingerprint=digest(np.array(tokens,'<i4').tobytes())
  tasks.append(dict(i=i,sample_id=r['id'],g=g,G=len(r['steps']),prefix_sha256=fingerprint,length=len(tokens)))
  seq.append(tokens)
assert len(tasks)==25697
write('index.json',tasks)
order=sorted(range(len(tasks)),key=lambda j:len(seq[j]))
parts=[order[:24]];a=[]
for j in order[24:]:
 if a and (len(a)>=96 or (len(a)+1)*(len(seq[j])+768)>178000):parts.append(a);a=[]
 a.append(j)
if a:parts.append(a)
(D/'prompts').mkdir(exist_ok=True);(D/'shards').mkdir(exist_ok=True)
for j,part in enumerate(parts):
 f=D/'prompts'/f'{j:04d}.npz'
 np.savez(f,indices=part,lengths=[len(seq[k]) for k in part],ids=np.concatenate([np.asarray(seq[k],dtype=np.int32) for k in part]))
write('plan.json',dict(parts=parts,config=sha(D/'config.json'),index=sha(D/'index.json'),max_prompt=max(map(len,seq)),n=len(tasks)))
print(len(parts),max(map(len,seq)))

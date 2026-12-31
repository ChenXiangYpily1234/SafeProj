import os
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import json,hashlib,random,re,unicodedata,sys
from collections import Counter,defaultdict
from pathlib import Path
from rapidfuzz import process,fuzz
from tokenizers import Tokenizer
root=Path(__file__).resolve().parents[2]
D=root.parent/'datasets'
O=root/'results/math_prm800k_seed42/data'
O.mkdir(exist_ok=True)
assert not (O/'manifest.json').exists()
def sha(b):return hashlib.sha256(b).hexdigest()
def key(s):
 s=unicodedata.normalize('NFKC',s).casefold()
 s=re.sub(r'\\(?:left|right|displaystyle|!|,|;|:|quad|qquad|\[|\]|\(|\))','',s)
 return re.sub(r'[\s$\u200b]','',s).replace('\\dfrac','\\frac').replace('\\tfrac','\\frac')
def h(s):return sha(s.encode())
def write(name,rows):
 b=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows).encode()
 (O/name).write_bytes(b)
 return sha(b)
def rows(path):return list(map(json.loads,path.open()))
# Stream only the leading problem string into the JSON decoder. Discard remaining bytes.
blind=[]
with (D/'math-500/test.jsonl').open('rb') as stream:
 for line in stream:
  m=re.match(rb'^\s*\{\s*"problem"\s*:\s*("(?:[^"\\]|\\.)*")',line)
  assert m
  blind.append(key(json.loads(m[1])))
assert len(blind)==500 and all(blind)
H=set(map(h,blind))
tab={}; verified={}; groups=defaultdict(list); rejected=Counter(); sources={}
for split,f in [('train','first_error_sft/data/train'),('dev','joint/data/dev')]:
 path=D/'prm800k'/f'{split}.jsonl'
 sources[str(path)]=sha(path.read_bytes())
 assert sources[str(path)]==json.loads((path.parent/'manifest.json').read_text())['splits'][split]['sha256']
 for i,r in enumerate(rows(path)):tab[f'{split}-{i}']=r
 path=root/f'diagnostics/math_verification_{f}.jsonl'
 sources[str(path)]=sha(path.read_bytes())
 for x in rows(path):
  uid='train-'+str(x['source_index']) if split=='train' else x['id']
  r=tab[uid]
  assert uid not in verified and x['problem']==r['problem'] and '\n\n'.join(x['steps'])==r['solution']
  assert -1<=x['first_error']<len(x['steps']) and int(x['first_error']==-1)==x['label']
  verified[uid]=x
assert len(verified)==7574 and len(tab)==8500
tokenizer=Tokenizer.from_file(str(root.parent/'models/Qwen3-VL-2B-Instruct/tokenizer.json'))
for uid,r in tab.items():
 k=key(r['problem'])
 if h(k) in H:rejected['exact']+=1;continue
 if process.extractOne(k,blind,scorer=fuzz.ratio,score_cutoff=95):rejected['near']+=1;continue
 steps=verified[uid]['steps'] if uid in verified else r['solution'].split('\n\n')
 if not k or not steps or not all(x.strip() for x in steps) or '<|' in str(r):rejected['format']+=1;continue
 if len(tokenizer.encode(r['problem']+'\n'+'\n'.join(f'Step {i}: {s}' for i,s in enumerate(steps,1))).ids)>3584:rejected['length']+=1;continue
 groups[k].append(dict(id=uid,group=h(k),problem=r['problem'],steps=steps))
rng=random.Random(42)
pool=[k for k,g in groups.items() if {verified[x['id']]['label'] for x in g if x['id'] in verified}=={0,1}]
rng.shuffle(pool)
pool.sort(key=lambda k:-min(5,sum(x['id'] in verified for x in groups[k])))
dev=[]; selected=[]
for k in pool:
 if len(dev)>=500:break
 if process.extractOne(k,selected,scorer=fuzz.ratio,score_cutoff=95):continue
 g=[x for x in groups[k] if x['id'] in verified]
 if len(dev)+len(g)>800:continue
 selected.append(k);dev.extend(g)
train=[]
for k,g in groups.items():
 if k in selected:rejected['unlabeled_dev_siblings']+=sum(x['id'] not in verified for x in g);continue
 if process.extractOne(k,selected,scorer=fuzz.ratio,score_cutoff=95):rejected['near_dev']+=len(g);continue
 train.extend(g)
rng.shuffle(train);rng.shuffle(dev)
def stats(a):
 y=[verified[x['id']]['label'] for x in a if x['id'] in verified]
 return dict(n=len(a),questions=len(set(x['group'] for x in a)),labels_known=len(y),positive=sum(y),step_counts=Counter(len(x['steps']) for x in a),buckets=Counter('1-5' if len(x['steps'])<=5 else '6-10' if len(x['steps'])<=10 else '11+' for x in a))
tr,dv=({x['group'] for x in a} for a in (train,dev))
counts=[len(tr&dv),len(tr&H),len(dv&H)]
print(stats(train),stats(dev),rejected,counts,flush=True)
assert not any(counts) and 7000<=len(train)<=8000 and 500<=len(dev)<=800 and 120<=len(selected)<=250
assert len(train)+len(dev)+sum(rejected.values())==8500
files={s+'.jsonl':write(s+'.jsonl',a) for s,a in [('train',train),('dev',dev),('blind_hashes',sorted(H))]}
files['annotations.jsonl']=write('annotations.jsonl',[dict(id=k,label=x['label'],first_error=x['first_error'],annotation_id=x['id']) for k,x in verified.items()])
m=dict(source_sha256=sources,matched=len(verified),seed=42,train=stats(train),dev=stats(dev),excluded=rejected,heldout_unique=len(H),intersections=counts,normalization='NFKC casefold whitespace and TeX formatting removal; RapidFuzz ratio >=95 excluded across splits',label='first_error == -1, no independent answer check',bon='variable N, mixed groups only; no Best-of-8',sha256=files,script=sha(Path(__file__).read_bytes()))
(O/'manifest.json').write_text(json.dumps(m,indent=2))

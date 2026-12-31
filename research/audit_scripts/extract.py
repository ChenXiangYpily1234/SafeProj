"""Source readers used by recover.py. No original code is invoked."""
from plan import *
from labels import ix
from metrics_cpu import *
import os,collections,random,traceback
def absolute(p):return str((P/p).resolve())
def fmt(v):return json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def writejl(f,a):
 f=Path(f);f.parent.mkdir(parents=True,exist_ok=True)
 with f.open('w',encoding='utf8',newline='') as out:
  for v in a:out.write(fmt(v)+'\n')
def raw(f,n=500):
 b=Path(f).read_bytes();assert len(b)==4*n,(f,len(b))
 z=np.frombuffer(b,'<f4').astype('f8');assert np.isfinite(z).all()
 return z
def verify_log(r):
 if r['seed']=='ref':return dict(warmup='',total_steps=0,order_sha256='',log_sha256='',summary_sha256='')
 p=Path(r['train']);log=jl(p/'log.jsonl');v=js(p/'summary.json');ds=r['dataset'];n=248 if ds==PB else 58 if ds==EV else 399
 assert len(log)==n and [v['step'] for v in log]==list(range(1,n+1))
 assert v.get('steps',v.get('updates'))==n and not v.get('reason')
 assert all(np.isfinite(x['loss']) and np.isfinite(x['lr']) and not x.get('guard') for x in log)
 warm=round(5e-5/log[0]['lr']);assert warm in (6,10)
 if ds==PB:
  assert all((v['seed'],v['method'])==(r['seed'],r['tag']) for v in log)
  ids=list(range(7956));batch=[]
  for ep in range(2):
   random.Random(r['seed']+ep).shuffle(ids)
   for j in range(0,7936,64):batch.append(digest(fmt(ids[j:j+64]).encode()))
  assert [v['batch_sha256'] for v in log]==batch and v['order']==digest(fmt(batch).encode())
 elif ds==EV:
  assert v['seed']==r['seed'] and v['updates']==58 and v['warmup']==warm==6 and v['T']==4 and v['rollouts']==0
 else:
  assert warm==(6 if r['tag'] in ('SAIP','Raw') else 10)
  assert len(v['order'])==3
 return dict(warmup=warm,total_steps=n,order_sha256=v['order'] if type(v['order'])==str else '|'.join(v['order']),log_sha256=sha(p/'log.jsonl'),summary_sha256=sha(p/'summary.json'))
def vision(p,s,gold):
 # Prefer merged historical JSONL, check independently against all present rank shards.
 merged=p/(s+'_predictions.jsonl');shards=[p/f'{s}_{i}.jsonl' for i in range(8)]
 groups=[]
 if merged.exists():groups.append([merged])
 if any(f.exists() for f in shards):groups.append(shards)
 assert groups,(p,s)
 arr=[];saved=[]
 for fs in groups:
  records=[];mapping={};files=[]
  for f in fs:
   a=jl(f);files.append(f)
   for i,v in enumerate(a):
    k=str(v['image_id']);mapping[k]=(str(f.name),i+1);records.append(v)
  idx=ix(records,'image_id')
  assert set(idx)==set(x['sample_id'] for x in gold) and len(idx)==len(gold)
  ordered=[idx[x['sample_id']] for x in gold]
  assert all(a['label']==b['ground_truth'] for a,b in zip(ordered,gold,strict=True))
  assert all(not a.get('evidence_text','') for a in ordered)
  z=np.array([v['logit_fp32'] for v in ordered],dtype='<f8');prob=np.array([v['prob'] for v in ordered],dtype='<f8')
  assert np.array_equal(z,z.astype('<f4')) and np.isfinite(z).all()
  assert np.isfinite(prob).all() and (prob>=0).all() and (prob<=1).all() and np.max(abs(prob-expit(z)))<1e-12
  if arr:
   assert np.array_equal(z,arr[0][0]) and np.array_equal(prob,arr[0][1])
  arr.append((z,prob,mapping));saved.extend(files)
 return (*arr[0],saved,groups[0])
def mark(cp,step,z,y,method,r):
 p=check(y,z,len(y))
 return dict(run_id=r['run_id'],checkpoint=absolute(cp),step=step,selected=int(r['step']==step),rule=method,n=len(y),auroc=float(roc_auc_score(y,z)),brier=float(np.mean((p-y)**2)),margin_sha256_f32=digest(z.astype('<f4').tobytes()))
def vision_load(r,golds,checks):
 dev,test=golds;y=np.array([x['ground_truth'] for x in dev])
 cp=Path(r['cp']);dv=Path(r['dev']);te=Path(r['test'])
 a=vision(dv,'dev',dev);b=vision(te,r['ts'],test)
 cand=[];f=r['freeze']
 if r['seed']!='ref':
  if r['dataset']!=EV:
   assert dv==cp and dv.name==f"epoch{r['step']//133}"
   for j in [1,2,3]:
    q=cp.parent/f'epoch{j}';v=a if q==dv else vision(q,'dev',dev)
    cand.append((q,j*133,v[0],v[3]))
    checks.append(mark(q,133*j,v[0],y,'max Dev AUROC, earlier tie',r))
   assert max(checks,key=lambda v:(v['auroc'],-v['step']))['step']==r['step']
  else:
   assert cp==dv/'train' and te==dv and r['step']==58
   checks.append(mark(cp,58,a[0],y,'fixed step 58',r))
 if not r['tag'].startswith(('R8_','R9_')):
  zpath=B/'history'/f"{r['task']}_{r['name']}.npz"
  with np.load(zpath,allow_pickle=False) as z:
   assert np.array_equal(z['dev'],a[0]) and np.array_equal(z[r['sp']],b[0])
 else:assert rel(f['adapter'])==cp
 return a,b,cand
def teacher(part,n):
 dev=part=='dev'
 files=sorted((R/'saip_round3/pilot').glob('overall*.json'))+sorted((R/'saip_round3/new').glob('overall*.json')) if dev else sorted((B/'PB512').glob('overall*.json'))
 by={};src={}
 for f in files:
  for j,v in enumerate(js(f)):
   if dev and v['cap']!=512:continue
   i=v['i'];assert v['cap']==512 and v['rep']==v['j']==0 and i not in by
   by[i]=v['z'];src[i]=(str(f),j)
 assert sorted(by)==list(range(n));z=np.array([by[i] for i in range(n)],dtype=float)
 assert np.array_equal(z,z.astype('f4')) and np.isfinite(z).all()
 return z,None,src,files,files
def asvector(z,p,more=()):return z,None,None,[p,*more],[p]
def math_load(r,golds,checks):
 y=np.array([v['ground_truth'] for v in golds[0]])
 if r['tag']=='Teacher512':return teacher('dev',500),teacher('test',3400),[]
 dv=Path(r['dev']);te=Path(r['test'])
 if r['tag']=='ZeroShot':
  assert sha(dv)==js(dv.parent/'dev.json')['sha'] and sha(te)==js(te.parent/'metrics.json')['sha']
  return asvector(raw(dv),dv),asvector(raw(te,7400)[:3400],te),[]
 f=r['freeze'];cp=Path(r['cp']);cand=[];base=Path(r['base']);name=r['name']
 assert sha(base/'freeze.csv')==(base/'dev.lock').read_text().strip()
 assert f['adapter']==js(cp/'weights.json')['adapter'] and int(f['seed'])==r['seed'] and f['method']==r['tag']
 assert f['name']==name and cp.parent.parent.name=='KD_'+name
 for j in STEPS:
  q=cp.parent/f'step{j}';p=q/'dev.f32';doc=js(q/'dev.json')
  assert sha(p)==doc['sha'] and doc['n']==500 and js(q/'weights.json')['step']==j
  z=raw(p)
  hits=np.flatnonzero(4*z==np.rint(4*z))
  assert len(hits)==doc['grid_hits'] and bool(len(np.unique(z))/len(z)>=.995 and len(hits)/len(z)<.0001)==doc['passed']
  if j==r['step']:assert doc['passed']
  sz=[q/f'score{i}.f32' for i in range(8)]
  for i,x in enumerate(sz):assert np.array_equal(raw(x,len(z[i::8])),z[i::8])
  rec=mark(q,j,z,y,'min Dev Brier, earlier tie',r);rec['adapter_sha256_declared']=js(q/'weights.json')['adapter'];rec['dev_sha256']=doc['sha'];rec['evaluator_sha256']=doc.get('evaluator')
  rec.update(source_qa_pass=doc['passed'],grid_hits=len(hits),grid_examples='|'.join(golds[0][i]['sample_id']+'='+str(z[i]) for i in hits))
  checks.append(rec);cand.append((q,j,z,[p,*sz]))
 sel=min(checks,key=lambda h:(h['brier'],h['step']))
 assert sel['step']==int(f['step'])==r['step'] and abs(sel['brier']-float(f['dev']))<1e-13
 assert dv==cp/'dev.f32' and cp.name==f"step{r['step']}"
 a=raw(dv);b=raw(te,3400);extra=[]
 if base==A:
  assert np.array_equal(a,raw(A/'Dev'/(name+'.f32')))
  if not r['tag'].startswith('R7_'):
   reg=next(v for v in read(A/'registry.csv') if v['name']==name and v['task']=='PB')
   assert sha(te)==reg['sha']==sha(reg['source']);extra.append(Path(reg['source']))
 if (base==A and not r['tag'].startswith('R7_')) or r['tag']=='S9':
  s=next(t for t in read(R6/'selection.csv') if t['method']==r['tag'] and int(t['seed'])==r['seed'] and t['rule']=='best')
  assert int(s['step'])==r['step'] and rel(s['folder'])==cp and sha(s['file'])==sha(te)
  if r['tag'].startswith('S'):
   h=next(v for v in read(R5/'formal_freeze.csv') if v['name']=='formal_'+name)
   assert h['adapter']==f['adapter'] and int(h['step'])==r['step'] and rel(h['folder'])==cp
 with np.load(G/'predictions'/(('R9__' if base==C else 'PB__')+name+'.npz'),allow_pickle=False) as ar:
  assert np.array_equal(ar['dev'],a) and np.array_equal(ar['test'],b)
 return asvector(a,dv),asvector(b,te,extra),cand

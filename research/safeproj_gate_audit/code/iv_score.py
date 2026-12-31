"""Offline-only InternVL inference using the original T21 score and prompt functions.
The check action compares all archived Raw Dev logits before retraining decisions.
"""
from iv_prepare import *
import iv_runtime
import time,torch,gc
from safetensors import safe_open
rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
def setup(pair):
 os.environ.update(EVADE_IV_PAIR=pair,EVADE_WORLD=str(world),EVADE_ABLATION_METHOD='RawKD',EVADE_ABLATION_SEED='41')
 code=entry.read_text().split('    params = [p for p in adapter.parameters()')[0]
 assert code.count('dist.init_process_group("nccl", device_id=device)')==1
 code=code.replace('dist.init_process_group("nccl", device_id=device)','')
 s=code.index('def main():');t=code.index('    model = load_model(',s)
 code=code[:s]+'def create():\n'+code[t:]+'    return adapter\n'
 ns={'__name__':'iv_score','__file__':str(entry.resolve())}
 exec(compile(code,str(entry),'exec'),ns);model=ns['create']().eval().requires_grad_(False)
 params={k.replace('.default.weight','.weight'):p for k,p in model.named_parameters() if '.lora_' in k}
 return ns,model,params
def attach(cp,params):
 with safe_open(cp/'adapter_model.safetensors',framework='pt',device='cpu') as f,torch.no_grad():
  assert set(f.keys())==set(params)
  for k,p in params.items():
   x=f.get_tensor(k);assert x.shape==p.shape and x.dtype==p.dtype and torch.isfinite(x).all()
   p.copy_(x)
def run(pair,jobs,cmd):
 ns,model,params=setup(pair)
 choices=ns['choices'];prompt=ns['prompt_for'](None)
 assert ns['PAIR']==pair and list(choices)==read(R/'evade_cross_model'/pair/'choices.json')['ids']
 print('ready',rank,pair,choices,flush=True)
 for job in jobs:
  if job['pair']!=pair:continue
  if cmd=='eval' and job['training']=='REUSED':
   # Dev and Test for these exact weights were already scored before training.
   assert (base/pair/'raw_test'/('RawKD_'+str(job['seed']))/'verified_0.json').is_file()
   continue
  cp=Path(job['source']);name=job['method']+'_'+str(job['seed'])
  out0=base/pair/{'check':'check_raw','raw':'raw_test','eval':'evaluation'}[cmd]/name
  if cmd=='raw':
   checks=base/pair/'check_raw'/name
   for i in range(read(checks/'verified_0.json')['world']):
    prev=read(checks/f'verified_{i}.json')
    assert prev['sha']==job['sha'] and prev['parts']['dev']['different']==0
    assert prev['parts']['dev']['digest']==digest(checks/f'dev_{i}.jsonl')
  out0.mkdir(exist_ok=True,parents=True)
  meta=out0/f'verified_{rank}.json'
  if meta.exists():
   val=read(meta);assert val['world']==world and val['sha']==job['sha']
   for sp,v in val['parts'].items():assert digest(out0/f'{sp}_{rank}.jsonl')==v['digest']
   continue
  if rank==0:assert digest(cp/'adapter_model.safetensors')==job['sha']
  attach(cp,params)
  p0=time.monotonic();memo=dict(rank=rank,world=world,source=rel(cp),sha=job['sha'],start=time.time(),prompt_sha=sha(prompt.encode()),choices=list(choices),parts={})
  for sp in {'check':['dev'],'raw':['test'],'eval':['dev','test']}[cmd]:
   ds=gold('EVADE',sp);assert list(map(lambda a:str(a['id']),ds))==readids('EVADE',sp)
   val=[];p1=time.monotonic()
   with torch.inference_mode():
    for row in ds[rank::world]:
     z=float(ns['score'](model,ns['pack'](row,prompt)).cpu())
     val.append(dict(image_id=str(row['id']),label=int(row['label']),logit_fp32=z,prob=float(expit(z))))
   p=out0/f'{sp}_{rank}.jsonl';payload=''.join(json.dumps(r)+'\n' for r in val)
   if p.exists():assert p.read_text()==payload
   else:p.open('x').write(payload)
   mm=dict(n=len(val),digest=digest(p),time=time.monotonic()-p1)
   if sp=='dev':
    prev={str(r['image_id']):r['logit_fp32'] for r in lines(job['dev'])}
    assert set(prev)==set(readids('EVADE',sp))
    delta=[abs(r['logit_fp32']-prev[r['image_id']]) for r in val]
    mm.update(different=sum(x>0 for x in delta),max_abs=max(delta),mae=np.mean(delta))
   memo['parts'][sp]=mm
   print('score',pair,name,sp,rank,mm,flush=True)
  memo['elapsed']=time.monotonic()-p0;memo['end']=time.time()
  dumpjson(meta,memo)
if __name__=='__main__':
 checkref();check();cmd=sys.argv[1];assert cmd in ('check','raw','eval')
 rs=read(base/'raw_checkpoints.json') if cmd!='eval' else read(base/'selected.json')['jobs']
 for pair in PAIRS:
  if len(sys.argv)>2 and pair not in sys.argv[2:]:continue
  run(pair,rs,cmd)
  gc.collect();torch.cuda.empty_cache()

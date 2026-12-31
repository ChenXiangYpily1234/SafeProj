"""Close the last isolated HM Qwen3.5 inference gap without training a single new student.
One image at a time per the frozen T21 Raw code. Re-score Dev for runtime drift.
No use of the unmatched second prompt as a SINGLE projection.
"""
from samples import *
from datetime import datetime,timezone
import math
root=R/'hm_cross_model_lora/Qwen35'
src=Path('training/hm_cross_model_lora/qrun_ablation.py')
prompts=R/'hm_direct_iv3_supplements/iv/time0.json'
place=D/'stage_c/hm35_raw'
lock=place/'protocol.json'
splits=['dev','test','unseen']
fam='T21RawHM35'
def bind():
 q=next(x for x in table(D/'gate_audit.csv') if x['setting']=='HM_Qwen35')
 assert float(q['A'])==float(q['C'])==0
 rows=[]
 for seed in SEEDS:
  name='RawKD_'+str(seed);uid='T21Qwen35__'+name
  r=next(x for x in table(D/'inventory.csv') if x['uid']==uid and x['split']=='dev')
  assert r['method']=='RawKD' and r['target_vector_hash']==q['Prox_train_sha256_f32']
  cp=Path(r['checkpoint_path']);summary=read(cp/'summary.json')
  assert summary['seed']==seed and summary['updates']==133 and summary['world_size']==7 and summary['method']=='RawKD'
  weight=cp/'adapter_model.safetensors'
  assert digest(weight)==r['adapter_sha256']
  assert Path(read(cp/'adapter_config.json')['base_model_name_or_path']).resolve()==Path(read(root/'phase0.json')['Qwen3.5-2B']['path']).resolve()
  rows.append(dict(name=name,uid=uid,seed=seed,source=rel(cp),weight_sha256=r['adapter_sha256'],dev_file=r['prediction_path'],dev_sha=digest(r['prediction_path']),target_hash=r['target_vector_hash']))
 plan=dict(scope='post hoc endpoint-only. Raw in HM Qwen3.5, both methods choose 0. No matched projection Full. No claims of comparative benefit, no screening of Test outcomes.',jobs=rows,indices={s:ihash(readids('HM',s)) for s in splits},training_script=digest(src),student=digest(root/'phase0.json'),prompts_sha=digest(prompts),scoring_script=digest(__file__),budget='three frozen historical adapters, one Dev, seen, unseen pass each. No optimizer and no selection. Pin batch size 1 as archived; shard images over 8 ranks.',metrics='raw Brier, AUROC, AP, macro F1 using original Dev role, ECE15, Platt Brier, paired original Dev drift',version=digest(D/'code/compat_t5.py'))
 if not lock.exists() and sys.argv[1]=='plan':dumpjson(lock,dict(timestamp=datetime.now(timezone.utc).isoformat(),**plan))
 orig=read(lock);assert all(orig[k]==val for k,val in plan.items())
 return orig
def score():
 import ast,compat_t5,time,torch
 from transformers import AutoProcessor
 from peft import LoraConfig,get_peft_model
 from safetensors import safe_open
 from PIL import Image
 sys.path.append(str(ROOT/'training/hateful_memes'))
 from qwen35.backend import load_model
 spec=read(lock)
 assert spec['scoring_script']==digest(__file__) and digest(src)==spec['training_script']
 assert digest(prompts)==spec['prompts_sha'] and digest(root/'phase0.json')==spec['student']
 torch.set_grad_enabled(False);torch.manual_seed(42)
 torch.backends.cuda.matmul.allow_tf32=False
 rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
 torch.cuda.set_device(rank);device=torch.device('cuda',rank)
 student=read(root/'phase0.json')['Qwen3.5-2B'];path=Path(student['path']);prompt=read(prompts)['prompts'][0]
 processor=AutoProcessor.from_pretrained(path,local_files_only=True,size={'shortest_edge':1024,'longest_edge':448**2})
 processor.tokenizer.padding_side='left';choices=[2665,9175]
 ns=dict(DATA=HM,torch=torch,device=device,processor=processor,prompt=prompt,choices=choices,Image=Image)
 tree=ast.parse(src.read_text());tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in ['image','render','pack','score']]
 assert len(tree.body)==4
 exec(compile(tree,str(src),'exec'),ns)
 text=ns['rendered']=ns['render']();encode=lambda t:processor.tokenizer(t,add_special_tokens=False).input_ids
 for k,tok in zip(('No','Yes'),choices):assert encode(text+k)==encode(text)+[tok]
 model=load_model(path,device,torch.bfloat16).eval()
 a=get_peft_model(model,LoraConfig(r=64,lora_alpha=128,lora_dropout=.05,target_modules=student['targets'],bias='none')).eval().requires_grad_(False)
 params={n.replace('.default.weight','.weight'):v for n,v in a.named_parameters() if '.lora_' in n}
 assert sum(v.numel() for v in params.values())==student['lora']
 print('ready',rank,compat_t5.tr.__version__,torch.__version__,flush=True)
 for sp in splits:
  ds=gold('HM',sp)
  assert [str(i['id']) for i in ds]==readids('HM',sp) and spec['indices'][sp]==ihash(readids('HM',sp))
  for j in spec['jobs']:
   cp=Path(j['source'])/'adapter_model.safetensors';name=j['name']
   d=place/'scores'/name;d.mkdir(parents=True,exist_ok=True)
   inx=d/f'{sp}_{rank}.jsonl';meta=inx.with_suffix('.json')
   if meta.is_file():
    h=read(meta);assert h['sha256']==digest(inx) and h['protocol']==digest(lock) and h['weight']==j['weight_sha256']
    continue
   assert not inx.exists()
   t=time.monotonic()
   if rank==0:assert digest(cp)==j['weight_sha256']
   with safe_open(cp,framework='pt') as f:
    assert set(f.keys())==set(params)
    for key,v in params.items():
     x=f.get_tensor(key);assert v.shape==x.shape and v.dtype==x.dtype and torch.isfinite(x).all()
     v.copy_(x)
   zs=[]
   with torch.inference_mode():
    for row in ds[rank::world]:
     z=float(ns['score'](a,[row])[0].cpu())
     zs.append(dict(image_id=row['id'],label=int(row['label']),logit_fp32=z,prob=float(expit(z))))
   elapsed=time.monotonic()-t
   with inx.open('x') as f:
    for row in zs:print(json.dumps(row),file=f)
   dumpjson(meta,dict(sha256=digest(inx),rank=rank,weight=j['weight_sha256'],n=len(zs),protocol=digest(lock),seconds=elapsed,torch=torch.__version__,transformers=compat_t5.tr.__version__))
   print(sp,name,rank,len(zs),elapsed,flush=True)
def summarize():
 spec=bind();sources=[];out1=[]
 for j in spec['jobs']:
  m=j['name'];d=place/'scores'/m;pp={}
  for sp in splits:
   pp[sp]=[d/f'{sp}_{i}.jsonl' for i in range(8)]
   for i,p in enumerate(pp[sp]):
    a=read(p.with_suffix('.json'));assert a['rank']==i and a['sha256']==digest(p) and a['protocol']==digest(lock) and a['weight']==j['weight_sha256']
  sources.append(Source(fam,'HM',m,Path(j['source']),pp,'EVAL_ONLY',note='HM Qwen3.5 isolated Raw evaluation. Torch reference kernel. No matching Full or independent holdout.'))
 collect(sources,'hm35_isolated')
 db=recs()
 for j in spec['jobs']:
  name=j['name'];uid=fam+'__'+name
  old,new=zget(j['uid'],'dev'),zget(uid,'dev');delta=abs(old-new)
  for sp in splits:
   r=db[uid,sp]
   out1.append(dict(setting='HM_Qwen35',uid=uid,seed=j['seed'],split=sp,n=r['n'],checkpoint=j['source'],sha=j['weight_sha256'],dev_changed=np.count_nonzero(delta),dev_mean_abs=delta.mean(),dev_max_abs=delta.max(),dev_Brier_delta=float(db[uid,'dev']['Brier'])-float(db[j['uid'],'dev']['Brier']),**{k:r[k] for k in METRICS},status='EVAL_ONLY',comparison='M5 = M6 = Raw. Only Raw; no Full claim'))
 dump('checks/hm35_raw_eval.csv',out1)
 for sp in splits:print(sp,'Brier',np.mean([float(r['Brier']) for r in out1 if r['split']==sp]))
if __name__=='__main__':
 checkref()
 if sys.argv[1]=='plan':print(bind()['timestamp'],digest(lock))
 elif sys.argv[1]=='eval':score()
 elif sys.argv[1]=='results':summarize()
 else:raise ValueError(sys.argv[1])

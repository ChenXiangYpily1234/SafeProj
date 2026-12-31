from matrix import *
from protocol import *
import torch,os,gc,math,torch.distributed as dist
from peft import PeftModel
from safetensors import safe_open
rank=int(os.environ['LOCAL_RANK']);dev=torch.device('cuda',rank);torch.cuda.set_device(dev)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
dist.init_process_group('nccl',device_id=dev);torch.manual_seed(42+rank)
U=Path(__file__).parent/'hm1593';U.mkdir(exist_ok=True);rr=read(U.parent/'hm1593.json');assert len(rr)==1593 and len({r['id'] for r in rr})==1593
jobs=[(route,k,v) for route in ['OP','KD'] for k,v in matrix('HM',route)[0].items()]
assert len(jobs)==43
def attach(m,path):
 cfg=read(Path(path)/'adapter_config.json');assert cfg['r']==64 and cfg['lora_alpha']==128
 weights={n.replace('.default.weight','.weight'):p for n,p in m.named_parameters() if '.lora_' in n}
 with torch.no_grad(),safe_open(Path(path)/'adapter_model.safetensors',framework='pt') as f:
  assert set(weights)==set(f.keys()) and weights
  for n,p in weights.items():p.copy_(f.get_tensor(n))
with torch.no_grad():
 for src in [TEACHER,STUDENT]:
  m=load_model(src,dev).eval().requires_grad_(False);proc=load_processor(src);ids=choice_ids(proc)
  for route,k,v in sorted(jobs,key=lambda x:x[1].lower() not in ('teacher','zero')):
   if (src==TEACHER)!=(k.lower()=='teacher'):continue
   folder=U/(route+'_'+k);folder.mkdir(exist_ok=True);file=folder/f'test_{rank}.jsonl'
   if file.exists():continue
   if k.lower() not in ('teacher','zero'):
    path=v['adapter'];digest=v.get('sha',v.get('weights_sha256'))
    if digest and not rank:assert sha256(Path(path)/'adapter_model.safetensors')==digest
    if not isinstance(m,PeftModel):m=PeftModel.from_pretrained(m,path,is_trainable=False).eval()
    attach(m,path)
   dist.barrier()
   with file.with_suffix('.tmp').open('w') as f:
    for i in range(0,len(rr[rank::8]),12):
     b=rr[rank::8][i:i+12];images=[open_image(r) for r in b]
     if route=='OP' and src==STUDENT:
      trail=generate_evidence(m,proc,encode_images(proc,[render(proc,evidence_prompt())]*len(b),images,dev))
      txt=[render(proc,BASE_PROMPT,evidence=x[1]) for x in trail]
     else:txt=[render(proc,OVERALL_PROMPT if route=='OP' else BASE_PROMPT)]*len(b)
     z=score_next(m,encode_images(proc,txt,images,dev),ids)
     for r,x in zip(b,z.tolist(),strict=True):print(json.dumps(dict(image_id=r['id'],label=r['label'],logit_fp32=x,prob=1/(1+math.exp(-x)))),file=f)
   file.with_suffix('.tmp').rename(file)
   if not rank:print(route,k,flush=True)
  del m;gc.collect();torch.cuda.empty_cache()
dist.destroy_process_group()

"""Independent paired Table 17 retrospective scoring of frozen student checkpoints only.
Use the archived setup (i=1), image preprocessing, prompt, choices and logit function.
Original FLA distribution is absent, so run Torch's reference kernel and quantify drift.
"""
import os,sys,ast,time
from q35_select import *
import compat_t5
import torch
import torch.nn.functional as F
from transformers import AutoProcessor
from peft import get_peft_model,LoraConfig
from safetensors import safe_open
from PIL import Image
sys.path.append('training/hateful_memes')
from qwen35.backend import load_model
def rows(sp):return gold('EVADE',sp)
def score_all():
 checkref()
 assert sys.argv[1]=='eval';frozen=read(lock);source=s/'q.py'
 assert digest(source)==frozen['protocol_hash'] and digest(q/'gate.json')==frozen['gate_hash']
 assert not read(q/'gate.json')['pass']
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.set_grad_enabled(False);torch.manual_seed(42)
 rank=int(os.environ.get('LOCAL_RANK',0));world=int(os.environ.get('WORLD_SIZE',1))
 assert world in (1,2,4,8)
 torch.cuda.set_device(rank)
 model_info=list(read(cf/'phase0.json').values());assert Path(model_info[1]['path']).name=='Qwen3.5-2B'
 choices=read(cf/'choices.json')['ids'];assert choices==[2665,9175]
 ns=dict(globals(),models=model_info,choices=choices,dev=torch.device('cuda',rank),data=EV,R=cf,batches={})
 tree=ast.parse(source.read_text());tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('setup','prepare','score')]
 assert len(tree.body)==3
 exec(compile(tree,str(source),'exec'),ns)
 m=ns['setup'](1);assert next(m.parameters()).dtype==torch.bfloat16
 cfg=LoraConfig.from_pretrained(frozen['jobs'][0]['model'],local_files_only=True)
 cfg.target_modules=set(model_info[1]['targets'])
 a=get_peft_model(m,cfg).eval().requires_grad_(False)
 params={n.replace('.default.weight','.weight'):v for n,v in a.named_parameters() if '.lora_' in n}
 assert sum(p.numel() for p in params.values())==model_info[1]['lora']
 print('Q35 eval ready',rank,world,compat_t5.tr.__version__,torch.__version__,flush=True)
 # All Dev vectors are produced before Test under the same frozen lock, no changes to the protocol.
 for sp in ('dev','test'):
  ds=rows(sp)
  assert [str(i['id']) for i in ds]==readids('EVADE',sp)
  assert ihash(readids('EVADE',sp))==frozen[sp+'_order']
  for j in frozen['jobs']:
   p0=time.monotonic()
   assert ns['text']==read(j['training_log'])['prompt']
   cp=Path(j['model'])/'adapter_model.safetensors';d=base/'scores'/j['name']
   d.mkdir(parents=True,exist_ok=True)
   if rank==0:assert digest(cp)==j['sha']
   with safe_open(cp,framework='pt') as f,torch.no_grad():
    assert set(params)==set(f.keys())
    for n,p in params.items():
     v=f.get_tensor(n)
     assert p.dtype==v.dtype and p.shape==v.shape and torch.isfinite(v).all()
     p.copy_(v)
   for i in range(rank,8,world):
    path=d/f'{sp}_{i}.jsonl';metrics=path.with_suffix('.json')
    if metrics.exists():
     old=read(metrics)
     assert old['file_sha']==digest(path) and old['cp_sha']==j['sha'] and old['script']==digest(__file__)
     continue
    start=time.time();arr=[];shard=ds[i::8]
    with torch.inference_mode():
     for k in range(0,len(shard),8):
      batch=shard[k:k+8]
      val=ns['score'](m,batch).tolist()
      for item,z in zip(batch,val,strict=True):arr.append(dict(image_id=str(item['id']),label=int(item['label']),logit_fp32=z,prob=float(expit(z))))
    payload=''.join(json.dumps(r)+'\n' for r in arr)
    if path.exists():assert path.read_text()==payload
    else:path.open('x').write(payload)
    dumpjson(metrics,dict(world=world,rank=rank,shard=i,script=digest(__file__),cp_sha=j['sha'],file_sha=digest(path),n=len(arr),started=start,ended=time.time(),runtime='Torch fallback, 8 logical shards, batch 8, archived choices and prompt'))
   print('done',sp,j['name'],rank,time.monotonic()-p0,flush=True)
if __name__=='__main__':score_all()

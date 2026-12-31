import os,sys,time,random,gc,json,hashlib
from pathlib import Path
import numpy as np,torch
from peft import PeftModel
from scipy.special import expit
D=Path(__file__).resolve().parent;R=D.parent;F=R/'math_track_c_final_closure'
sys.path.insert(0,str(F/'code'))
from shared import load,read,checksum,tokseq,endpoint
import evaluator_c as ev
assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and torch.cuda.device_count()==1
torch.cuda.set_device(0);torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
dev=torch.device('cuda:0')
def save(name,x):
 with (D/(name+'.json')).open('x') as f:json.dump(x,f,indent=2,allow_nan=False)
def clear():
 gc.collect();torch.cuda.empty_cache()
@torch.inference_mode()
def bench(name,m,seq,fn):
 assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
 m.eval();ts=[];zs=[]
 for j,r in enumerate(seq):
  if j==10:torch.cuda.reset_peak_memory_stats()
  torch.cuda.synchronize();start=time.perf_counter()
  z=fn(m,r)
  torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1e3
  if j>=10:ts.append(elapsed);zs.append(float(z))
 assert np.isfinite(zs).all()
 v=dict(mean=np.mean(ts),p50=np.median(ts),p95=np.percentile(ts,95),throughput=1000/np.mean(ts),GB=torch.cuda.max_memory_allocated()/1e9,n=len(ts))
 print(name,v,flush=True);save(name,dict(**v,ms=ts,z=zs))
def pair(name,m,seq,fn,path,only20=False):
 file=Path(path)/'adapter_model.safetensors'
 h=checksum(file)
 m=PeftModel.from_pretrained(m,str(path),is_trainable=False).eval().requires_grad_(False)
 assert any('.lora_B.' in k for k,v in m.named_parameters())
 bench(name+'_unmerged',m.get_base_model(),seq[:30] if only20 else seq,fn)
 with torch.no_grad():merged=m.merge_and_unload()
 del m;clear()
 assert not any('lora_' in k for k,v in merged.named_parameters())
 bench(name+'_merged',merged,seq,fn)
 assert checksum(file)==h
 save(name+'_source',dict(path=str(path),sha256=h))
def mathrun():
 torch.use_deterministic_algorithms(True)
 order=read(F/'latency.json')['order'];assert order==np.random.default_rng(42).permutation(500)[:110].tolist()
 devdata=load('dev');seq=[devdata[i] for i in order];save('Math_ids',[r['id'] for r in seq])
 a=read(F/'all_frozen_dev_thresholds.json')['models']
 def fn(m,r):
  v=ev.score(m,t,[tokseq(ev,t,r)]).item();expit(v);return v
 for k in ('Teacher','OP','KD'):
  path=ev.T if k=='Teacher' else ev.S
  t=ev.tokenizer(path);endpoint(t)
  if k=='Teacher':bench('Math_teacher',ev.model(path),seq,fn)
  else:
   p=a[k+'_SAIP_Unnorm_42'];assert checksum(Path(p['folder'])/'adapter_model.safetensors')==p['adapter_sha']
   pair('Math_'+k,ev.model(path),seq,fn,p['folder'],k=='KD')
  clear()
if 'math' in sys.argv:mathrun()
def hmrun():
 import importlib.util
 sp=importlib.util.spec_from_file_location('hmprotocol','training/hm_saip_opcd/protocol.py')
 h=importlib.util.module_from_spec(sp);sp.loader.exec_module(h)
 root=R/'hm_direct_iv3_supplements'
 seq=random.Random(42).sample(h.rows('dev_seen'),210)
 for i in range(8):assert [r['id'] for r in seq[10:][i::8]]==read(root/f'latency_SAIP_{i}.json')['ids']
 save('HM_ids',[r['id'] for r in seq])
 def fn(m,r):
  im=h.open_image(r)
  text=h.render(proc,h.OVERALL_PROMPT if teacher else h.BASE_PROMPT)
  return h.score_next(m,h.encode_images(proc,[text],[im],dev),ids).item()
 for teacher in (True,False):
  path=h.TEACHER if teacher else h.STUDENT
  proc=h.load_processor(path);ids=h.choice_ids(proc)
  if teacher:bench('HM_teacher',h.load_model(path,dev).eval().requires_grad_(False),seq,fn)
  else:pair('HM_KD',h.load_model(path,dev),seq,fn,read(root/'frozen.json')['SAIP_42']['adapter'])
  clear()
def erun():
 root=R/'evade_reviewer_supplements'
 sys.path[:0]=[str(root),'training/evade_rd_opcd','training/hm_saip_opcd']
 import gpu as e
 ids=read(root/'benchmark_ids.json');data={r['id']:r for r in e.rows('dev')}
 seq=[data[i] for i in ids['warmup']+ids['measured']];assert len(seq)==210
 save('EVADE_ids',[r['id'] for r in seq])
 text=e.pr.probe_texts('')[0]
 def fn(m,r):
  ims=[e.pr.image(r)]
  if teacher:return e.verdict(m,ims,[text]).item()
  return e.predict(m,ims,'M_OffKD_SAIP_42')[0].item()
 for teacher in (True,False):
  if teacher:bench('EVADE_teacher',e.model(True),seq,fn)
  else:pair('EVADE_KD',e.model(),seq,fn,read(e.B/'inventory.json')['available']['M_OffKD_SAIP_42'])
  clear()
if 'hm' in sys.argv:hmrun()
if 'evade' in sys.argv:erun()

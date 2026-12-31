"""Paired lineage check. No optimizer step, checkpoint or evaluation data.
Run the historical first training batch for each relevant six-rank target.
Compare the archived loss and LoRA-sensitive gradient norm as well as predictions.
"""
import common as c
import sys,os,types,importlib.util,hashlib
sys.modules['torchao']=None
c.checkref()
a=c.D
src=c.Path('training/saip6')
def private(name,p):
 sp=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(sp)
 sys.modules[name]=m;sp.loader.exec_module(m);return m
six=private('audit_rank_layout',src/'six.py')
packed=private('audit_packing',src/'packed.py')
s=(src/'kd.py').read_text().replace('import packed,six','')
# Keep original input setup and first-batch compute verbatim, exclude all optimizer steps and writes.
piece=s[:s.index(' dev=[tokseq')]+s[s.index('def run(m,params,'):s.index('    if not why:opt.step')]
piece+=s[s.index('    r=dict(step=step,seed='):s.index('    logs.append(r)')]+'    return r\n'
piece+=s[s.index('def batches(seed):'):s.index("if __name__=='__main__':")]
assert not any(k in piece for k in ('opt.step(','.mkdir(','dev.f32',"load('dev')","load('test')",'save_adapter('))
def loc(name):return a/'stage_c'/'origin_nonwriting'/name
exec(compile(piece,str(src/'kd.py'),'exec'),globals())
def verify():
 global train,targets,DIRECT
 data=load('train')
 rows=[];y=[];ref={};DIRECT=[]
 for folder,filename,keys in [
  (c.R5,'E28_targets.csv','S1 S2 S3 S4 S5 S8 S10'.split()),
  (c.R6,'targets_EF.csv',['P20','P21']),
  (c.R6,'targets_B.csv',['QM00','QM01','QM10']),
  (c.R6,'targets_CD.csv',['LS00','LS01','LS10','LS11']),
  *((a/'stage_c'/k,'targets_paired.csv',None) for k in ('e4','e2','secondary_math'))
 ]:
  f=folder/filename;rr=c.table(f)
  assert [r['id'] for r in rr]==[r['id'] for r in data] and all(int(r['i'])==i for i,r in enumerate(rr))
  for k in keys or list(rr[0])[2:]:
   assert k not in DIRECT
   DIRECT.append(k);y.append([float(r[k]) for r in rr])
   ref[k]=folder
 assert len(DIRECT)==24
 train=[tokseq(ev,t,r) for r in data]
 targets=torch.tensor(y,device='cuda',dtype=torch.float32).T.contiguous()
 base=ev.model(ev.S);torch.manual_seed(42);m,params=adapter_model(base)
 m.gradient_checkpointing_disable()
 packed.check(ev,base,t,train[rank:64:8],rank)
 expected={}
 for file in ('e4_training3','e2_math','secondary_training'):
  vals=dict((int(r.split()[3]),r.split()[4]) for r in (a/f'logs/{file}.log').read_text().splitlines() if r.startswith('initial LoRA digest '))
  if expected:assert vals==expected
  expected=vals
 for seed in c.SEEDS:
  torch.manual_seed(seed)
  for layer in base.modules():
   if hasattr(layer,'reset_lora_parameters') and hasattr(layer,'lora_A'):layer.reset_lora_parameters('default',True)
  initial=[p.detach().cpu().clone() for p in params]
  h=hashlib.sha256()
  for p in initial:h.update(p.view(torch.uint8).numpy().tobytes())
  init_sha=h.hexdigest()
  assert init_sha==expected[seed]
  for method in DIRECT:
   r=run(m,params,method,seed,initial,True)
   assert r['step']==1 and r['guard'] is None
   if rank==0:
    f=ref[method]/f'formal/KD_{method}_{seed}/full/log.jsonl'
    with f.open() as h:old=c.json.loads(next(h))
    assert old.keys()==r.keys() and old['step']==1
    check=[k for k in r if k!='seconds' and r[k]!=old[k]]
    row=dict(method=method,seed=seed,scope='new' if ref[method].is_absolute() else 'historical',updates=0,log=c.rel(f),log_hash=c.digest(f),probe_init=init_sha,source_hash=c.sha(piece.encode()),exact=not check,diff_fields=','.join(check) or c.N,batch=old['batch_sha256'],batch_match=old['batch_sha256']==r['batch_sha256'])
    for k in ['p','loss','gradient_norm','lr']:
     row[k]=old[k];row['recalc_'+k]=r[k];row['abs_'+k]=abs(old[k]-r[k])
    rows.append(row)
    print('verified',method,seed,check,row['abs_gradient_norm'],flush=True)
 if not rank:
  assert len(rows)==72
  c.dump('checks/math_origin.csv',rows)
  print('exact first training batches',sum(r['exact'] for r in rows),'/',len(rows),'optimizer updates 0')
init()
try:verify()
finally:dist.destroy_process_group()

"""Read the T21 source, preserve its rank and update math, bind two target vectors.
Only difference in training between arms is the loss target. Probe run continues
without restart if the archived Raw loss/norm or current Dev logits disagree.
"""
import os,sys,gc,hashlib,math
import common as c
from hm35_transfer import validate,loc,historical,src
def edit():
 s=src.read_text()
 def r(a,b):
  nonlocal s
  assert s.count(a)==1,a
  s=s.replace(a,b)
 r('dist.init_process_group("nccl", device_id=device)','assert dist.is_initialized()')
 r('if method not in {"RawKD", "SAIP_W50"}:', 'if method not in {"RawKD", "Direct"}:')
 r('    out = R / "multiseed_ablation" / f"{method}_{seed}"','    out = AUDIT_CURRENT')
 r('    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=.01)','    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=.01)')
 r('    full.mkdir(parents=True, exist_ok=True)','''    full.mkdir(parents=True, exist_ok=True)
    if rank==0:
        h=hashlib.sha256()
        for item in params:h.update(item.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        digest=h.hexdigest()
        index=common.ihash([str(q["id"]) for q in order])
        assert index==ROW["train_order"]
        if method=="Direct":assert digest==common.read(out.parent/f"RawKD_{seed}/startup.json")["sha"]
        save(out/"startup.json",dict(order=index,sha=digest,method=method,seed=seed,world=world,target=ROW["target_f32"],trainable=sum(v.numel() for v in params),src=CODE_SHA))
    dist.barrier()''')
 r('            loss = F.binary_cross_entropy_with_logits(z, z.new_tensor(target)) / len(local)','''            if method=="RawKD":assert np.float32(target)==np.float32(TARGET[str(row["id"])])
            else:target=TARGET[str(row["id"])]
            loss = F.binary_cross_entropy_with_logits(z, z.new_tensor(target)) / len(local)''')
 r('        if rank == 0 and updates % 10 == 0:', '''        if rank==0:
            t=dict(update=updates,loss=float(loss_sum),norm=float(norm),batch=common.ihash([str(u["id"]) for u in global_batch]))
            with (out/"trace.jsonl").open("a") as f:f.write(json.dumps(t,allow_nan=False)+"\\n")
        if method=="RawKD" and updates==10:
            file=out.parent/f"raw_check_{seed}.json"
            if rank==0:
                same=all(t[k]==OLD[k] for k in ("loss","norm"))
                save(file,dict(seed=seed,archived=OLD,observed=t,step_identical=same,dev_different=DEV_COUNT,reuse=bool(same and DEV_COUNT==0)))
            dist.barrier()
            if common.read(file)["reuse"]:return
        if rank == 0 and updates % 10 == 0:''')
 marker=next(row for row in s.splitlines() if '"target_definition":' in row)
 r(marker,'             "target_definition":"q0 + rho * (q1-q0), T=4, SINGLE .85", "rho":float(ROW["rho"]),')
 r('    dist.barrier(); dist.destroy_process_group()', '    dist.barrier()')
 return s
def execute():
 raw=edit();program=compile(raw,str(src),'exec')
 if sys.argv[1:]==['check']:
  print('T21 executable program',c.sha(raw.encode()));return
 assert sys.argv[1:]==['train'];validate(True)
 import compat_t5,torch,torch.distributed as dist
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
 assert int(os.environ['WORLD_SIZE'])==7
 dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
 targets=c.table(loc/'targets.csv')
 assert [v['id'] for v in targets]==c.readids('HM','train')
 dev={r['seed']:int(r['dev_changed']) for r in c.table(c.D/'checks/hm35_raw_eval.csv') if r['split']=='dev'}
 code_sha=c.sha(raw.encode())
 if not rank:
  c.dumpjson(loc/'runtime.json',dict(torch=torch.__version__,transformers=compat_t5.tr.__version__,legacy=c.digest(src),patched=code_sha,precision='original bf16 FP32 logits'))
 try:
  for r in c.table(loc/'planned.csv'):
   arm=r['method'];sd=r['seed'];name=arm+'_'+sd;d=loc/name
   if not rank:
    assert not d.exists(),d
    print('start',name,code_sha,flush=True)
   dist.barrier()
   os.environ.update(HM_QWEN35_ABLATION_METHOD=arm,HM_QWEN35_ABLATION_SEED=sd,HM_QWEN35_ABLATION_BATCH='64',HM_QWEN35_ABLATION_MAX_TRAIN='0')
   target={v['id']:float(v[arm]) for v in targets}
   assert c.vhash(list(target.values()),'<f4')==r['target_f32']
   ns=dict(__file__=str(src.resolve()),__name__='__main__',common=c,hashlib=hashlib,AUDIT_CURRENT=d,TARGET=target,OLD=historical(int(sd))[1][0],DEV_COUNT=dev[sd],ROW=r,CODE_SHA=code_sha)
   exec(program,ns)
   ns.clear();gc.collect();torch.cuda.empty_cache();dist.barrier()
   if rank==0:
    reuse=arm=='RawKD' and c.read(loc/f'raw_check_{sd}.json')['reuse']
    log=c.lines(d/'trace.jsonl');assert len(log)==(10 if reuse else 133)
    if arm=='Direct':
     ref=c.lines(loc/f'RawKD_{sd}/trace.jsonl')
     assert all(u['batch']==v['batch'] for u,v in zip(ref,log))
    print('finished',name,reuse,len(log),flush=True)
   dist.barrier()
 finally:dist.destroy_process_group()
if __name__=='__main__':execute()

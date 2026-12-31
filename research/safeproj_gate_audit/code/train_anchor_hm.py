"""Use the exact same R8 implementation, initialization, SDPA and checks as paired E2."""
import os,sys
import common as c
c.checkref()
root=c.D/'stage_c/continuous/anchor/hm'
info=c.read(root/'manifest.json')
for f,h in info['hashes'].items():assert c.digest(f)==h
assert c.digest(root/'manifest.json')==c.read(root.parent/'hm_plan_lock.json')['hashes'][c.rel(root/'manifest.json')]
cfg=c.read(c.D/'stage_c/e2_hm_no_cudnn/binding.json')
assert os.environ['HM_RUNTIME']==cfg['version']=='4.57.3'
assert cfg['profile']=='no_cudnn'
p=c.Path(cfg['probe']);assert c.digest(p/'outcome.json')==cfg['probe_sha']
assert c.read(p/'outcome.json')['checks']==c.digest(p/'checks.csv')
records=[r for r in c.table(p/'checks.csv') if r['profile']==cfg['profile']]
assert len(records)==48 and all(r['ok']=='True' for r in records)
inits={int(r['seed']):r['init_sha'] for r in records}
src=c.D/'code/train_hm.py';assert c.digest(src)==cfg['sha']
s=src.read_text().split("try:\n for seed in [41,42,43]:")[0]
def bind(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
bind("'stage_c/e2_hm'","'stage_c/continuous/anchor/hm'")
x="  assert not (d/'initial.json').exists(),d"
bind(x,x+'\n  assert init_sha.hexdigest()==EXPECTED_INITS[seed]')
bind('ns=dict(__file__=str(src)',"ns=dict(EXPECTED_INITS=EXPECTED_INITS,__file__=str(src)")
bind('info=dict(torch=',"info=dict(profile=PROFILE,probe=PROBE_HASH,original_wrapper=ORIGINAL_SHA,torch=")
bind("if key=='HMBF_M4':","if key=='unused_pair':")
bind("base/f'HMBF_M3_{seed}/smoke/initial.json'","base/f'AHM_Qwen3_{seed}/smoke/initial.json'")
s+="""
try:
 for seed in [41,42,43]:
  for k in ['AHM_Qwen3']:
   for trial in [True,False]:train(seed,k,trial)
 dist.barrier()
finally:
 dist.destroy_process_group()
"""
program=compile(s,str(src),'exec')
if sys.argv[1:]==['check']:
 print('HM continuous compiled',c.sha(s.encode()))
 sys.exit(0)
assert sys.argv[1:]==['train']
from hm_sdpa import set_kernel
assert set_kernel(cfg['profile'])==cfg['profile']
print('paired runtime and additional continuous target program',c.sha(s.encode()),flush=True)
exec(program,dict(__name__='__main__',__file__=__file__,PROFILE=cfg['profile'],EXPECTED_INITS=inits,PROBE_HASH=cfg['probe_sha'],ORIGINAL_SHA=cfg['sha']))

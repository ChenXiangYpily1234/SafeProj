"""Probe for runtime equivalence and train missing runtime controls only."""
import os,sys
import common as c
c.checkref()
root=c.D/'stage_c/continuous/hm_controls'
from hm_controls import locked
locked()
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
bind("'stage_c/e2_hm'","'stage_c/continuous/hm_controls'")
x="  assert not (d/'initial.json').exists(),d"
bind(x,x+'\n  assert init_sha.hexdigest()==EXPECTED_INITS[seed]')
bind('ns=dict(__file__=str(src)',"ns=dict(EXPECTED_INITS=EXPECTED_INITS,__file__=str(src)")
bind('info=dict(torch=',"info=dict(profile=PROFILE,probe=PROBE_HASH,original_wrapper=ORIGINAL_SHA,torch=")
bind("if key=='HMBF_M4':","if False:")
s+="""
prior=c.D/'stage_c/e2_hm_no_cudnn'
other=c.read(prior/'environment.json')
assert {k:v for k,v in info.items() if k!='launcher'}=={k:v for k,v in other.items() if k!='launcher'}
try:
 for r in c.table(base/'planned.csv'):
  seed=int(r['seed']);k=r['method'];name=k+'_'+r['seed']
  smoke,_=train(seed,k,True)
  old=c.lines(c.Path(r['archive_dir'])/'log.jsonl')
  assert len(old)==399 and len(smoke)==2
  assert all(set(u)==set(v)=={'step','loss','lr','high','low','norm'} for u,v in zip(old,smoke))
  reuse=smoke==old[:2]
  publish(base/f'match_{name}.json',dict(name=name,seed=seed,archived=old[:2],current=smoke,matched_first_two=reuse,train=not reuse))
  if not rank:print('runtime equivalence',name,reuse,flush=True)
  if not reuse:train(seed,k,False)
 dist.barrier()
finally:
 dist.destroy_process_group()
"""
program=compile(s,str(src),'exec')
if sys.argv[1:]==['check']:
 print('HM controls compiled',c.sha(s.encode()))
 sys.exit(0)
assert sys.argv[1:]==['train']
from hm_sdpa import set_kernel
assert set_kernel(cfg['profile'])==cfg['profile']
print('paired runtime and HM control program',c.sha(s.encode()),flush=True)
exec(program,dict(__name__='__main__',__file__=__file__,PROFILE=cfg['profile'],EXPECTED_INITS=inits,PROBE_HASH=cfg['probe_sha'],ORIGINAL_SHA=cfg['sha']))

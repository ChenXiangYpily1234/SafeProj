from base import *
import sys
assert os.environ['CUDA_VISIBLE_DEVICES']==''
audit=js(D/'audit.json')
assert js(D/'config.json')['weights_and_tokenizer']==sha(D/'model.sha256')
for path,v in audit['inputs'].items():assert sha(Path(path))==v,path
if '--weights' in sys.argv:
 for line in (D/'model.sha256').read_text().splitlines():
  h,f=line.split(' ',1);assert sha(Path(f))==h,f
plan=js(D/'plan.json');tasks=js(D/'index.json')
assert plan['config']==sha(D/'config.json') and plan['index']==sha(D/'index.json')
assert sorted(i for part in plan['parts'] for i in part)==list(range(25697))
prev={};count=0
for j,part in enumerate(plan['parts']):
 with np.load(D/'prompts'/f'{j:04d}.npz') as a:
  assert a['indices'].tolist()==part
  for i,b in zip(part,np.split(a['ids'],a['lengths'].cumsum()[:-1]),strict=True):
   m=tasks[i];assert len(b)==m['length'] and digest(b.tobytes())==m['prefix_sha256']
   assert b[-1]==151667 and len(b)>0
   key=m['sample_id'],m['g'];assert key not in prev
   prev[key]=i;count+=1
print('verified',len(audit['inputs']),'inputs;',count,'distinct indexed prefixes; all checksums unchanged')

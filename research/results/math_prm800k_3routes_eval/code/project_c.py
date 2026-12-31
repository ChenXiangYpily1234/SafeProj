from workflow_c import *
import numpy as np
from scipy.special import expit
sys.path.insert(0,str(ROOT/'training/math_saip'))
import replay as rp
assert os.environ['CUDA_VISIBLE_DEVICES']==''
source_gate()
xs=rows(OUT/'C_cache/train/scores.jsonl');checks=rows(SHARED/'diagnostics.jsonl')
out=[]
for r,c in zip(xs,checks,strict=True):
 y,z=r['overall'],r['steps'];asc=sorted(range(len(z)),key=z.__getitem__)
 assert len(c)==len(z)+1
 q=dict(raw=y,weak=z[asc[0]],weakstep=asc[0]+1,id=r['id'])
 for name,n in [('U',False),('L',True)]:
  u=rp.project(y,z,.75,n)
  assert abs(u-rp.numerical(y,z,.75,n))<1e-10
  q[name]=u;q[name+'_active']=[i+1 for i in asc if z[i]<u][:3]
 out.append(q)
unique(SHARED/'projections_c.jsonl',''.join(line(x) for x in out))
for name in ['U','L']:
 print(name,np.bincount([len(x[name+'_active']) for x in out]))

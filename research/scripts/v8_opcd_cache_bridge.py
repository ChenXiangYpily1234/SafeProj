"""Lookup-only bridge for frozen EVADE v6 scores. No teacher inference."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from safeproj_prox_core import compute_online_student_gate,compute_kl_trust_weight
class EvadeCacheBridge:
 def __init__(self,cache_dir='artifacts/codex_goal_v6/caches'):
  p=Path(cache_dir);self.rows={r['item_id']:r for r in map(json.loads,open(p/'evade_qwen3vl_8b_dev_seen.jsonl'))};self.train={r['item_id']:r for r in map(json.loads,open(p/'evade_qwen3vl_8b_train.jsonl'))}
 def lookup(self,item_ids):
  out=[]
  for k in item_ids:
   r=self.rows.get(k) or self.train.get(k)
   if r is None: raise KeyError(k)
   q0=float(expit(r['z_overall']/4));q1=float(expit(max(r['z_rules'])/4));out.append((q0,q1))
  return np.asarray(out)
 def trust(self,q0,q1,rho):
  q0=torch.as_tensor(q0,dtype=torch.float32);q1=torch.as_tensor(q1,dtype=torch.float32);return compute_kl_trust_weight(q0+rho*(q1-q0),q0).numpy()
if __name__=='__main__':
 b=EvadeCacheBridge();ids=list(b.rows)[:3];x=b.lookup(ids);rho=.36;w=b.trust(x[:,0],x[:,1],rho);assert len(x)==3 and np.isfinite(w).all();print({'lookup_hit_rate':1.0,'n':3,'rho':rho,'trust_mean':float(w.mean()),'trust_min':float(w.min()),'trust_max':float(w.max())})

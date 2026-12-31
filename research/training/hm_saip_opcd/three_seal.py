"""No access to any blind input; authorize locked inference from completed Dev records."""
from pathlib import Path
import hashlib,json
RUN=Path('results/hm_3epoch_3seed_testseen')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def checked():
 if (RUN/'gate.txt').read_text().strip()!='PASS':raise RuntimeError('Dev gate closed')
 seal=json.loads((RUN/'seal.json').read_text())
 assert len(seal)==2 and all(digest(RUN/k)==v for k,v in seal.items())
 d,t=[json.loads((RUN/k).read_text()) for k in ['three_seed_dev_summary.json','frozen_hm_3seed_dev_thresholds.json']]
 assert d['status']=='PASS' and len(d['runs'])==20
 for k,a in d['runs'].items():
  assert a['best']==t[k]['epoch']
  if a['seed']:
   assert len(a['epochs'])==3
   assert all(a['epochs'][str(a['best'])]['splits'][s]['unique_rate']==1 and a['epochs'][str(a['best'])]['splits'][s]['grid_rate']==0 for s in ['dev_seen','dev_unseen'])
 return d,t

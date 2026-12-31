import ast,hashlib,csv,json,zipfile,os
from pathlib import Path
import numpy as np
from scipy.special import expit
r=Path('results/round10_review_response')
js=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
read=lambda f:list(csv.DictReader(open(f)))
for f in [*Path('scripts').glob('r10*.py'),*r.glob('*.py'),*(r/'hm').glob('*.py')]:ast.parse(f.read_text())
rep=r/'reproducibility'
assert all(sha(rep/f)==v for f,v in js(rep/'sha256.json').items())
assert sha(r/'preregistration.json')==js(r/'hm_gate.lock.json')['data']['prereg_sha']
assert sha(r/'gates.csv')==js(r/'preregistration.json')['data']['audit_sha']
assert len(read(r/'jobs.csv'))==30
assert len(read(r/'paired.csv'))==108
assert sum(x['status']=='PASS' for x in read(r/'hm_checks.csv'))==24
manifest=js(rep/'hm_v2_predictions/manifest_sha256.json')
assert len(manifest)==72
checks=[]
for f,v in manifest.items():
 path=rep/'hm_v2_predictions'/f
 assert sha(path)==v['sha256']
 a=read(path);assert len(a)==v['n']==len(set(x['sample_id'] for x in a))
 assert all((float(x['prob'])>=v['threshold'])==bool(int(x['pred_at_tstar'])) for x in a)
for base,pat in [('paper_final_polish/part1_hm_directkd_8row','M0[2345]*_*'),('acl_supplement_e01_e11/hm','*10_*'),('round8_unified_maintable/hm','R8*'),('round9_2026_4comp_v2/hm','R9*')]:
 for d in sorted((r.parent/base).glob(pat)):
  f=d/'full/log.jsonl'
  if not f.exists():continue
  rows=list(map(json.loads,open(f)))
  assert len(rows)==399 and np.allclose([v['lr'] for v in rows[:10]],np.arange(1,11)*5e-6,atol=1e-12)
  checks.append([d.name,399,10,str(f),sha(f)])
assert len(checks)==39,len(checks)
with (r/'warmup.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['name','updates','warmup','log','sha256']);w.writerows(checks)
exec(ast.unparse(next(n for n in ast.parse(Path('training/evade_pc_opcd_fixed/pc_objectives.py').read_text()).body if getattr(n,'name',None)=='witness_or_logits')))
for split in ['train','dev']:
 a=read(rep/('EVADE_Qwen35_train_W50.csv' if split=='train' else 'EVADE_Qwen35_dev.csv'))
 raw={v['id']:v['z'] for i in range(8) for v in map(json.loads,open(r.parent/f'evade_cross_model/Qwen35/cache_{split}/{i}.jsonl'))}
 x=np.array([raw[v['sample_id']] for v in a])
 np.testing.assert_allclose(expit(x[:,0]/4),[float(v['Raw']) for v in a],rtol=0,atol=1e-12)
 np.testing.assert_allclose(expit(witness_or_logits(x,.5)[:,0]/4),[float(v['Full']) for v in a],rtol=0,atol=1e-12)
print('verified 39 warmups, 72 hashes, 24 metric pairs, W50 train/dev, 30 jobs and 108 paired comparisons')
with zipfile.ZipFile('new.xlsx') as z:
 for f,h in js(r/'xml_check.json')['unchanged'].items():assert hashlib.sha256(z.read(f)).hexdigest()==h

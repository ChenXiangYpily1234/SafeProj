from gate import *
from math_verify import LatexExtractionConfig, parse, verify
import multiprocessing as mp
assert os.environ['CUDA_VISIBLE_DEVICES']==''
locked_models()
D=OUT/'blind';S=ROOT/'diagnostics/math_verification_formal'
files=[S/'evaluation.jsonl',S/'math500.jsonl',*sorted((S/'bon/pool').glob('pool-*.jsonl'))]
pb=[r for r in rows(files[0]) if r['split'] in ('gsm8k','math','olympiadbench','omnimath')]
maths=rows(files[1])
pool={r['id']:r['candidates'] for p in files[2:] for r in rows(p)}
assert len(pb)==3400 and len(pool)==len(maths)==500 and all(len(x)==8 for x in pool.values())
data=[{k:r[k] for k in ['id','problem','steps']} for r in pb]
for i,r in enumerate(maths):
 for j,text in enumerate(pool[str(i)]):
    data.append(dict(id=f'{i}:{j}',problem=r['problem'],steps=[s for s in text.split('\n\n') if s.strip()] or ['[empty solution]']))
unique(D/'inputs.jsonl',''.join(map(line,data)))
def grade(i):
 gold=parse(r'\boxed{'+maths[i]['answer']+'}',extraction_config=[LatexExtractionConfig()])
 return [int(bool(gold and verify(gold,parse(text,extraction_config=[LatexExtractionConfig(boxed_match_priority=0)])))) for text in pool[str(i)]]
with mp.Pool(8) as workers:labels=workers.map(grade,range(500))
print(np.sum(np.array(labels)[:,0]),sum(map(max,labels)))
assert np.sum(np.array(labels)[:,0])==272 and sum(map(max,labels))==343
save(D/'labels.json',dict(math=labels,pb=[r['label'] for r in pb]))
save(D/'manifest.json',dict(inputs={str(f):sha(f) for f in files},sha=sha(D/'inputs.jsonl'),labels=sha(D/'labels.json'),freeze=sha(OUT/'freeze.lock.json')))

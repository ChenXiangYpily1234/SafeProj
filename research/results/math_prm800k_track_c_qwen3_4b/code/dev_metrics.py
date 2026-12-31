"""Only PRM800K Dev is scored. No Train annotation is deserialized."""
from workflow_c import *
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import re,numpy as np
from collections import Counter,defaultdict
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score
sys.path.insert(0,str(ROOT/'training/math_saip'))
import replay as rp
from metrics import best_dev_threshold,macro_f1_at_threshold
assert sha(H/'metrics.py')=='7194c4ad652d63afaf7db7002c164098f2f8a64dc81262d19d62e65957a3ba70'
D=load('dev')
ids=[r['id'] for r in D]
subset=set(ids);ann={}
with (DATA/'annotations.jsonl').open() as f:
    for raw in f:
        uid=re.match(r'^\{"id":\s*"([^"]+)"',raw)[1]
        if uid in subset:
            assert uid not in ann
            ann[uid]=json.loads(raw)
assert set(ann)==subset
Y=np.array([ann[i]['label'] for i in ids],np.int64)
assert np.all(Y==np.array([ann[i]['first_error']==-1 for i in ids]))
counts=np.array([len(r['steps']) for r in D])
group=defaultdict(list)
for i,r in enumerate(D):group[r['group']].append(i)
assert [len(D),len(group),int(sum(Y)),int(sum(counts))]==[500,197,207,6350]
assert all(set(Y[indices])=={0,1} for indices in group.values())
def gather(folder,trial=False):
    n=50 if trial else 500
    scores={};times=[];fingerprint={}
    for i in range(8):
        stamp=read(folder/f'dev.{i}.json')
        path=folder/f'dev.{i}.jsonl'
        assert stamp['script']==sha(L) and stamp['dtype']=='float32'
        table=rows(path)
        assert stamp['count']==len(table) and [r['id'] for r in table]==ids[:n][i::8]
        fingerprint[path.name]=sha(path)
        times.append(stamp)
        for row in table:
            assert row['id'] not in scores;scores[row['id']]=row
    assert len(scores)==n
    results=[scores[r['id']] for r in D[:n]]
    assert all(r['group']==d['group'] for r,d in zip(results,D))
    x=np.array([r['logit_fp32'] for r in results])
    p=np.array([r['prob'] for r in results])
    assert np.isfinite(x).all() and np.array_equal(x,x.astype(np.float32))
    np.testing.assert_allclose(p,expit(x),rtol=0,atol=2e-15)
    v=rp.audit(x)
    wall=max(s['end'] for s in times)-min(s['start'] for s in times)
    v.update(negative=int((x<0).sum()),negative_rate=float(np.mean(x<0)),
             empty=sum(not r['evidence_text'].strip() for r in results),
             prefill_only=sum(r['evidence_text'].strip()=='The' for r in results),
             truncation_rate=float(np.mean([r['is_truncated'] for r in results])),grid_rate=v['grid_hits']/n,
             forward_wall_s=wall,forward_gpu_hours=8*wall/3600,shards=fingerprint,eval_sha=sha(L))
    unique(folder/'ordered.jsonl',''.join(line(x) for x in results))
    v['ordered_sha256']=sha(folder/'ordered.jsonl')
    return v,p

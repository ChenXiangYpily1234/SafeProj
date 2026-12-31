from shared import *
from dev_metrics import *
import concurrent.futures as cf
source_gate()
assert sha(L)==read(BASE/'shared/boundary_c.json')['locked_sha256']
p=read(BASE/'frozen_dev_thresholds.json')
def ver(pair):
 m,s=pair;t=p[m][str(s)]
 folder=BASE/f'seed{s}'/ALIAS[m]
 q=read(folder/'curve.json')['selected']
 assert q['step']==t['step'] and q['threshold']==t['threshold']
 d=folder/'full'/f"epoch{q['step']}";a=read(d/'weights.json')['adapter']
 assert checksum(d/'adapter_model.safetensors')==a
 assert sha(d/'dev/ordered.jsonl')==q['quality']['ordered_sha256']
 assert [r['batch_sha256'] for r in rows(folder/'full/train_log.jsonl')]==list(map(sig,batches(s)))
 return variant('OP_'+OP[m],s),dict(folder=str(d),adapter_sha=a,threshold=t['threshold'],step=t['step'],scores_sha=q['quality']['ordered_sha256'])
with cf.ThreadPoolExecutor(4) as pool:old=dict(pool.map(ver,[(m,s) for m in OP for s in SEEDS]))
save(OUT/'opcd_pins.json',old)
scores=rows(CACHE/'train/scores.jsonl');train=load('train');out=[]
for r,a in zip(scores,train,strict=True):
 assert a['id']==r['id'] and len(a['steps'])==len(r['steps'])
 y=r['overall'];x=r['steps'];g=expit(np.array(x)/3)
 v=rp.project(y,x,.75)
 out.append([expit(y/3),g.prod(),expit(y/3+np.log((1+g)/2).sum()),min(g),expit(v/3)])
q=np.array(out,dtype=np.float64);assert q.shape==(7956,5) and np.isfinite(q).all()
unique(SHARED/'targets.f64',q.tobytes())
save(OUT/'preregister.json',dict(reference=REF,models=DIRECT,seed=SEEDS,T=3,steps=[62,124,186,248],selection='min Brier, earliest tie',threshold='Dev max macro F1, lowest tie. Ensemble mean of probabilities.',bootstrap='2000 draws seed 42, Dev by question within candidate count, test by class or whole BoN questions. Holm per metric across planned contrasts.',targets=sha(SHARED/'targets.f64'),old=sha(OUT/'opcd_pins.json'),eval=sha(L),train_cache=sha(CACHE/'train/scores.jsonl'),suffix=SUFFIX))
print('passed',len(old),q.mean(0))

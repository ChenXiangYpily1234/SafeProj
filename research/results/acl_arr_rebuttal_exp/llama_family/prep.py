from static import *
import hashlib
L=A/'llama_family';d=L/'math';r=lines(L/'train/train.jsonl');ds=lines(M/'train.jsonl')
assert len(r)==7956 and all(a['id']==b['id'] and len(a['steps'])==len(b['steps']) for a,b in zip(r,ds,strict=True))
z=np.array([v['overall'] for v in r]);b=[np.array(v['steps']) for v in r]
q=[qa(z),qa(np.concatenate(b))]
pred=probs(targets('Math',z,b),3);names=['Raw','ProductAND','MinStep','R2Guard','SAIP_Unnorm'];pred[names[-1]]=pred['0.75']
x=np.column_stack([pred[k] for k in names]);assert np.isfinite(x).all()
raw=x.astype('d').tobytes()
(d/'targets.f64').write_bytes(raw)
(d/'preregister.json').write_text(json.dumps(dict(methods=names,targets=hashlib.sha256(raw).hexdigest(),qa=q,order='seed42,41,43 per method',mode='original',selection='min Dev Brier, earliest tie',n=len(ds),steps=sum(map(len,b))),indent=2))

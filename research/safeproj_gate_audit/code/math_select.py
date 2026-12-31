"""Freeze best checkpoints using Dev alone before opening any new evaluation."""
from common import *
from datetime import datetime,timezone
def f32(p,n=500):
 v=np.fromfile(p,'<f4').astype(float)
 assert v.shape==(n,) and np.isfinite(v).all(),(p,v.shape)
 return v
@functools.lru_cache(None)
def select(folder):
 d=Path(folder);y=yget('PB','dev')
 log=lines(d/'log.jsonl')
 summary=read(d/'summary.json')
 assert len(log)==summary['steps']==248 and summary['reason'] is None
 assert all(v['step']==i+1 and v['guard'] is None for i,v in enumerate(log))
 z=[];rows=[]
 for j in (62,124,186,248):
  folder=d/f'step{j}';p=folder/'dev.f32'
  v=read(folder/'dev.json')
  assert digest(p)==v['sha'] and v['n']==500
  raw=f32(p);risk=meanrisk(expit(raw),y)
  z.append(risk);rows.append(dict(step=j,dev=risk,sha=v['sha'],evaluator=v['evaluator']))
 j=int(np.argmin(z));cp=d/('step'+str(rows[j]['step']))
 return dict(folder=rel(cp),step=rows[j]['step'],dev=z[j],dev_sha=rows[j]['sha'],adapter_sha=read(cp/'weights.json')['adapter'],order=summary['order'],trace=rows),log
def lock(group,records):
 out1=[];dest=out(f'stage_c/locks/{group}.json')
 for r in records:
  seed=int(r['seed']);method=r['method'];src=r['source'];name=method+'_'+str(seed)
  sel,log=select(src)
  if group=='e4_full':
   ref=next(v for v in table(R6/'selection.csv') if v['rule']=='best' and v['method']==method and int(v['seed'])==seed)
   assert ref['folder']==sel['folder'] and abs(float(ref['dev'])-sel['dev'])<1e-13
  else:
   refdir=R6/f'formal/KD_{method.removesuffix("Half")}_{seed}/full' if group.startswith('e4') else R5/f'formal/KD_S3_{seed}/full'
   ref=lines(refdir/'log.jsonl')
   assert all((v['batch_sha256'],v['lr'])==(w['batch_sha256'],w['lr']) for v,w in zip(ref,log,strict=True))
   assert ref[0]['p']==log[0]['p'],(name,ref[0]['p'],log[0]['p'])
  assert digest(Path(sel['folder'])/'adapter_model.safetensors')==sel['adapter_sha']
  out1.append(dict(name=name,method=method,setting=r['setting'],seed=seed,rho=r['rho'],**sel))
  print(name,sel['step'],sel['dev'],flush=True)
 assert len(set(v['name'] for v in out1))==len(out1)>0
 if dest.exists():assert read(dest)['jobs']==out1
 else:
  with dest.open('x') as stream:json.dump(dict(timestamp_utc=str(datetime.now(timezone.utc)),jobs=out1),stream,indent=2)
if __name__=='__main__':
 checkref()
 group=sys.argv[1]
 if group.startswith('e4'):
  records=table(D/'stage_c/initial_run_matrix.csv')
  records=[v for v in records if (v['rho']=='1.0')==(group=='e4_full')]
 else:records=table(D/'stage_c/e2/planned.csv')
 if len(sys.argv)>2:records=[r for r in records if r['method'] in sys.argv[2:]]
 lock(group,records)

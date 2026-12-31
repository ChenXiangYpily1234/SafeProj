import os,sys
assert os.environ['CUDA_VISIBLE_DEVICES']==''
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,'results/round7_shrinkage_closure')
import lock
from lock import *
R=lock.R=rho_root=root
lock.dump.__globals__['R']=R
def freeze(y,z):
 assert len(y)==len(z)==500 and np.isfinite(z).all()
 lock.y=y
 ab=fit(z);p=expit(z);t=best_dev_threshold(y,p)['threshold']
 neg=np.sort(p[y==0])[::-1]
 return dict(threshold=t,t10=np.nextafter(neg[len(neg)//10],np.inf),platt_a=ab[2,0],platt_b=ab[2,1],intercept=ab[3,1],dev=risk(y,p))
def mathdev():
 out=[]
 for task in ['Dev','PB','Ext','Math']:(R/task).mkdir(exist_ok=True)
 for m in next(csv.reader(open(R/'targets_8.csv')))[2:]:
  for s in seeds:
   name=key(m,s);d=R/'formal'/('KD_'+name)/'full'
   assert js(d/'summary.json')['steps']==248
   def logs(p):return [(v['batch_sha256'],v['lr']) for v in map(json.loads,open(p/'log.jsonl'))]
   assert logs(d)==logs(P/f'formal/KD_S2_{s}/full')
   steps={}
   for j in [62,124,186,248]:
    f=d/f'step{j}/dev.f32';assert sha(f)==js(f.parent/'dev.json')['sha']
    steps[j]=risk(y,expit(raw(f)))
   j=min(steps,key=steps.get);folder=d/f'step{j}';f=folder/'dev.f32'
   shutil.copyfile(f,R/'Dev'/(name+'.f32'))
   out.append(dict(name=name,method=m,seed=s,step=j,folder=str(folder),adapter=js(folder/'weights.json')['adapter'],**freeze(y,raw(f))))
 for row in read(O/'selection.csv'):
  if row['method']!='S9' or row['rule']!='best':continue
  folder=Path(row['folder']);name='S9_'+row['seed']
  assert int(row['step'])==min((62,124,186,248),key=lambda j:risk(y,expit(raw(folder.parent/f'step{j}/dev.f32'))))
  out.append(dict(name=name,method='S9',seed=int(row['seed']),step=int(row['step']),folder=str(folder),adapter=js(folder/'weights.json')['adapter'],**freeze(y,raw(folder/'dev.f32'))))
 assert len(out)==15
 dump('freeze',out);(R/'dev.lock').write_text(sha(R/'freeze.csv'))
def vision(d):
 out={};hm=d.name=='hm'
 for k,path in js(d/'inventory.json')['available'].items():
  scores=[]
  for folder in ([d/k/'full'/f'epoch{j}' for j in (1,2,3)] if hm else [d/k]):
   rows=[r for j in range(8) for r in map(json.loads,open(folder/f'dev_{j}.jsonl'))]
   assert len(set(r['image_id'] for r in rows))==len(rows)==500
   y=np.array([r['label'] for r in rows]);z=np.array([r['logit_fp32'] for r in rows])
   scores.append((roc_auc_score(y,z),folder,y,z))
  auc,f,y,z=max(scores,key=lambda v:v[0])
  out[k]=dict(adapter=str(f) if hm else path,auc=auc,**freeze(y,z))
 (d/'frozen_dev_thresholds.json').write_text(json.dumps(out,allow_nan=False))
if __name__=='__main__':
 if sys.argv[1]=='math':mathdev()
 else:vision(R/sys.argv[1])

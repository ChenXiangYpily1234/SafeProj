from rho import *
from scipy.optimize import minimize
import hashlib,shutil
sys.path.insert(0,'training/hm_saip_opcd')
from metrics import best_dev_threshold,macro_f1_at_threshold
F=Path('results/math_track_c_final_closure');D=F/'blind'
def js(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def raw(p):return np.fromfile(p,'f').astype(float)
def key(m,s):return m+'_'+str(s)
hist=['S1','S2','S3','S4','S5','S8','S10','QM10','P11','P21','P31','P20']
methods=hist+names;seeds=[41,42,43]
extras=['P10','P30','QM00','QM01']
y=np.array([int(v['label']) for v in read('results/saip_round3/dev_index.csv')])
def fit(z):
 def f(ab):
  a,b=ab;u=a*z+b;e=expit(u)-y
  return (np.logaddexp(0,u)-y*u).sum(),np.array([e@z,e.sum()])
 def solve(bounds):
  r=minimize(f,[1e-6,0],jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=1000,ftol=1e-12))
  assert r.success or np.linalg.norm(f(r.x)[1])<1e-4,r
  return r.x
 return np.array([[1,0],solve([(1e-6,100),(0,0)]),solve([(1e-6,100),(None,None)]),[1,brentq(lambda t:expit(z+t).mean()-y.mean(),-500,500)]])
def freeze():
 old={(r['method'],int(r['seed'])):r for r in read(O/'selection.csv') if r['rule']=='best'}
 assert len(old)==81
 out=[];histories=[];registry=[]
 known={r.get('adapter_sha'):k for k,r in js(F/'all_frozen_dev_thresholds.json')['models'].items() if r.get('adapter_sha')}
 for task in ['PB','Ext','Math','Dev']:(R/task).mkdir(exist_ok=True)
 for m in methods+extras:
  for s in seeds:
   name=key(m,s)
   if m in names:
    d=R/'formal'/('KD_'+name)/'full'
    if not (d/'summary.json').exists():continue
    assert js(d/'summary.json')['steps']==248 and js(d/'summary.json')['reason'] is None
    logs=lambda path:[(r['batch_sha256'],r['lr']) for r in map(json.loads,open(path/'log.jsonl'))]
    assert logs(d)==logs(P/f'formal/KD_S2_{s}/full')
   else:d=Path(old[m,s]['folder']).parent
   risks={}
   for j in (62,124,186,248):
    p=d/f'step{j}/dev.f32'
    assert sha(p)==js(p.parent/'dev.json')['sha']
    risks[j]=risk(y,expit(raw(p)));histories.append(dict(method=m,seed=s,step=j,Brier=risks[j]))
   step=min(risks,key=risks.get)
   if m not in names:assert step==int(old[m,s]['step'])
   folder=d/f'step{step}';z=raw(folder/'dev.f32')
   h=js(folder/'weights.json')['adapter'];t=best_dev_threshold(y,expit(z))['threshold'];ab=fit(z)
   out.append(dict(name=name,method=m,seed=s,step=step,dev=risks[step],threshold=t,platt_a=ab[2,0],platt_b=ab[2,1],intercept=ab[3,1],folder=str(folder),adapter=h))
   def reuse(task,p,n,start=0):
    dest=R/task/(name+'.f32');v=p.read_bytes()[start*4:];assert len(v)==n*4
    if not dest.exists():dest.write_bytes(v)
    assert dest.read_bytes()==v
    registry.append(dict(name=name,task=task,source=str(p),sha=sha(dest)))
   reuse('Dev',folder/'dev.f32',500)
   if m not in names:
    reuse('PB',Path(old[m,s]['file']),3400);reuse('Ext',O/'pb/external'/(name+'.f32'),32)
   if m in methods and h in known:
    f=D/known[h]/'scores.f32';assert sha(f)==js(f.parent/'metrics.json')['sha']
    reuse('Math',f,4000,3400)
 dump('freeze',out);dump('history',histories);dump('registry',registry)
 print(len(out),'models; reused Math',len(list((R/'Math').glob('*.f32'))))
 if len(out)==60:
  (R/'dev.lock').write_text(sha(R/'freeze.csv'))
if __name__=='__main__':freeze()

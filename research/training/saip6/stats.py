from freeze import *
import hashlib,ctypes,re
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score,average_precision_score
from collections import defaultdict
D=Path('results/math_track_c_final_closure/blind')
ext='external' in sys.argv
prefix='External' if ext else 'PB'
cal=['Raw','TS','Platt','Intercept']
metrics=['Brier','NLL','ECE','AUROC','AP']+(['PairAcc'] if ext else [])
if ext:
 grp=[r['id'] for r in json.load(open(O/'external.json'))];Y=np.tile([1,0],len(grp)//2).astype('i')
else:
 for f,k in [('inputs.jsonl','sha'),('labels.json','labels')]:assert hashlib.sha256((D/f).read_bytes()).hexdigest()==json.load(open(D/'manifest.json'))[k]
 Y=np.array(json.load(open(D/'labels.json'))['pb'],'i')
 grp=[re.sub(r'\s+',' ',r['problem']).strip() for r in map(json.loads,open(D/'inputs.jsonl'))][:len(Y)]
G,idx=np.unique(grp,return_inverse=True);rng=np.random.default_rng(61032)
W=np.ones((10001,len(Y)),np.uint16)
for b in range(1,len(W)):W[b]=np.bincount(rng.integers(len(G),size=len(G)),minlength=len(G))[idx]
print(prefix,len(G),flush=True)
lib=ctypes.CDLL(str(Path(__file__).with_name('r6boot.so').resolve()))
def fit(z):
 def f(ab):
  a,b=ab;u=a*z+b;e=expit(u)-y
  return (np.logaddexp(0,u)-y*u).sum(),np.array([e@z,e.sum()])
 def solve(bounds):
  r=minimize(f,[1e-6,0],jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=1000,ftol=1e-12))
  assert r.success or np.linalg.norm(f(r.x)[1])<1e-4,r
  return r.x
 return np.array([[1,0],solve([(1e-6,100),(0,0)]),solve([(1e-6,100),(None,None)]),[1,brentq(lambda t:expit(z+t).mean()-y.mean(),-500,500)]])
def one(r):
 m=r['method'];s=int(r['seed']);rule=r['rule']
 path=O/'pb/external'/f'{m}_{s}.f32' if ext else Path(r['file'])
 if not path.exists():return
 z=load(Path(r['folder'])/'dev.f32');v=load(path)
 assert len(v)==len(Y) and np.isfinite(v).all()
 ab=fit(z);Z=v[:,None]*ab[:,0]+ab[:,1];p=expit(Z)
 order=np.argsort(-v).astype('i');end=np.r_[np.diff(v[order])!=0,True].astype('i')
 nll=-np.log(np.clip(np.where(Y[:,None],p,1-p),1e-12,1))
 cache=O/'boot'/(prefix+hashlib.sha256(z.tobytes()+v.tobytes()+Y.tobytes()+idx.tobytes()).hexdigest()+'.npy')
 if cache.exists():a=np.load(cache)
 else:
  a=np.zeros((len(W),14))
  lib.calc(len(Y),len(W),*[ctypes.c_void_p(x.ctypes.data) for x in (W,Y,order,end,p,nll,a)])
  np.testing.assert_allclose(a[0,-2:],[roc_auc_score(Y,v),average_precision_score(Y,v)],atol=1e-12)
  np.save(cache,a)
 arr=np.concatenate([a[:,:12].reshape(len(W),4,3),np.repeat(a[:,None,12:],4,1)],2)
 if ext:
  t=W[:,::2]@((np.sign(v[::2]-v[1::2])+1)/2)/len(G)
  arr=np.concatenate([arr,np.tile(t[:,None,None],(1,4,1))],2)
 return (rule,m,s),arr,p,Z,ab
(O/'boot').mkdir(exist_ok=True)
data={};pred={};raw=[]
with ThreadPoolExecutor(6) as pool:
 for result in pool.map(one,[r for r in csv.DictReader(open(O/'selection.csv')) if not ext or r['rule']=='best']):
  if not result:continue
  key,a,p,z,ab=result;data[key]=a;pred[key]=(p,z)
  for c,k in enumerate(cal):raw.append(dict(rule=key[0],method=key[1],seed=key[2],cal=k,slope=ab[c,0],bias=ab[c,1],**dict(zip(metrics,a[0,c]))))
save(prefix+'_metrics',raw)
out=[];decomp=[];seeds=[41,42,43]
def report(rule,name,measure,seed,x):
 for c,k in enumerate(cal):
  for j,metric in enumerate(metrics):
   a=x[:,c,j];lo,hi=np.quantile(a[1:],[.025,.975])
   out.append(dict(rule=rule,contrast=name,effect=measure,seed=seed,cal=k,metric=metric,value=a[0],lo=lo,hi=hi,p=(1+(abs(a[1:]-a[0])>=abs(a[0])).sum())/len(a),holm='',groups=len(G)))
def emit(rule,name,measure,x):
 for s,r in zip(seeds,x):report(rule,name,measure,s,r)
 report(rule,name,measure,'mean',np.mean(x,0))
sign=np.array([1,1,1]+[-1]*(len(metrics)-3))
for rule in ['best','124','248']:
 effects={}
 for name,ms in dict(QS=['S2','S5','S8','S4'],QM=['QM00','QM01','QM10','S10'],LS=['LS00','LS01','LS10','LS11'],LM=['LM00','LM01','LM10','LM11'],Raw=['S1','S1','S3','S3']).items():
  if not all((rule,m,s) in data for m in ms for s in seeds):continue
  x=np.array([[data[rule,m,s] for s in seeds] for m in ms])
  low=(x[0]-x[1])*sign;high=(x[2]-x[3])*sign;effects[name]=low-high
  for label,v in [('H128',low),('H512',high),('I',low-high)]:emit(rule,name,label,v)
  for si,s in enumerate(seeds):
   p,z=np.moveaxis(np.array([pred[rule,m,s] for m in ms]),1,0)
   a=p[2]-p[0];b=p[1]-p[0];c=p[3]-p[2]-p[1]+p[0];l=z[3]-z[2]-z[1]+z[0]
   terms=np.array([2*a*b,2*(p[0]+a+b-Y[:,None])*c,c*c]).mean(1)
   np.testing.assert_allclose(terms.sum(0),effects[name][si,0,:,0],atol=1e-11)
   for i,k in enumerate(cal):decomp.append(dict(rule=rule,method=name,seed=s,cal=k,quadratic=terms[0,i],cross=terms[1,i],square=terms[2,i],nonadd=terms[1:,i].sum(),I=terms[:,i].sum(),prob_c=c[:,i].mean(),prob_rms=np.sqrt(terms[2,i]),logit_c=l[:,i].mean(),logit_rms=np.sqrt(np.mean(l[:,i]**2))))
 for a,b in [('QS','QM'),('LS','LM'),('QS','LS'),('QM','LM')]:
  if a in effects and b in effects:emit(rule,a+'-'+b,'diffI',effects[a]-effects[b])
for i,ms in enumerate([['S2','S1','QM00'],['S4','S3','S10']]):
 a='P3'+str(i)
 for b in ms+['P1'+str(i),'P2'+str(i)]:
  if all(('best',m,s) in data for m in (a,b) for s in seeds):emit('best',a+' vs '+b,'P3gain',[(data['best',b,s]-data['best',a,s])*sign for s in seeds])
families=defaultdict(list)
for r in out:
 if r['seed']=='mean':families[r['rule'],r['effect'],r['cal']].append(r)
for fam in families.values():
 v=0
 for j,r in enumerate(sorted(fam,key=lambda r:r['p'])):
  v=max(v,min(1,r['p']*(len(fam)-j)));r['holm']=v
save(prefix+'_effects',out);save(prefix+'_decomp',decomp)

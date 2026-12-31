from data7 import *
import ctypes
from collections import defaultdict
lib=ctypes.CDLL(str(R/'boot.so'))
def weights(task):
 g,ix=np.unique(groups[task],return_inverse=True)
 rng=np.random.default_rng(61032);w=np.ones((10001,len(ix)),np.uint16)
 for i in range(1,len(w)):w[i]=np.bincount(rng.integers(len(g),size=len(g)),minlength=len(g))[ix]
 return w
def one(r):
 z=val(r,task);p=expit(z)
 u=np.stack([p,expit(float(r['platt_a'])*z+float(r['platt_b'])),p,p],axis=1)
 loss=-np.log(np.maximum(1e-12,np.where(t[:,None],u,1-u)))
 idx=np.argsort(-z).astype('i');end=np.r_[np.diff(z[idx])!=0,True].astype('i')
 a=np.zeros((len(W),14))
 lib.calc(len(z),len(W),*[ctypes.c_void_p(v.ctypes.data) for v in (W,t,idx,end,u,loss,a)])
 np.testing.assert_allclose(a[0,[0,12,13,3]],[risk(p,t),roc_auc_score(t,z),average_precision_score(t,z),risk(u[:,1],t)],atol=1e-12)
 return r['method'],int(r['seed']),a[:,[0,12,13,3]],credit(z,t) if task=='Math' else None
tests=[];inter=[]
def rec(f,m,n,label,j,v):
 lo,hi=np.quantile(v[1:],[.025,.975])
 tests.append(dict(family=f,task=task,first=m,second=n,metric=metrics[j],effect=label,estimate=v[0],lo=lo,hi=hi,p=(1+(abs(v[1:]-v[0])>=abs(v[0])).sum())/len(v),holm='',holm_all_metrics=''))
def pair(f,m,n):
 for j,k in enumerate(metrics):rec(f,m,n,'gain',j,(avg[m][:,j]-avg[n][:,j])*sign[j])
def holm(keys,col):
 sets=defaultdict(list)
 for r in tests:sets[tuple(r[k] for k in keys)].append(r)
 for s in sets.values():
  h=0
  for j,r in enumerate(sorted(s,key=lambda u:u['p'])):
   h=max(h,min(1,(len(s)-j)*r['p']));r[col]=h
if __name__=='__main__':
 assert sha(R/'freeze.csv')==(R/'dev.lock').read_text()
 mx,pa,pb,my=names
 for task in ['PB','Math']:
  W=weights(task);t=Y[task].astype('i');per={}
  metrics=['Brier','AUROC','AP','Platt']+(['BoN8'] if task=='Math' else [])
  sign=np.array([-1,1,1,-1,1][:len(metrics)])
  with ThreadPoolExecutor(6) as pool:
   for m,s,v,c in pool.map(one,[r for r in read(R/'freeze.csv') if r['method'] in methods or (task=='PB' and r['method'] in ['QM00','QM01'])]):
    if c is not None:v=np.column_stack([v,W[:,::8]@c/500])
    per[m,s]=v
  avg={m:np.mean([per[m,s] for s in seeds],0) for m,s in per if s==41}
  for m in ['S4','P11','P31','S10',mx,'S3','QM10']:pair('A','P21',m)
  for m in ['S3','S8','QM10',my,'P21']:pair('B',pb,m)
  p2=['P20',pa,pb,'P21'];base=['S2','S5','S8','S4']
  for a,b in zip(p2,base):pair('C',a,b)
  if task=='Math':
   for a,b,c in [('P21','S4',mx),(pb,'S8',my)]:
    for m in ['S3',b,c]:pair('D',a,m)
  else:
   vals={}
   for algo,keys in [('SAIP',base),('Mix',['QM00','QM01','QM10','S10']),('P2',p2)]:
    def effect(x):
     a,b,c,d=x
     return np.array([(b-a)*sign,(d-c)*sign,((b-a)-(d-c))*sign])
    vals[algo]=effect([avg[k] for k in keys])
    for s in [*seeds,'mean']:
     v=effect([per[k,s] for k in keys]) if s!='mean' else vals[algo]
     for j in [0,1]:
      for k,label in enumerate(['H128','H512','I']):
       l,h=np.quantile(v[k,1:,j],[.025,.975])
       inter.append(dict(method=algo,seed=s,metric=metrics[j],effect=label,value=v[k,0,j],lo=l,hi=h))
      if s=='mean':rec('I',algo,'zero','I',j,v[2,:,j])
   for j in [0,1]:
    for a in ['SAIP','Mix']:rec('diffI',a,'P2','diffI',j,vals[a][2,:,j]-vals['P2'][2,:,j])
   np.testing.assert_allclose([vals[a][2,0,0] for a in ['SAIP','Mix']],[.02404856,.01792009],atol=1e-7)
 holm(['family','task','metric'],'holm');holm(['family','task'],'holm_all_metrics')
 dump('tests',tests);dump('interaction',inter)

import pandas as pd
from freeze8 import *
from data7 import Y,groups,keep,credit
import ctypes,re,pandas as pd
from sklearn.metrics import roc_curve,average_precision_score
from collections import defaultdict
assert os.environ['CUDA_VISIBLE_DEVICES']==''
root9=Path(__file__).resolve().parent
R=root9.parent/'round8_unified_maintable'
old=root9.parent/'round7_shrinkage_closure'
A=Path('results/acl_arr_rebuttal_exp/supplement')
def load(d,sp,gold):
 f=d/(sp+'_predictions.jsonl')
 fs=[f] if f.exists() else [d/f'{sp}_{i}.jsonl' for i in range(8)]
 rows=[r for f in fs for r in map(json.loads,open(f))]
 ix={r.get('image_id',r.get('id')):r for r in rows}
 assert len(ix)==len(gold)==len(rows) and all(ix[r['id']].get('label',r['label'])==r['label'] for r in gold),d
 z=np.array([ix[r['id']].get('logit_fp32',ix[r['id']].get('z')) for r in gold])
 assert np.isfinite(z).all() and np.array_equal(z,z.astype('f')),d
 return z
def gold(ds,sp):return js(A/'hm1593.json' if sp=='unseen' else Path('../datasets','hateful_memes' if ds=='HM' else 'evade-bench',sp+'_seen.json'))
lib=ctypes.CDLL(str(R/'bootstrap8.so'));lib.calc.restype=None
M=['AUROC','AP','F1_05','F1_dev','Brier','Platt']
tests=[];metrics=[];terms=[];audit=[]
def weights(y,g):
 rng=np.random.default_rng(42)
 if g is None:sets=[np.flatnonzero(y==i) for i in range(2)]
 else:
  keys,ix=np.unique(g,return_inverse=True);sets=[np.arange(len(keys))]
 w=np.ones((10001,len(y)),np.uint16)
 for a in sets:
  for j in range(1,len(w),100):
   b=rng.choice(a,(100,len(a)))
   if g is None:
    w[j:j+100,a]=0;np.add.at(w[j:j+100],(np.arange(100)[:,None],b),1)
   else:
    u=np.zeros((100,len(a)),np.uint16);np.add.at(u,(np.arange(100)[:,None],b),1);w[j:j+100]=u[:,ix]
 return w
def quality(ds,k,sp,z):
 assert np.isfinite(z).all() and len(z)
 h=int(np.sum(4*z==np.round(4*z)));u=len(np.unique(z))/len(z);g=h/len(z)
 audit.append(dict(pair=ds,split=sp,channel=k,n=len(z),unique=u,hits=h,grid=g,status='PASS' if u>=.995 and g<.0001 else 'FLAG'))
 return u,g
def evaluate(ds,sp,k,y,z,v,W=None):
 y=np.ascontiguousarray(y,'i');z=np.ascontiguousarray(z,float);p=expit(z);q=expit(float(v['platt_a'])*z+float(v['platt_b']))
 t=float(v['threshold']);h=float(v['t10']);a=expit(z+float(v['intercept']))
 ix=np.argsort(-z).astype('i');end=np.r_[np.diff(z[ix])!=0,True].astype('i')
 if W is None:W=np.ones((1,len(z)),np.uint16)
 o=np.zeros((len(W),6));lib.calc(len(z),len(W),*[ctypes.c_void_p(x.ctypes.data) for x in (W,y,ix,end,p,q)],ctypes.c_double(t),ctypes.c_void_p(o.ctypes.data))
 np.testing.assert_allclose(o[0],[roc_auc_score(y,z),average_precision_score(y,z),macro_f1_at_threshold(y,p,.5),macro_f1_at_threshold(y,p,t),risk(y,p),risk(y,q)],atol=1e-12,rtol=0)
 u,g=quality(ds,k,sp,z);f,r,_=roc_curve(y,z);r5,r10=np.interp([.05,.1],f,r)
 row=dict(task=ds,split=sp,name=k,n=len(z),**dict(zip(M,o[0])),Intercept=risk(y,a),ECE=abs(np.bincount(np.minimum((15*p).astype(int),14),weights=p-y)).sum()/len(y),R5=r5,R10=r10,Rec_d=(p[y==1]>=h).mean(),FPR_d=(p[y==0]>=h).mean(),unique=u,grid=g,BoN8='',pairs='')
 if sp in ['Math500','Math391']:
  cr=credit(z,y);b=W[:,::8]@cr/len(cr);row['BoN8']=b[0];o=np.c_[o,b]
 if sp=='Ext':row['pairs']=np.mean(z[::2]>z[1::2])+.5*np.mean(z[::2]==z[1::2])
 metrics.append(row)
 return o
def decomp(ds,k,y,z,q):
 quality(ds,k,'Dev',z);p=expit(z);a=risk(y,q);b=risk(p,q);c=2*np.mean((q-y)*(p-q));s=risk(y,p)
 e=abs(a+b+c-s);assert e<1e-12
 terms.append(dict(task=ds,name=k,teacher=a,imitation=b,cross=c,student=s,error=e))
def holm(rows,k):
 h=0
 for i,v in enumerate(sorted(rows,key=lambda v:v['p'])):
  h=max(h,min(1,(len(rows)-i)*v['p']));v[k]=h
new=['AMiD','CSD','AED']
names9=['Gated SAIP','Veto Raw']+new
seeds9=[41,42,43]
def vision(ds,sp):
 hm=ds=='HM';d=root9/ds.lower();gold0=gold(ds,sp)
 y=np.array([r['label'] for r in gold0]);assert len(y)==(1593 if sp=='unseen' else 1000 if hm else 2000)
 hist={r['name']:r for r in read(R/'vision_full.csv') if r['task']==ds}
 locked=js(d/'frozen_dev_thresholds.json');assert len(locked)==9
 def get(m,s):
  if m in new:
   k=f'R9_{ds}_KD_{m}_{s}';v=locked[k]
   if sp=='test':
    for j in ([1,2,3] if hm else [1]):
     path=d/k/'full'/f'epoch{j}' if hm else d/k
     quality(ds,k,'dev'+str(j),load(path,'dev',gold(ds,'dev')))
   return v,load(d/k/'test' if hm else d/k,sp,gold0)
  tag=(('SAIP10' if sp=='test' else 'SAIP') if hm else 'SAIP') if m=='Gated SAIP' else ('M05a' if hm else 'Veto')
  k=f'{tag}_{s}'
  return hist[k],np.load(R/'history'/f'{ds}_{k}.npz')[sp]
 runstats(ds,sp,y,np.array([r['id'] for r in gold0]),get)
def math9():
 db={}
 for f in ['pilot','new']:db.update({i:v['z'] for (i,j,h),v in data(Path('results/saip_round3')/f).items() if j==0 and h==512})
 t=np.array([db[i] for i in range(500)])/3
 teacher=expit(t)
 w=1-(np.logaddexp(0,t)-teacher*t)/np.log(2)
 qstar=expit(w*t/np.maximum(1-w,1e-15))
 for path in (root9,old,R):assert sha(path/'freeze.csv')==(path/'dev.lock').read_text()
 for sp in ['PB','Math391']:
  task='PB' if sp=='PB' else 'Math'
  ix=slice(None) if sp=='PB' else np.repeat(keep,8)
  def get(m,s):
   path=old if m=='Gated SAIP' else R if m=='Veto Raw' else root9
   tag='P21' if path==old else 'R8_Math512_VetoRaw' if path==R else 'R9_Math512_KD_'+m
   k=f'{tag}_{s}';v=next(a for a in read(path/'freeze.csv') if a['name']==k)
   f=Path(v['folder']);z=raw(f/'dev.f32')
   if path==old:v=freeze(Y['Dev'],z)
   if path==root9 and sp=='PB':
    for j in [62,124,186,248]:quality('Math',k,'step'+str(j),raw(f.parent/f'step{j}/dev.f32'))
    decomp('Math',k,Y['Dev'],z,qstar if m=='AED' else teacher)
    terms[-1]['reference']='AED optimal q' if m=='AED' else 'Raw512 T=3'
    if m=='AED':
     decomp('Math',k,Y['Dev'],z,teacher);terms[-1]['reference']='Raw512 T=3'
   return v,raw(path/task/(k+'.f32'))[slice(None) if path==root9 else ix]
  runstats('Math',sp,Y[task][ix],np.array(groups[task])[ix],get)
def runstats(ds,sp,y,g,get):
 print(ds,sp,len(y),len(set(g)),flush=True)
 W=weights(y,g);vals={}
 for m in names9:
  vv=[]
  for s in seeds9:
   v,z=get(m,s);assert len(z)==len(y)
   vv.append(evaluate(ds,sp,m+'_'+str(s),y,z,v,W)[:,[0,4]])
   metrics[-1].update(method=m,seed=s)
  vals[m]=np.mean(vv,axis=0)
 for m in names9[1:]:
  for j,key in enumerate(['AUROC','Brier']):
   a=(vals[names9[0]]-vals[m])[:,j];assert np.isfinite(a).all()
   lo,hi=np.quantile(a[1:],[.025,.975])
   tests.append(dict(task=ds,split=sp,baseline=m,metric=key,delta=a[0],lo=lo,hi=hi,p=(1+np.sum(abs(a[1:]-a[0])>=abs(a[0])))/len(a),holm=0,holm_global=0))
 holm(tests[-8:],'holm')
def save9():
 holm(tests,'holm_global')
 df=pd.DataFrame(metrics)
 cols=['AUROC','AP','F1_05','F1_dev','R10','Rec_d','FPR_d','Brier','Platt','ECE']
 df[cols[:7]]=df[cols[:7]]*100
 tab=df.groupby(['task','split','method','n'],sort=False)[cols].agg(['mean','std'])
 tab.columns=['_'.join(c) for c in tab.columns];tab=tab.reset_index()
 avg=tab[tab.split.isin(['test','PB'])].groupby('method')[[x+'_mean' for x in ['AUROC','AP','F1_dev','Brier','ECE']]].mean()
 for c in list(avg.columns):avg[c+'_rank']=avg[c].rank(ascending=c.startswith(('Brier','ECE')))
 avg=avg.sort_values('AUROC_mean',ascending=False).reset_index()
 for key,tb in dict(summary=tab,ranking=avg,seeds=df,holm=pd.DataFrame(tests),audit=pd.DataFrame(audit),flags=pd.DataFrame(audit).query("status=='FLAG'"),risk=pd.DataFrame(terms)).items():tb.to_csv(root9/(key+'.csv'),index=False)
if __name__=='__main__':
 vision('EVADE','test')
 if len(sys.argv)==1:
  vision('HM','test');vision('HM','unseen');math9()
  assert len(tests)==40 and len(metrics)==75
  save9()

from history import *
import ctypes,re
from sklearn.metrics import roc_curve,average_precision_score
from collections import defaultdict
from scipy.special import softmax
from itertools import product
from data7 import groups,Y,credit,keep,pb
from history import R
lib=ctypes.CDLL(str(R/'bootstrap8.so'));lib.calc.restype=None
M=['AUROC','AP','F1_05','F1_dev','Brier','Platt']
tests=[];metrics=[];terms=[];audit=read(R/'cache_audit.csv')+read(R/'checkpoint_audit.csv')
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
def splitkey(k):return re.sub('_(41|42|43)$','',k)
def compare(ds,sp,vals,methods):
 groups=defaultdict(list)
 for k,a in vals.items():groups[splitkey(k)].append(a)
 avg={k:np.mean(a,0) for k,a in groups.items() if len(a)==3 or k in ('Zero','ZeroShot','E20')}
 for m in methods:
  assert m in avg
  for n in avg:
   if m==n:continue
   diff=avg[m]-avg[n]
   for j,metric in enumerate((M+['BoN8'])[:diff.shape[1]]):
    if ds=='Math' and j==2:continue
    a=diff[:,j];lo,hi=np.quantile(a[1:],[.025,.975])
    tests.append(dict(task=ds,split=sp,method=m,baseline=n,metric=metric,delta=a[0],lo=lo,hi=hi,p=(1+np.sum(abs(a[1:]-a[0])>=abs(a[0])))/len(a),holm=0,holm_global=0))
def holm(rows,k):
 h=0
 for i,v in enumerate(sorted(rows,key=lambda v:v['p'])):
  h=max(h,min(1,(len(rows)-i)*v['p']));v[k]=h
def export():
 for key in set((r['task'],r['split']) for r in tests):holm([r for r in tests if (r['task'],r['split'])==key],'holm')
 holm(tests,'holm_global')
 for name,rows in [('tests',tests),('metrics',metrics),('terms',terms),('audit',audit),('flags',[r for r in audit if r['status']=='FLAG'])]:
  if rows:dump(name,rows)
 by=defaultdict(list)
 for r in metrics:by[r['task'],r['split'],splitkey(r['name'])].append(r)
 out=[]
 for (task,sp,m),rows in by.items():
  a=dict(task=task,split=sp,method=m,n=rows[0]['n'],seeds=len(rows))
  for k in list(rows[0])[4:]:
   x=[v[k] for v in rows if v[k]!=''];a[k]=np.mean(x) if x else '';a[k+'_SD']=np.std(x,ddof=1) if len(x)>1 else ''
  out.append(a)
 dump('summary',out)
def visq(ds):
 import saip_risk as core
 import ast
 node=next(x for x in ast.parse(Path('training/evade_pc_opcd_fixed/pc_objectives.py').read_text()).body if getattr(x,'name','')=='witness_or_logits')
 exec(ast.unparse(node),globals())
 if ds in ['HM','EVADE']:
  ids,yy,_,x=core.load(ds,'Qwen3');x=np.array(x);s=core.features(ds,x)[0]['SAIP']
 else:
  a=np.load(R/(ds+'_dev.npz'));x=a['x'];s=a['SAIP']
 z=x[:,0];b=x[:,1:];p=expit(z/4)
 q=dict(Raw=p,SAIP=s,Veto=p,VetoRaw=p,M05a=p,Shrink050=(s+p)/2)
 if ds=='HM':
  old={r['image_id']:r for r in map(json.loads,open('results/hm_8row_seed42/teacher_cache/dev_seen/scores.jsonl'))}
  a=np.array([[old[i][k] for k in ['z_Y','z_A','z_P']] for i in ids])/4
  u,v=expit(a[:,1:]).T;states=np.array(list(product([0,1],repeat=3)));l,g,h=states.T
  q.update(M02=1-(1-u)*(1-v),M03=u*v,M04=softmax(a@states.T-np.log(2)*l*(2-g-h),axis=1)@l)
  mix=expit((.15*z+.85*b[:,0])/4)
  q['R8_HM_ShrinkSAIP_DevRho']=p+.9287970577102789*(s-p)
 else:
  w=js(Path('results/evade_pc_opcd_v3_audit_fixed/frozen_training_config.json'))['pgm_weights']
  eps=np.finfo(float).eps;l=np.log1p(-np.clip(expit(b),eps,1-eps)).sum(1)
  q.update(NoisyOR=expit((np.log(-np.expm1(l))-l)/4),R2Guard=expit(z/4+(np.logaddexp(0,b/4)-np.logaddexp(0,b/4-w)).sum(1)))
  mix=expit((.25*z+.75*b.max(1))/4)
  if ds=='EVADE':
   d={r['id']:r['decomp_logit'] for f in Path('results/evade_competitors_seed42/structured_target_shards_bs32').glob('rank*.jsonl') for r in map(json.loads,open(f))}
   q['EVADEDecomp']=expit(np.array([d[i] for i in ids])/4)
   for k,v in js(R/'evade/constraints.json').items():
    q['R8_EVADE_'+k+'_050']=expit(logit(s)+v[0]) if 'P1' in k else expit(witness_or_logits(np.c_[z+v[0],b],.75)[:,0]/4)
 for k,v in dict(LogitMix=mix,ShrinkMix_050=(p+mix)/2,ShrinkSAIP_025=p+.25*(s-p),ShrinkSAIP_050=(p+s)/2,ShrinkSAIP_075=p+.75*(s-p)).items():q['R8_'+ds+'_'+k]=v
 return q
def vision8(ds,preview=False):
 q=visq(ds);jobs={};d=R/ds.lower();hm=ds=='HM';spans=['test','unseen'] if hm else ['test']
 dev=gold(ds,'dev');y=np.array([r['label'] for r in dev])
 if ds in ['HM','EVADE']:
  for row in read(R/'vision_full.csv'):
   if row['task']!=ds:continue
   k=row['name'];jobs[k]=(row,dict(np.load(R/'history'/(ds+'_'+k+'.npz'))))
  if not preview:
   for k,v in js(d/'frozen_dev_thresholds.json').items():
    a=dict(dev=load(Path(v['adapter']) if hm else d/k,'dev',dev))
    for sp in spans:a[sp]=load(d/k/'test' if hm else d/k,sp,gold(ds,sp))
    jobs[k]=v,a
   assert len(jobs)==(41 if hm else 41)
  methods=['R8_HM_ShrinkSAIP_DevRho','R8_HM_ShrinkSAIP_050'] if hm else ['SAIP','R8_EVADE_ShrinkSAIP_050']
 else:
  for folder in (R/'family'/ds).glob('*/frozen.json'):
   jobs[folder.parent.name]=js(folder),{sp:load(folder.parent,sp,gold(ds,sp)) for sp in ['dev','test']}
  assert len(jobs)==20
  methods=['SAIP','Shrink050']
 for k,(v,a) in jobs.items():
  m=splitkey(k)
  if m in ("Raw10","SAIP10"):m=m[:-2]
  if m in q:decomp(ds,k,y,a['dev'],q[m])
  else:assert m in ('Teacher','Zero','ZeroShot','E20','Hard','Frechet');quality(ds,k,'Dev',a['dev'])
 for sp in spans:
  y=np.array([r['label'] for r in gold(ds,sp)]);W=weights(y,None) if not preview else None
  vals={k:evaluate(ds,sp,k,y,a[sp],v,W) for k,(v,a) in jobs.items() if sp in a}
  if hm and sp=='test':
   for method in ['Raw','SAIP']:
    for seed in seeds:vals.pop(key(method,seed))
  if not preview:compare(ds,sp,vals,methods)
def math8(preview=False):
 old=Path('results/round7_shrinkage_closure')
 _,yd,q=devdata();db={}
 for f in ['pilot','new']:db.update(data(Path('results/saip_round3')/f))
 b=[np.array([db[i,j+1,512]['z'] for j in range(int(v['steps']))])/3 for i,v in enumerate(read('results/saip_round3/dev_index.csv'))]
 q['S9']=expit([min(v) for v in b])
 q.update(R8_Math512_ProductAND=np.array([expit(v).prod() for v in b]),R8_Math512_R2Guard=expit(logit(q['S3'])+[np.log((1+expit(v))/2).sum() for v in b]),R8_Math512_VetoRaw=q['S3'],R8_Math512_ShrinkSAIP_DevRho=q['S3']+.742344*(q['S4']-q['S3']))
 jobs={}
 for path in ([old] if preview else [old,R]):
  assert sha(path/'freeze.csv')==(path/'dev.lock').read_text()
  for row in read(path/'freeze.csv'):
   m=row['method'];k=row['name']
   if path==old and m not in ['S3','S4','S10','P21','R7_ShrinkMix_512_512','S8','R7_P2_SAIP_512_128']:continue
   folder=Path(row['folder']);z=raw(folder/'dev.f32')
   assert sha(folder/'dev.f32')==js(folder/'dev.json')['sha']
   assert row['adapter']==js(folder/'weights.json')['adapter']
   decomp('Math',k,yd,z,q[m])
   if m=='S9':
    row9=next(r for r in read(O/'selection.csv') if r['method']==m and r['rule']=='best' and r['seed']==row['seed'])
    a=dict(PB=raw(Path(row9['file'])),Ext=raw(O/'pb/external'/(k+'.f32')),Math=raw(R/'Math'/(k+'.f32')))
   else:a={sp:raw(path/sp/(k+'.f32')) for sp in ['PB','Ext','Math']}
   jobs[k]=freeze(yd,z),a
 z=raw(F/'dev/ZeroShot/dev.f32');test=raw(D/'ZeroShot/scores.f32')
 jobs['ZeroShot']=freeze(yd,z),dict(PB=test[:3400],Math=test[3400:])
 if preview:
  for row in read(O/'selection.csv'):
   if row['method']=='S9' and row['rule']=='best':
    k='S9_'+row['seed'];jobs[k]=freeze(yd,raw(Path(row['folder'])/'dev.f32')),dict(PB=raw(Path(row['file'])))
 if not preview and (R/"teacherend").exists():
  results=[v for file in (R/'PB512').glob('overall*.json') for v in js(file)]
  assert len(results)==3400 and sorted(r['i'] for r in results)==list(range(3400)) and all(r['cap']==512 for r in results)
  jobs['Teacher512']=js(R/'teacher.lock'),dict(PB=np.array([r['z'] for r in sorted(results,key=lambda r:r['i'])]))
  assert len(jobs)==38
 length=np.array([len(r['steps']) for r in pb]);dom=np.array([r['id'].split(':')[0] for r in pb])
 masks={'1-5':length<=5,'6-10':(length>5)&(length<=10),'11+':length>10,**{k:dom==k for k in sorted(set(dom))}}
 for sp in ['PB','Ext','Math500','Math391']:
  task='Math' if sp.startswith('Math') else sp
  mask=np.repeat(keep,8) if sp=='Math391' else np.ones(len(Y[task]),bool)
  y=Y[task][mask];vals={}
  W=None if preview or sp=='Ext' else weights(y,np.array(groups[task])[mask])
  for k,(v,a) in jobs.items():
   if task not in a:continue
   z=a[task][mask];vals[k]=evaluate('Math',sp,k,y,z,v,W)
   if sp=='PB':
    for tag,ix in masks.items():evaluate('Math','PB_'+tag,k,y[ix],z[ix],v)
  if W is not None:compare('Math',sp,vals,['P21','R8_Math512_ShrinkSAIP_DevRho'])
if __name__=='__main__':
 for task in ['HM','EVADE','InternVL3','Qwen25VL']:
  vision8(task);print(task,len(tests),flush=True)
 math8();export()

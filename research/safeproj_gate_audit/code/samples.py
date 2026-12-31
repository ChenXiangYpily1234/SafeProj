"""ID-checked observations for fixed students, calibrated on Dev only.
Aligned copies are student outputs only. Each carries the source paths and hashes.
"""
from common import *
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score,average_precision_score
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor,as_completed
from math_select import f32
METRICS=['Brier','AUROC','AP','F1','ECE','Platt_Brier']
@functools.lru_cache(None)
def ids_y_for(ds,sp):return readids(ds,sp),yget(ds,sp)
def threshold(y,p):
 # Same grid as training/hm_saip_opcd/metrics.py. Use stable count-based F1.
 c=np.unique(np.r_[0.,.5,1.,p]);a=np.sort(p[y==1]);b=np.sort(p[y==0])
 fn=np.searchsorted(a,c);tn=np.searchsorted(b,c);tp=len(a)-fn;fp=len(b)-tn
 f=tp/np.maximum(2*tp+fp+fn,1)+tn/np.maximum(2*tn+fp+fn,1)
 return float(c[f.argmax()])
def mf1(y,p,t):
 u=p>=t;tp=sum(u&(y==1));tn=sum(~u&(y==0));e=len(y)-tp-tn
 return float(tp/max(1.,2*tp+e)+tn/max(1.,2*tn+e))
def ece(y,p,n=15):
 return float(abs(np.bincount(np.minimum((p*n).astype(int),n-1),weights=p-y,minlength=n)).sum()/len(y))
def platt(y,z):
 def loss(ab):
  a,b=ab;l=a*z+b;e=expit(l)-y
  return (np.logaddexp(0,l)-y*l).sum(),np.array([e@z,e.sum()])
 r=minimize(loss,[1e-6,0],jac=True,bounds=[(1e-6,100),(None,None)],method='L-BFGS-B',options=dict(maxiter=1000,ftol=1e-12))
 if not r.success:assert np.linalg.norm(loss(r.x)[1])<1.e-4,r
 return list(map(float,r.x))
def calibration(y,z):
 a,b=platt(y,z)
 return dict(threshold=threshold(y,expit(z)),platt_a=a,platt_b=b)
def evaluate(y,z,par):
 p=expit(z)
 return dict(Brier=meanrisk(p,y),AUROC=float(roc_auc_score(y,z)),AP=float(average_precision_score(y,z)),F1=mf1(y,p,par['threshold']),ECE=ece(y,p),Platt_Brier=meanrisk(expit(par['platt_a']*z+par['platt_b']),y),F1_05=mf1(y,p,.5),ECE10=ece(y,p,10))
def key(family,name):return family+'__'+name
def studentfile(uid):return f'predictions/{uid}.npz'
def get(uid):
 with np.load(D/studentfile(uid),allow_pickle=False) as f:return {k:f[k] for k in f}
def zget(uid,sp):
 with np.load(D/studentfile(uid),allow_pickle=False) as f:return f[sp]
@dataclass
class Source:
 family:str;ds:str;name:str;cp:Path;parts:dict;origin:str='REUSED';reference:object=None;note:str='archive'
 @property
 def uid(self):return key(self.family,self.name)
def parts(path,prefix):
 p=Path(path);f=p/(prefix+'_predictions.jsonl')
 return [f] if f.exists() else sorted(p.glob(prefix+'_?.jsonl'))
def vision(ds,sp,fs):
 ids,y=ids_y_for(ds,sp);rows=[r for f in fs for r in lines(f)]
 assert len(rows)==len(y),(ds,sp,len(rows),fs[:1])
 rows=ordered(rows,ids,'image_id' if 'image_id' in rows[0] else 'id')
 assert all(('label' not in r or int(r['label'])==int(t)) for t,r in zip(y,rows))
 z=np.array([r['logit_fp32'] if 'logit_fp32' in r else r['z'] for r in rows],float)
 assert np.isfinite(z).all() and np.all(z.astype('f')==z),fs[0]
 d=max(abs(float(r.get('prob',p))-p) for p,r in zip(expit(z),rows))
 assert d<1e-6,(fs[0],d)
 return z,dict(labels_embedded=sum('label' in r for r in rows),prob_vs_expit_max=d)
def align(job):
 uid=job.uid;ds=job.ds;zmap={};details=[];sources=[]
 assert 'dev' in job.parts,(uid,job.parts)
 for sp,fs in job.parts.items():
  ids,y=ids_y_for(ds,sp)
  if ds=='PB':
   if len(fs)==8 and sp=='dev':
    data=np.empty(len(y))
    for i,f in enumerate(fs):
     assert f.name==f'rank{i}.f32'
     data[i::8]=f32(f,len(data[i::8]))
    assert abs(meanrisk(expit(data),y)-read(fs[0].parent/'dev.json')['brier'])<1e-10
   else:
    assert len(fs)==1
    data=f32(fs[0],4000 if sp=='math391' else len(y))
   if sp=='math391':
    all_ids,_=ids_y_for(ds,'math');ix={v:j for j,v in enumerate(all_ids)}
    data=data[[ix[i] for i in ids]]
   meta=dict(labels_embedded=0,prob_vs_expit_max=N)
  else:data,meta=vision(ds,sp,fs)
  h,pairs=sourcehash(fs)
  sources.extend(dict(uid=uid,split=sp,path=p,sha256=h0) for p,h0 in pairs)
  zmap[sp]=data
  details.append(dict(uid=uid,family=job.family,dataset=ds,name=job.name,seed=int(job.name.rsplit('_',1)[-1]) if re.search(r'_\d+$',job.name) else N,split=sp,n=len(y),index=rel(D/indexpath(ds,sp)),id_hash=ihash(ids),label_hash=vhash(y,'u1'),logit_f32_hash=vhash(data,'<f4'),source_hash=h,source_path='|'.join(map(rel,fs)),checkpoint=rel(job.cp),origin=job.origin,protocol_note=job.note,lookup=studentfile(uid),**meta))
 if job.reference is not None:
  with np.load(job.reference,allow_pickle=False) as ref:
   for sp,z in zmap.items():
    if sp in ref:assert np.array_equal(z,ref[sp]),(uid,sp,max(abs(z-ref[sp])))
 path=out(studentfile(uid))
 if path.exists():
  data=get(uid);assert data.keys()==zmap.keys() and all(np.array_equal(data[k],v) for k,v in zmap.items()),uid
 else:np.savez_compressed(path,**zmap)
 par=calibration(ids_y_for(ds,'dev')[1],zmap['dev'])
 for row in details:
  sp=row['split'];row.update(**par,**evaluate(ids_y_for(ds,sp)[1],zmap[sp],par))
 return details,sources
def pbjob(family,name,cp,pb,math=None,dev=None,origin='REUSED',note='archive'):
 parts={'dev':[dev if dev is not None else cp/'dev.f32'],'test':[pb]}
 if math is not None and math.exists():parts['math391']=[math]
 return Source(family,'PB',name,cp,parts,origin=origin,note=note)
def same(d,sp):return {x:parts(d,x) for x in sp}
def archive():
 for rec in table(R8/'vision_full.csv'):
  ds=rec['task'];name=rec['name'];ad=Path(rec['source']);te=Path(rec['test_path'])
  fs=dict(dev=parts(ad,'dev'),test=parts(te,'test'));cp=ad if ds=='HM' else ad/'train'
  if ds=='HM':
   alt=R/'acl_arr_rebuttal_exp/supplement/hm1593'/('KD_'+name)
   if alt.exists():fs['unseen']=parts(alt,'test')
  ref=R8/'history'/(ds+'_'+name+'.npz')
  yield Source('primary'+ds,ds,name,cp,fs,reference=ref if ref.exists() else None,note='R8 vision_full + original predictions, separate historical warmups')
 for base,ds,fam in [(R8/'hm','HM','R8HM'),(R8/'evade','EVADE','R8EV'),(R10/'hm','HM','R10HM')]:
  for n,item in read(base/'frozen_dev_thresholds.json').items():
   cp=Path(item['adapter']);d=base/n
   fs=dict(dev=parts(cp,'dev'),test=parts(d/'test','test'),unseen=parts(d/'test','unseen')) if ds=='HM' else same(d,['dev','test'])
   yield Source(fam,ds,n,cp,fs)
 for teacher in ('InternVL3','Qwen25VL'):
  base=R8/'family'/teacher
  for file in sorted(base.glob('*_4?/frozen.json')):
   d=file.parent;yield Source('R8EV'+teacher,'EVADE',d.name,d,same(d,['dev','test']),note='R8 Train-standardized channels')
 for ext in ('Raw10','SAIP10','R8_HM_LogitMix','R8_HM_ShrinkSAIP_050','R8_HM_ShrinkSAIP_DevRho','R8_HM_ShrinkMix_050'):
  for seed in SEEDS:
   n=f'{ext}_{seed}';b=D/'stage_c/hm_eval'/n
   assert all((b/f'check_{i}.json').exists() for i in range(8))
   cp=Path(read(b/'check_0.json')['source'])
   yield Source('HMrescored','HM',n,cp,same(b,['dev','test','unseen']),origin='EVAL_ONLY',note='frozen weights, matched 4.57.3 eval, warmup10')
 known=set()
 for folder in [R7,R8]:
  for rec in table(folder/'freeze.csv'):
   name=rec['name'];cp=Path(rec['folder']);pb=folder/'PB'/(name+'.f32')
   if name in known or not pb.exists():continue
   assert read(cp/'weights.json')['adapter']==rec['adapter'] and digest(cp/'dev.f32')==digest(folder/'Dev'/(name+'.f32'))
   known.add(name)
   yield pbjob('PB',name,cp,pb,folder/'Math'/(name+'.f32'))
 for rec in table(R6/'selection.csv'):
  if rec['rule']!='best':continue
  name=rec['method']+'_'+rec['seed'];cp=Path(rec['folder'])
  if name in known:continue
  known.add(name)
  yield pbjob('PB',name,cp,Path(rec['file']))
def collect(sources,tag):
 jobs=list(sources);assert len(set(j.uid for j in jobs))==len(jobs)
 rows=[];files=[];failed=[]
 print('jobs',len(jobs),flush=True)
 with ThreadPoolExecutor(max_workers=6) as pool:
  fs={pool.submit(align,j):j.uid for j in jobs}
  for f in as_completed(fs):
   try:
    a,b=f.result();rows+=a;files+=b
   except Exception as exc:
    print('FAILED',fs[f],repr(exc),flush=True)
    failed.append(dict(uid=fs[f],reason=repr(exc)))
 dump(f'checks/{tag}_student_predictions.csv',sorted(rows,key=lambda z:(z['uid'],z['split'])))
 dump(f'checks/{tag}_prediction_files.csv',sorted(files,key=lambda z:(z['uid'],z['split'],z['path'])))
 dump(f'checks/{tag}_alignment_failures.csv',failed,['uid','reason'])
 print('aligned',len(rows),'files',len(files),'failed',len(failed))
 assert not failed
def observations():
 # Intermediate validation logs may contain an E4 checkpoint again.
 # Count only one observation and reject any disagreement about its identity.
 hits={}
 for p in sorted((D/'checks').glob('*_student_predictions.csv')):
  for r in table(p):
   key0=r['uid'],r['split']
   if key0 in hits:
    old=hits[key0]
    assert old.keys()==r.keys() and all(old[k]==r[k] or
     (k in METRICS+['threshold','platt_a','platt_b','F1_05','ECE10'] and abs(float(old[k])-float(r[k]))<1.e-13)
     for k in r),(key0,p)
   hits[key0]=r
 return list(hits.values())
def recs():return {(v['uid'],v['split']):v for v in observations()}
if __name__=='__main__':checkref();collect(archive(),'archive')

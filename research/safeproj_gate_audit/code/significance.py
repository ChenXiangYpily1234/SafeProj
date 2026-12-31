"""Fixed-model paired bootstrap. Frozen families include missing and identical slots for Holm.
The intervals and tests condition on trained seeds and evaluation population.
"""
from policies import *
from bootstrap import B,design,weights,centered_p,holm
import ctypes
@functools.lru_cache(None)
def native():
 f=ctypes.CDLL(str(D/'runtime/weighted_auc.so')).scoredraws
 f.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*6
 f.restype=ctypes.c_int;return f
def scoredraws(w,y,z):
 w=np.ascontiguousarray(w,dtype='<u2');y=np.ascontiguousarray(y,dtype='<i4');z=np.ascontiguousarray(z,dtype='<f8')
 assert w.ndim==2 and w.shape[1]==len(y)==len(z) and set(y)=={0,1} and np.isfinite(z).all()
 loss=(expit(z)-y)**2;ix=np.argsort(z,kind='stable').astype('<i4')
 dst=np.empty((len(w),2));fail=native()(len(y),len(w),*(p.ctypes.data for p in [w,ix,y,z,loss,dst]))
 assert not fail and np.isfinite(dst).all()
 for i in set([0,len(w)//2,len(w)-1]):
  assert abs(dst[i,0]-np.average(loss,weights=w[i]))<1e-13 and abs(dst[i,1]-roc_auc_score(y,z,sample_weight=w[i].astype(float)))<1e-13
 return dst
@functools.lru_cache(maxsize=1)
def design_w(ds,sp,mode):
 w=weights(ds,sp,mode=mode)
 return w,vhash(w,'<u2'),len(design(ds,sp,mode)[1])
class Test:
 def __init__(self,db,mode='group'):self.db=db;self.mode=mode;self.validations=[];self.results={}
 def run(self,uid,sp):
  if (uid,sp) in self.results:return self.results[uid,sp]
  v=self.db[uid,sp];ds=v['dataset'];ids,y=ids_y_for(ds,sp)
  z=zget(uid,sp)
  assert (v['id_hash'],v['label_hash'],v['logit_f32_hash'])==(ihash(ids),vhash(y,'u1'),vhash(z,'<f4'))
  w,sig,ng=design_w(ds,sp,self.mode);p=np.array([float(v['Brier']),float(v['AUROC'])])
  f=out('draws/test/'+self.mode+'/'+uid+'_'+sp+'.npz')
  identity=sha((sig+v['logit_f32_hash']+v['id_hash']+v['label_hash']+digest(D/'code/weighted_auc.cpp')).encode())
  if f.exists():
   with np.load(f,allow_pickle=False) as ar:assert str(ar['identity'])==identity;d=ar['draws']
  else:
   d=scoredraws(w,y,z);np.savez_compressed(f,identity=identity,draws=d,point=p)
  self.validations.append(dict(uid=uid,split=sp,design=self.mode,units=ng,n=len(y),weight_sha256=sig,identity=identity,draws=rel(f),draws_sha256=digest(f)))
  self.results[uid,sp]=(p,d)
  return p,d
 def compare(self,a,b,ds,sp,information,blocked=None):
  rows=[];n=len(ids_y_for(ds,sp)[0]);ng=len(design(ds,sp,self.mode)[1])
  row=dict(**information,split=sp,n=n,n_seeds=3,units=ng,design=self.mode,student_A=a or M,student_B=b or M,delta='A-B',evidence_flag='historical PB, Train overlap, exploratory only' if ds=='PB' and sp=='test' else 'historical cohort, selection exposure not excluded')
  if blocked:status=blocked
  elif not a or not b:status='MISSING_DATA'
  elif not all((f'{x}_{s}',sp) in self.db for x in [a,b] for s in SEEDS):status='MISSING_DATA'
  elif a==b:status='IDENTICAL'
  else:status='VERIFIED'
  if status=='VERIFIED':
   delta=[];draws=[];left=[];right=[]
   for seed in SEEDS:
    va,da=self.run(f'{a}_{seed}',sp);vb,db=self.run(f'{b}_{seed}',sp)
    delta.append(va-vb);draws.append(da-db);left.append(va);right.append(vb)
   d=np.mean(delta,axis=0);rep=np.mean(draws,axis=0)
  for j,metric in enumerate(['Brier','AUROC']):
   r=dict(**row,Metric=metric,Comparison_Status=status,draws=B if status=='VERIFIED' else 0)
   if status=='VERIFIED':
    vals=np.array(delta)[:,j];l,h=ci(rep[:,j]);pval=centered_p(rep[:,j],d[j])
    r.update(Mean_A=np.mean(left,axis=0)[j],Mean_B=np.mean(right,axis=0)[j],**{f'Seed_{s}_Delta':x for s,x in zip(SEEDS,vals)},Mean_Delta=d[j],SD_Delta=np.std(vals,ddof=1),CI_Lower=l,CI_Upper=h,P_Raw=pval,
             point_better='tie' if d[j]==0 else information['Method_A' if (d[j]<0)==(j==0) else 'Method_B'])
   else:
    z=0. if status=='IDENTICAL' else M
    val=np.mean([float(self.db[f'{a}_{s}',sp][metric]) for s in SEEDS]) if status=='IDENTICAL' else M
    r.update(Mean_A=val,Mean_B=val,Seed_41_Delta=z,Seed_42_Delta=z,Seed_43_Delta=z,Mean_Delta=z,SD_Delta=z,CI_Lower=N,CI_Upper=N,P_Raw=N,P_Holm=N,Significant=N,Winner=N,point_better='tie' if status=='IDENTICAL' else M)
   rows.append(r)
  return rows
def correct(rows,count):
 assert len(rows)==count
 holm(rows,slots=count)
 for r in rows:
  r['Holm_slots']=count
  if r['Comparison_Status']=='VERIFIED':
   r['Significant']=r['P_Holm']<=.05;r['Winner']=r['point_better'] if r['Significant'] else 'undetermined'
def core(db,mode):
 vx=views(db);g=gates_table();t=Test(db,mode);rows=[]
 protocol=read(D/'protocol_frozen.json')['e6']
 primary=protocol['primary_contrasts'];allpairs=primary+['M6-'+m for m in protocol['extra_baselines']]+protocol['extra_contrasts']
 for name in protocol['primary_tasks']+protocol['secondary_tasks']:
  v=vx[name];rho,pol=policy_map(v,g[v.k])
  if mode=='labels' and v.ds=='PB':continue
  for pair in allpairs:
   a,b=pair.split('-');fam='primary' if name in protocol['primary_tasks'] and pair in primary else 'exploratory'
   aa,bb=pol.get(a),pol.get(b);note='original protocol matched'
   if name=='HM_seen' and 'M4' in v.extras and pair in ('M5-M3','M6-M4'):
    _,common=policy_map(vx['HM_seen_rescored'],g[v.k])
    aa,bb=common[a],common[b]
    note='same BF16 scoring runtime, historical endpoints vs new continuous controls. Training build may differ'
   if name.startswith('HM_') and pair=='M4-M3' and bb and aa:note='matched BF16 controls, single eval runtime; checkpoint chosen by Dev AUROC'
   flag=None
   if not v.comparable and (aa==v.arms[1] or bb==v.arms[1]):flag='INCOMPARABLE';note=v.memo
   if v.ds=='PB' and b in ('R2Guard','ProductAND','ShrinkMix') and bb:
    note='paired fixed systems, 6 vs 8 training ranks. No target-only attribution'
   if not aa or not bb:note='unavailable configuration or no matched predictions'
   if b=='GatedMix' and name=='PB512_512':note='Table 14 uses S10 Full Mix. Dev grid agrees. Applying the proximal rule to Mix gives Half.'
   if b=='GatedMix' and name in ('HM_seen','HM_unseen','EVADE'):note+=' | Table 14 uses Full Mix. Both recomputed Mix gates agree with Full.'
   if name=='HM_unseen':note+=' | same warmup10 checkpoint as seen, uniform re-evaluation'
   meta=dict(Dataset=v.ds,Setting=name,Method_A=a,Method_B=b,family=fam,contrast=pair,notes=note)
   rows+=t.compare(aa,bb,v.ds,v.split,meta,flag)
  print(name,len(rows),'metrics',flush=True)
 if mode=='group':
  for fam,count in [('primary',42),('exploratory',126)]:
   cur=[r for r in rows if r['family']==fam];correct(cur,count)
   print('Holm',fam,Counter(r['Comparison_Status'] for r in cur),'significant',sum(r['Significant']==True for r in cur),flush=True)
  dump('core_paired_significance.csv',rows)
  dump('checks/core_draw_index.csv',t.validations)
 else:
  for r in rows:r.update(family='sensitivity, no formal multiplicity test',P_Holm=N,Winner=N,Significant=N)
  dump('checks/paired_label_sensitivity.csv',rows)
 return rows
if __name__=='__main__':
 checkref();db=recs()
 for mode in ('group','labels'):core(db,mode)

"""Verify pre-existing R8, HM and gate audit files. Never save newly sampled results.
Only rebuild the old RNG weight digest, in memory, to identify archival .npz files.
"""
from plan import *
import collections,numpy as np,re,sys,shutil
from functools import lru_cache
from scipy.special import expit
from labels import ix
from sklearn.metrics import roc_auc_score
def extra(d):
 u=Path('../datasets/hateful_memes_test_unseen')
 base=u/'source/test_unseen.jsonl';missing=u/'missing-images.csv'
 orig=ix(jl(base),'id');miss=ix(read(missing),'id');seen=ix(read(d/'labels/HM_unseen.csv'),'sample_id')
 assert len(orig)==2000 and len(miss)==407 and len(seen)==1593
 assert set(orig)-set(seen)==set(miss) and set(seen)<=set(orig)
 assert all(int(orig[k]['label'])==int(v['ground_truth']) for k,v in seen.items())
 dump(d/'labels/HM_unseen_excluded_ids.csv',[dict(sample_id=k,reason='outside the archived 1593-image set, listed in missing-images.csv') for k in miss])
 put(d/'labels/HM_unseen_coverage.json',dict(source=str(base),sha256=sha(base),n=2000,already_excluded=407,missing_list=str(missing),missing_list_sha256=sha(missing),paper_test=1593,positive=sum(int(v['ground_truth']) for v in seen.values()),mismatches=0))
 rows=read(d/'summaries/per_seed_metrics.csv');sub={(r['tag'],r['seed']):r for r in rows if r['dataset']==HU and not r['alias_of']}
 src=E/'unseen_scores.csv';out=[]
 for r in read(src):
  if r['route']!='KD' or (r['method'],r['seed']) not in sub:continue
  ref=sub[r['method'],r['seed']]
  deltas={j:abs(float(r[k])-float(ref[j])) for k,j in [('AUROC','auroc'),('AP','ap'),('F1_05','macro_f1_05'),('F1_dev','macro_f1_dev'),('Brier','brier'),('ECE','ece15'),('t','threshold')]}
  e=max(deltas.values());assert e<1e-12 and r['QA']=='PASS',(r['method'],r['seed'],deltas)
  out.append(dict(run_id=ref['run_id'],source=str(src),source_sha256=sha(src),error_max=e,**r))
 assert len(out)==20;dump(d/'summaries/hm_unseen_original_metrics.csv',out)
 src=R/'hm_direct_iv3_supplements/dev_summary.json';orig=js(src);out=[]
 for tag in ('Raw','SAIP'):
  for s in SEEDS:
   v=sub[tag,str(s)];key=tag+'_'+str(s);q=orig['individual'][key]
   e=max(abs(float(q[k])-float(v['dev_'+j])) for k,j in [('auroc','auroc'),('ap','ap'),('brier','brier'),('macro_f1_at_0_5','macro_f1_05'),('macro_f1_at_dev','macro_f1_dev'),('fp','FP_05')])
   assert e<1e-12,(key,e)
   out.append(dict(run_id=v['run_id'],source=str(src),source_sha256=sha(src),key=key,error_max=e,**q))
 dump(d/'summaries/hm_warmup6_dev_original_metrics.csv',out)
 paths=[]
 def hist(src,n,fn):
  data=[v for v in read(src) if fn(v)];assert data
  dst=d/'bootstrap/comparisons'/n;dump(dst,data)
  paths.append(dict(path=str(src),source_sha256=sha(src),packed_file=str(dst.relative_to(d)),rows=len(data),packed_sha256=sha(dst)))
 hist(E/'unseen_bootstrap.csv','hm_unseen_original.csv',lambda r:r['route']=='KD' and r['left']=='SAIP' and r['right'] in set(x[0] for x in sub))
 valid={i['uid'].rsplit('_',1)[0] for i in read(d/'configs/inventory_matched.csv') if i['seed'] in ('41','42','43')}
 hist(G/'checks/paired_label_sensitivity.csv','visual_label_sensitivity.csv',lambda r:r['Setting'] in ('HM_seen','EVADE') and r['student_A'] in valid and r['student_B'] in valid)
 dump(d/'bootstrap/comparisons/additional_sources.csv',paths)
 print('HM unseen matches and extra comparisons',20,[v['rows'] for v in paths],flush=True)
@lru_cache(None)
def weights_hash(label,mode,fraction):
 # Reproduce ONLY the byte digest of the archived design. No estimates are generated or stored.
 rr=read(label);pb='problem_id' in rr[0]
 key='problem_id' if pb else 'sample_id' if mode=='labels' else 'content_group'
 units,inv=np.unique([v[key] for v in rr],return_inverse=True)
 y=np.array([int(v['ground_truth']) for v in rr]);cnt=np.bincount(inv);pos=np.bincount(inv,weights=y).astype(int)
 tags=np.zeros(len(cnt),int) if pb else np.where(pos==0,0,np.where(pos==cnt,1,2))
 n=10000;size=int(np.floor(len(units)*fraction+.5))
 rng=np.random.default_rng(42);offset=rng.random(n) if fraction!=1 else np.zeros(n)
 w=np.zeros((n,len(units)),np.uint16);cum=0;start=np.zeros(n,dtype=int)
 for t in np.unique(tags):
  ids=np.flatnonzero(tags==t);cum+=len(ids);end=np.floor(cum*size/len(units)+offset).astype(int);counts=end-start;start=end
  for count in np.unique(counts):
   sub=np.flatnonzero(counts==count)
   if not count:continue
   for j in range(0,len(sub),250):
    rows=sub[j:j+250]
    np.add.at(w,(rows[:,None],rng.choice(ids,(len(rows),count))),1)
 assert np.all(w.sum(1)==size)
 h=hashlib.sha256()
 for j in range(0,n,250):h.update(w[j:j+250,inv].astype('<u2').tobytes())
 return h.hexdigest(),len(units)
def test_caches(d):
 ix0=G/'checks/core_draw_index.csv';recs={r['draws']:r for r in read(ix0)}
 bind=read(d/'configs/inventory_matched.csv');meta=ix(read(d/'manifest.csv'),'run_id')
 diag={(r['run_id'],r['split']):r for r in read(d/'summaries/prediction_audit.csv')}
 rows=[];cache={};cpp=G/'code/weighted_auc.cpp';ch=sha(cpp)
 for v in bind:
  if v['recovered_split']!='test':continue
  ds=v['dataset'];rid=v['recovered_run'];m=meta[rid];uid=v['uid'];sp=v['split']
  label=d/'labels'/('processbench_test.csv' if ds=='PB' else ds+'_'+sp+'.csv')
  a=diag[rid,'test'];lhs=read(label);lh=digest(np.array([int(r['ground_truth']) for r in lhs],dtype='u1').tobytes())
  for design in (['group'] if ds=='PB' else ['group','labels']):
   src=G/'draws/test'/design/(uid+'_'+sp+'.npz')
   if not src.is_file():continue
   wh,units=weights_hash(label,design,1.)
   identity=digest((wh+a['margin_sha256_f32']+a['index_sha256']+lh+ch).encode())
   if design=='group':
    old=recs[str(src)]
    assert old['draws_sha256']==sha(src) and old['weight_sha256']==wh and old['identity']==identity and int(old['units'])==units
   with np.load(src,allow_pickle=False) as z:
    assert z.files and set(z.files)=={'point','identity','draws'} and str(z['identity'])==identity,(src,identity,str(z['identity']))
    b=z['draws'];pt=z['point'];assert b.shape==(10000,2) and np.isfinite(b).all() and b.min()>=0 and b.max()<=1
    assert np.max(abs(pt-np.array([m['brier'],m['auroc']],float)))<1e-12
   dest=Path('bootstrap/historical/gate_test')/design/src.name
   (d/dest).parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(src,d/dest)
   rows.append(dict(run_id=rid,uid=uid,split=sp,design=design,n=m['test_found'],units=units,weight_sha256=wh,identity=identity,code_sha256=ch,source=str(src),sha256=sha(src),packed_file=str(dest),draws=10000,columns='Brier|AUROC',seed_rng=42,status='VERIFIED',original_index=str(ix0) if design=='group' else 'identity in NPZ',index_sha256=sha(ix0) if design=='group' else ''))
 assert len(rows)==96,len(rows)
 dump(d/'bootstrap/gate_test_draws.csv',rows)
 print('test caches',collections.Counter(v['design'] for v in rows),flush=True)
def dev_gate(d):
 # Only keep archived discrete assignments, not any continuous training arms.
 rows=[];rs={v['task']:v for v in read(d/'configs/historical/discrete_gate.csv')}
 for source in [G/'dev_stability.csv',G/'checks/vision_label_stability.csv']:
  for r in read(source):
   code=r['setting'];k=code[2:].replace('_','/') if code.startswith('PB') else code
   if k not in rs:continue
   label=d/'labels'/('prm800k_dev.csv' if code.startswith('PB') else r['dataset']+'_dev.csv')
   src=G/r['distribution'];wh,nu=weights_hash(label,r['design'],float(r['fraction']))
   assert nu==int(r['original_units']) and wh==r['weight_sha256'] and r['status']=='VERIFIED'
   assert float(r['full_direct'])==float(rs[k]['gate']) and abs(float(r['full_gamma'])-float(rs[k]['z']))<1e-12,(k,r['full_gamma'],rs[k]['z'])
   with np.load(src,allow_pickle=False) as z:
    keep={n:z[n] for n in ('draw','rows','R0','Rhalf','R1','D','Q_direct','R_direct')}
   assert all(a.shape==(10000,) and np.isfinite(a).all() for a in keep.values())
   assert set(keep['Q_direct'])<={0,.5,1} and np.array_equal(keep['draw'],np.arange(10000))
   assert np.array_equal(keep['R_direct'],np.minimum.reduce([keep['R0'],keep['Rhalf'],keep['R1']]))
   for value,s in zip([0.,.5,1.],['raw','half','full']):assert abs(np.mean(keep['Q_direct']==value)-float(r['direct_'+s]))<1e-12
   dst=Path('bootstrap/historical/gate_dev')/r['design']/src.name
   (d/dst).parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/dst,**keep)
   rows.append(dict(setting=code,design=r['design'],fraction=r['fraction'],rng_seed=r['rng_seed'],draws=r['draws'],original_units=nu,sampled_units=r['sampled_units'],weight_sha256=wh,discrete_gate=r['full_direct'],p0=r['direct_raw'],p05=r['direct_half'],p1=r['direct_full'],source=str(src),source_sha256=sha(src),packed_file=str(dst),original_index=str(source),index_sha256=sha(source),status='VERIFIED'))
 dump(d/'bootstrap/dev_discrete_gate.csv',rows)
 print('Dev discrete gate histories',len(rows),flush=True)
if __name__=='__main__':
 d=Path(sys.argv[1]);extra(d);test_caches(d);dev_gate(d)

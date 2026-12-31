"""Lock original-order, unrounded new targets and skip cast-identical training.
No evaluation scores are used to create or assess new jobs."""
from continuous_lock import CASES,OPTIONS,base,binding
from continuous_fit import setting
from targets import *
from datetime import datetime,timezone
from math_select import lock as select_group
mathdir=base/'pb'
hmdir=base/'hm'
def armname(k,m):
 assert m in OPTIONS[2:]
 return ('CT' if m=='teacher_tail' else 'CS')+k
def check():
 binding();a=read(base/'weights_lock.json')
 assert digest(D/'continuous_weights.csv')==a['weights'] and a['fit']==digest(D/'code/continuous_fit.py')
 assert a['references']==digest(D/'checks/continuous_reference.csv')
def ready():
 check()
 for folder,fn in [(mathdir,'targets_paired.csv'),(hmdir,'targets.json')]:
  obj=read(folder/'manifest.json')
  for f,h in obj['hashes'].items():assert digest(f)==h,(f,h)
  assert digest(folder/'planned.csv')==obj['plan_hash'] and digest(folder/fn)==obj['target_hash']
def prep():
 check()
 if (base/'plans_lock.json').exists():
  ready()
  for k,x in read(base/'plans_lock.json')['hashes'].items():assert digest(k)==x
  return
 # Hash set only, with no reading of Test scores.
 previous=set()
 for p in [D/'checks/observation_training_identity.csv',D/'stage_c/e2_hm/planned.csv',D/'stage_c/e2/planned.csv',D/'stage_c/initial_run_matrix.csv']:
  previous.update(row.get('target_vector_hash',row.get('target_f32',M)) for row in table(p))
 for p in (D/'stage_c').glob('*/planned.csv'):
  previous.update(row.get('target_f32',M) for row in table(p))
 weights={(r['setting'],r['method']):float(r['rho']) for r in table(D/'continuous_weights.csv')}
 gram={r['setting']:r for r in table(D/'gate_audit.csv')}
 tar=[dict(i=i,id=v) for i,v in enumerate(readids('PB','train'))]
 ht={};plans={'PB':[],'HM':[]};mapped=[];encountered={}
 for v in CASES:
  k=setting(v);s=SET[k];ds=s.ds;g=gram[k]
  a,b,ids,ar,pairs=train(k)
  assert ids==readids(ds,'train')
  assert all(m['mismatched_f32']==0 for m in ar)
  assert ihash(ids)==g['train_ids_sha256']
  for m in OPTIONS:
   r=weights[k,m];w=a+r*(b-a)
   h=vhash(w,'<f4');h64=vhash(w)
   identical=r in (0.,1.)
   if identical:
    actual='Full' if r==1. else 'Raw'
    assert np.array_equal(w.astype('f'),(b if r==1. else a).astype('f'))
    assert h==g['Direct_train_sha256_f32']
   elif m in OPTIONS[:2]:
    actual='M3' if m=='direct' else 'M4'
    assert h in previous
   else:
    actual=armname(k,m)
    assert h not in previous and h not in encountered,(k,r,h,'reuse required')
   mapped.append(dict(setting=k,view=v,method=m,rho=r,n=len(w),train_ids_sha=ihash(ids),target_f64=h64,target_f32=h,actual=actual,source='same student as M1' if identical else 'E2 controls' if m in OPTIONS[:2] else 'new continuous student',matches=encountered.get(h,N)))
   encountered.setdefault(h,k+' '+m)
   if identical or m in OPTIONS[:2]:continue
   if ds=='PB':
    for row,p in zip(tar,w,strict=True):row[actual]=p
    folder=mathdir;entry='training/saip6/kd.py'
    protocol='K0 6 ranks, BF16/FP32, rank64/alpha128, .05 dropout, global64, AdamW 5e-5 warmup10, min Dev Brier among 62/124/186/248'
   elif ds=='HM':
    ht[actual]={i:float(z) for i,z in zip(ids,w,strict=True)}
    folder=hmdir;entry=rel(R8/'hm/train.py')
    protocol='K0 8 ranks, BF16/FP32 no_cudnn, rank64/alpha128, .05 dropout, global64, AdamW 5e-5 warmup10, max Dev AUROC epochs 1/2/3'
   else:raise ValueError(ds)
   for seed in SEEDS:
    if ds=='PB':
     ref=R5/f'formal/KD_S3_{seed}/full';q=read(ref/'summary.json')
     source=folder/f'formal/KD_{actual}_{seed}/full';order=q['order']
     evalh=float(read(ref/'step124/dev.json')['elapsed'])*(6.8+8+1)/600
    else:
     ref=R8/f'hm/R8_HM_ShrinkSAIP_DevRho_{seed}/full';q=read(ref/'summary.json')
     source=folder/f'{actual}_{seed}/full';order='|'.join(q['order']);evalh=N
    plans[ds].append(dict(experiment='Continuous extension',setting=k,teacher=s.teacher,student=s.student,H=s.H,L=s.L,T=s.T,alpha=s.alpha,method=actual,policy=m,rho=r,seed=seed,train_order=order,train_ids=ihash(ids),train_cache=tag_hash(pairs),target_f64=h64,target_f32=h,entry=entry,gpus=6 if ds=='PB' else 8,planned_steps=248 if ds=='PB' else 399,protocol=protocol,action='first actual student at this frozen weight',status='NOT_RUN',source=rel(source),estimate_train_gpu_h=q['gpu_h'],estimate_test_gpu_h=evalh))
 assert len(plans['PB'])==12 and len(plans['HM'])==6 and len(mapped)==20
 dump('checks/continuous_targets.csv',mapped)
 dump(mathdir/'targets_paired.csv',tar);dumpjson(hmdir/'targets.json',ht)
 origin=[base/'weights_lock.json',base/'registered.json',D/'checks/continuous_targets.csv',D/'code/continuous_prepare.py']
 for ds,folder,fn,files in [('PB',mathdir,'targets_paired.csv',[D/'code/train_math.py',D/'code/train_cont_math.py',Path('training/saip6/kd.py')]),('HM',hmdir,'targets.json',[D/'code/train_hm.py',D/'code/train_cont_hm.py',D/'code/hm_sdpa.py',D/'stage_c/e2_hm_no_cudnn/binding.json',R8/'hm/train.py'])]:
  dump(folder/'planned.csv',plans[ds])
  for r in plans[ds]:
   w=column(folder/fn,r['method'],readids(ds,'train')) if ds=='PB' else jsoncol(folder/fn,r['method'],readids(ds,'train'))
   assert vhash(w)==r['target_f64'] and vhash(w,'<f4')==r['target_f32']
  dumpjson(folder/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),hashes={rel(f):digest(f) for f in origin+files},target_hash=digest(folder/fn),plan_hash=digest(folder/'planned.csv'),runs=len(plans[ds]),reference='continuous/registered.json',estimated_training_gpu_h=sum(t['estimate_train_gpu_h'] for t in plans[ds])))
 ready()
 dumpjson(base/'plans_lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),hashes={rel(f):digest(f) for f in [mathdir/'manifest.json',hmdir/'manifest.json',*origin]}))
 print('PB and HM locked',[len(h) for h in plans.values()],digest(base/'plans_lock.json'))
if __name__=='__main__':
 if sys.argv[1:]==['plan']:prep()
 elif sys.argv[1:]==['select_pb']:ready();select_group('continuous_pb',table(mathdir/'planned.csv'))
 elif sys.argv[1:]==['results_pb']:
  ready()
  from math_results import scored
  scored(['continuous_pb'],'continuous_pb')
 else:raise ValueError(sys.argv[1:])

"""Fresh continuous Llama comparison, smallest-priority eligible setting only."""
from ls_cont_lock import frozen,stem,base
from targets import *
from datetime import datetime,timezone
from math_select import lock
def verify():
 s=frozen()
 assert digest(base/'registered.json')=='74a392b6f17e5fdf852df24a25fb9a190dbcdcd00e1d010db130cbcfb4e7c9f3'
 man=read(base/'manifest.json')
 assert digest(base/'manifest.json')==(base/'sha256.txt').read_text().strip()
 for p,h in man['hashes'].items():assert digest(p)==h,p
 assert digest(base/'targets_paired.csv')==man['target_hash'] and digest(base/'planned.csv')==man['plan_hash']
 assert len(table(base/'planned.csv'))==6
 print('verified',s['selected'],s['ordered_arms'])
def prep():
 s=frozen()
 if (base/'manifest.json').exists():verify();return
 k=s['selected']
 c,=[v for v in table(D/'disagreement_settings.csv') if v['candidate']==k]
 raw,q,_,_,pairs=mathq('R6_Train',512,512)
 ids=readids('PB','train')
 assert vhash(raw)==c['train_raw_hash'] and vhash(q)==c['train_full_hash']
 arr=column(R6/'targets_CD.csv','LS11',ids)
 assert np.max(abs(arr-q))<1e-14 and vhash(q,'<f4')==vhash(arr,'<f4')
 half=column(D/'stage_c/e4/targets_paired.csv','LS11Half',ids)
 assert np.array_equal(half,raw+.5*(arr-raw))
 ref=table(D/'stage_c/initial_run_matrix.csv')
 jobs=[];targets=[dict(i=j,id=v) for j,v in enumerate(ids)]
 used={v['target_vector_hash'] for v in table(D/'checks/observation_training_identity.csv')}
 assert all(v['train_ids']==ihash(ids) and v['train_cache']==tag_hash(pairs) for v in ref if v['setting']==k)
 for f in [D/'stage_c/initial_run_matrix.csv',*(D/'stage_c').glob('*/planned.csv'),*(D/'stage_c/continuous').glob('*/planned.csv')]:
  if base not in f.parents:used.update(x['target_f32'] for x in table(f) if 'target_f32' in x)
 notes=[]
 for arm,coef in s['ordered_arms'].items():
  rho=float(coef);direct=arm=='LC11Direct'
  y=raw+rho*(arr-raw);h=vhash(y,'<f4')
  alt=float(c['gamma']) if direct else 2.*float(c['gamma'])-1
  assert abs(alt-rho)<1e-13 and vhash(raw+alt*(q-raw),'<f4')==h
  assert h not in used and np.all((y>=0)&(y<=1))
  used.add(h)
  notes.append(dict(method=arm,rho=rho,screen_equivalent=alt,full_max_abs=float(np.max(abs(q-arr))),vector_differences_at_fp32=0,target_f32=h))
  for r,t in zip(targets,y,strict=True):r[arm]=t
  for sd in SEEDS:
   job,=[x.copy() for x in ref if x['method']=='LS11Half' and x['seed']==str(sd)]
   path=base/f'formal/KD_{arm}_{sd}/full';assert not path.exists()
   job.update(experiment='E4 continuous follow-up',method=arm,policy='direct' if direct else 'prox',rho=rho,
    target_f32=h,target_f64=vhash(y),action='unrounded pair in E4 remaining capacity',source=rel(path),estimated_scope='same R6 optimizer; PB and 391 plus Dev inference',
    estimate_train_gpu_h=read(D/f'stage_c/e4/formal/KD_LS11Half_{sd}/full/summary.json')['gpu_h'],
    estimate_test_gpu_h=sum(read(D/f'stage_c/metrics/{sp}/LS11Half_{sd}.json')['gpu_h'] for sp in ['Dev','PB','Math']))
   jobs.append(job)
 assert len(jobs)==6 and len({j['source'] for j in jobs})==6
 dump(base/'targets_paired.csv',targets); dump(base/'planned.csv',jobs);dump(base/'numerics.csv',notes)
 refs=[base/'registered.json',base/'numerics.csv',D/'code/run_ls_pair.sh',D/'code/train_ls_pair.py',D/'code/ls_pair.py',D/'code/train_math.py',Path('training/saip6/kd.py'),Path('training/saip6/packed.py'),Path('training/saip6/six.py')]
 dumpjson(base/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),hashes={rel(f):digest(f) for f in refs},target_hash=digest(base/'targets_paired.csv'),
   plan_hash=digest(base/'planned.csv'),estimated_gpu_h=sum(r['estimate_train_gpu_h']+r['estimate_test_gpu_h'] for r in jobs)))
 text(base/'sha256.txt',digest(base/'manifest.json')+'\n');verify()
 print('GPU hours forecast',read(base/'manifest.json')['estimated_gpu_h'])
def choose():
 verify();rows=table(base/'planned.csv')
 for r in rows:
  seed=r['seed'];d=Path(r['source'])
  trace=lines(d/'log.jsonl');a=lines(R6/f'formal/KD_LS11_{seed}/full/log.jsonl')
  assert len(trace)==len(a)==248 and a[0]['p']==trace[0]['p']
  assert all((x['lr'],x['batch_sha256'])==(y['lr'],y['batch_sha256']) for x,y in zip(a,trace,strict=True))
 lock(stem,rows)
if __name__=='__main__':
 if sys.argv[1:]==['plan']:prep()
 elif sys.argv[1:]==['verify']:verify()
 elif sys.argv[1:]==['select']:choose()
 elif sys.argv[1:]==['results']:
  from math_results import scored
  verify();scored([stem],stem)
 else:raise ValueError(sys.argv)

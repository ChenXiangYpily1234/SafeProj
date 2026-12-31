"""Only remaining Table 15 trainable original continuous contrast outside core E2.
No search and no replacement of the old single-prompt T21 results."""
from continuity_coverage_lock import bind as verify_scope,base,fp
from targets import *
from datetime import datetime,timezone
import random
root=R/'hm_cross_model_lora/Qwen35'
src=Path('training/hm_cross_model_lora/qrun_ablation.py')
orig=D/'stage_c/hm35_raw';loc=base/'transfer_hm35'
key='HM_Qwen35'
def validate(require_eval=False):
 verify_scope()
 man=read(loc/'manifest.json')
 assert digest(loc/'manifest.json')==(loc/'sha256.txt').read_text().strip()
 for p,h in man['hashes'].items():assert digest(p)==h,p
 if require_eval:
  notes=table(D/'checks/hm35_raw_eval.csv')
  assert len(notes)==9
  for seed in SEEDS:
   row=next(r for r in notes if int(r['seed'])==seed and r['split']=='dev')
   assert row['uid']=='T21RawHM35__RawKD_'+str(seed)
 return man
def historical(seed):
 log=root/f'multiseed_RawKD_{seed}.log'
 a=[json.loads(r.strip()) for r in log.read_text(errors='replace').splitlines() if r.strip().startswith('{"update":')]
 assert [v['update'] for v in a]==list(range(10,131,10))
 return log,a
def prep():
 verify_scope()
 if (loc/'manifest.json').exists():validate();return
 a,b,ids,ar,pairs=train(key)
 assert ids==readids('HM','train')
 s=SET[key]
 assert s.rubric=='SINGLE' and s.alpha==.85 and s.T==4
 tr=next(r for r in table(D/'continuous_transfer.csv') if r['setting']==key)
 tbl=next(r for r in table(D/'gate_audit.csv') if r['setting']==key)
 assert float(tr['teacher_tail_rho'])==float(tbl['r_prox'])==0
 rho=float(tbl['r_plain'])
 assert 0<rho<1 and abs(rho-float(tr['direct_rho']))<1e-14
 direct=a+rho*(b-a)
 assert vhash(direct,'<f4') not in {v['target_vector_hash'] for v in table(D/'checks/observation_training_identity.csv')}
 jobs=read(orig/'protocol.json')['jobs']
 assert vhash(a,'<f4')==tbl['Prox_train_sha256_f32'] and all(j['target_hash']==tbl['Prox_train_sha256_f32'] for j in jobs)
 rr=[dict(i=i,id=k,RawKD=a[i],Direct=direct[i]) for i,k in enumerate(ids)]
 dump(loc/'targets.csv',rr)
 p=[fp,orig/'protocol.json',D/'continuous_transfer.csv',D/'gate_audit.csv',loc/'targets.csv',src,Path(__file__),D/'code/train_transfer_hm.py',D/'code/score_transfer_hm.py',D/'code/hm35_eval.py',D/'code/compat_t5.py',Path('training/hateful_memes/qwen35/backend.py'),root/'phase0.json',R/'hm_direct_iv3_supplements/iv/time0.json']
 plan=[]
 for seed in SEEDS:
  job=next(j for j in jobs if j['seed']==seed)
  previous=Path(job['source'])
  log,a0=historical(seed);p.extend([log,previous/'summary.json',Path(job['dev_file'])])
  order=ids.copy();random.Random(seed).shuffle(order)
  for arm,r,w in [('RawKD',0.,a),('Direct',rho,direct)]:
   name=f'{arm}_{seed}';pre=arm=='RawKD'
   plan.append(dict(experiment='Continuous transfer',setting=key,teacher=s.teacher,student=s.student,T=s.T,H=N,L=N,alpha=s.alpha,method=arm,policy='prox/teacher_tail' if pre else 'direct',rho=r,seed=seed,train_order=ihash(order),train_ids=ihash(ids),train_cache=tag_hash(pairs),target_f64=vhash(w),target_f32=vhash(w,'<f4'),entry=rel(src),gpus=7,planned_steps=133,protocol='HM Qwen3.5 T21 BF16 FP32 head K0 7 ranks 64 batch rank64 alpha128 dropout .05 AdamW 5e-5 constant. Original shuffle and unweighted rank reduction, final only',source=rel(loc/name/'full/epoch1'),archive=rel(previous) if pre else N,old_log=rel(log) if pre else N,action='reuse on exact re-scored Dev and first visible update, else continue same trial' if pre else 'missing continuous Direct',status='NOT_RUN',estimate_train_gpu_h=float(read(previous/'summary.json')['seconds'])*7/3600))
 dump(loc/'planned.csv',plan);p.append(loc/'planned.csv')
 dumpjson(loc/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),setting=key,control='Raw iff current runtime cannot be paired to archive.',rho=rho,hashes={rel(f):digest(f) for f in p}))
 text(loc/'sha256.txt',digest(loc/'manifest.json')+'\n')
 validate();print('HM35 direct only',rho,'Raw matched reuse conditional',len(plan))
def select():
 validate(True);jobs=[]
 for v in table(loc/'planned.csv'):
  seed=int(v['seed']);arm=v['method'];name=arm+'_'+str(seed)
  r=read(loc/f'raw_check_{seed}.json')
  reuse=arm=='RawKD' and r['reuse']
  folder=Path(v['archive'] if reuse else v['source'])
  detail=read(folder/'summary.json');assert detail['updates']==133 and detail['seed']==seed and detail['method']==arm
  init=read(loc/name/'startup.json');raw=read(loc/f'RawKD_{seed}/startup.json')
  assert init['sha']==raw['sha'] and init['order']==v['train_order'] and init['target']==v['target_f32']
  assert len(lines(loc/name/'trace.jsonl'))==(10 if reuse else 133)
  dev=folder.parent.parent/'dev/1/dev_predictions.jsonl'
  assert len(lines(dev))==500
  jobs.append(dict(name=name,setting=key,seed=seed,method=arm,rho=v['rho'],source=rel(folder),weight_sha256=digest(folder/'adapter_model.safetensors'),dev_file=rel(dev),dev_sha=digest(dev),training='REUSED' if reuse else 'TRAINED',train_gpu_h=0 if reuse else detail['seconds']*7/3600))
 path=loc/'selected.json'
 data=dict(jobs=jobs,score=[j for j in jobs if j['training']=='TRAINED'],manifest=digest(loc/'manifest.json'))
 if not path.exists():dumpjson(path,dict(utc=datetime.now(timezone.utc).isoformat(),**data))
 obj=read(path);obj.pop('utc');assert obj==data
 print(Counter(j['training'] for j in jobs))
def observed():
 from samples import Source,collect,vision
 validate(True)
 jobs=read(loc/'selected.json')['jobs']
 obs=[];delta=[]
 for v in jobs:
  name=v['name'];reuse=v['training']=='REUSED'
  d=(orig if reuse else loc)/'scores'/name
  bind=orig/'protocol.json' if reuse else loc/'selected.json'
  pp={}
  for sp in ('dev','test','unseen'):
   pp[sp]=[d/f'{sp}_{i}.jsonl' for i in range(8)]
   for i,p in enumerate(pp[sp]):
    x=read(p.with_suffix('.json'));assert x['rank']==i and x['sha256']==digest(p) and x['protocol']==digest(bind) and x['weight']==v['weight_sha256']
  z=vision('HM','dev',pp['dev'])[0]
  y=ordered(lines(v['dev_file']),readids('HM','dev'),'image_id')
  assert digest(v['dev_file'])==v['dev_sha']
  diff=abs(z-np.array([i['logit_fp32'] for i in y]))
  delta.append(dict(name=name,dev_changed=sum(diff>0),max_delta=max(diff),mean_delta=diff.mean(),reuse=reuse,guard='Dev exact, 8 scoring shards vs 7 training ranks'))
  assert max(diff)==0,(name,max(diff))
  obs.append(Source('HM35pair','HM',name,Path(v['source']),pp,v['training'],note='T15 continuous Raw versus unrounded Direct, T21 training entry matched, original OR/SAIP_W50 not used'))
 dump('checks/hm35_transfer_runtime.csv',delta)
 collect(obs,'hm35_transfer')
if __name__=='__main__':
 {'plan':prep,'select':select,'results':observed}[sys.argv[1]]()

"""Post hoc Table 17 evaluation lock. The historical release gate remains failed.
Bind the recorded Dev selection (max AUROC at epochs 1..3) and all three seeds.
"""
from samples import *
from targets import train,jsoncol
import random
from datetime import datetime,timezone
from bootstrap import clustered_values
s=R/'evade_lora_final_supplements';q=s/'part3_q35';cf=R/'evade_cross_model/Qwen35'
base=D/'stage_c/e7_q35';lock=base/'eval_lock.json'
K='EVADE_Qwen35_W50'
def start():
 checkref();g=read(q/'gate.json')
 assert not g['pass'] and g['failed']==['Raw_43']
 source=q/'dev_curves.json';t=json.load(open(source));a,b,ids,*_=train(K)
 p=cf/'train_targets.json';assert read(q/'target_check.json')['sha256']==digest(p)
 assert np.max(abs(a-jsoncol(p,None,ids,0)))<1e-14 and np.max(abs(b-jsoncol(p,None,ids,3)))<1e-14
 plan=[];jobs=[];y=yget('EVADE','dev');res=[];curves=[];hist=[]
 for name,loc in sorted(g['selected'].items()):
  d=Path(loc);arm,seed=name.rsplit('_',1);seed=int(seed);epoch=int(d.name[2:])
  assert arm in ['Raw','SAIP_W50','NoisyOR'] and seed in SEEDS
  rec=read(d.parent/'train/summary.json')
  assert rec['method']==arm and rec['seed']==seed and rec['updates']==345 and rec['state']=='complete'
  for i,order in enumerate(rec['order']):
   a0=ids.copy();random.Random(seed+i).shuffle(a0)
   assert sha(json.dumps(a0).encode())==order
  assert len(rec['order'])==3
  scores=[]
  for ep in range(1,4):
   path=d.parent/f'ep{ep}'/'dev_predictions.jsonl'
   z,_=vision('EVADE','dev',[path]);pr=expit(z)
   m=evaluate(y,z,calibration(y,z));scores.append(m['AUROC'])
   r=t[name][ep-1]
   assert abs(m['AUROC']-r['auroc'])<1e-13 and abs(m['Brier']-r['brier'])<1e-13
   curves.append(dict(arm=arm,seed=seed,epoch=ep,selected=ep==epoch,prediction=rel(path),sha256=digest(path),**m,unique=len(set(z)),legacy_unique_rate=r['unique_rate'],legacy_grid_rate=r['grid_rate'],precision_check=r['unique_rate']>=.995 and r['grid_rate']<.0001))
  assert int(np.argmax(scores))+1==epoch
  cp=d/'adapter_model.safetensors'
  plan.append(dict(name=name,setting=K,method=arm,seed=seed,epoch=epoch,model=rel(d),sha=digest(cp),dev=rel(d/'dev_predictions.jsonl'),dev_sha=digest(d/'dev_predictions.jsonl'),training_order=rec['order'],training_log=rel(d.parent/'train/summary.json'),training_log_sha=digest(d.parent/'train/summary.json'),seconds_original=rec['gpu_h']*3600/8,original_release_gate=False,original_precision_pass=name not in g['failed']))
  hist.append(Source('Q35dev','EVADE',name,d,{'dev':[d/'dev_predictions.jsonl']},'REUSED',note='historical Table 17 Dev-selected. Original release gate failed. Raw_43 has 497/500 unique scores'))
 assert len(plan)==9
 collect(hist,'q35_historical')
 dump('checks/q35_epoch_audit.csv',curves)
 dump('stage_c/e7_q35/selected.csv',plan)
 spec=dict(scope='E7 retrospective fixed checkpoints, unpooled with legacy Dev results. No training. Historical release gate failed. Not a fresh holdout.',purpose='audit reported Table17, assess refusal by fixed Raw vs Full W50',jobs=plan,budget='9 student-only evals Dev + Test, each 8 logical shards; reuse exact archived CP. No changes to target, checkpoint, seed or criterion.',runtime='current local torch fallback without archived FLA if unavailable. Report per-logit differences.',metric='Primary Full minus Raw uncalibrated Brier. Auxiliary AUROC and NoisyOR contextual. No exclusions, no formal release, no model selection.',protocol_hash=digest(s/'q.py'),gate_hash=digest(q/'gate.json'),train_target_sha=digest(p),source_hash=digest(source),dev_order=ihash(readids('EVADE','dev')),test_order=ihash(readids('EVADE','test')))
 if lock.exists():
  saved=read(lock);saved.pop('utc');assert spec==saved
 else:dumpjson(lock,dict(utc=datetime.now(timezone.utc).isoformat(),**spec))
 summary=[]
 for arm in ['Raw','SAIP_W50','NoisyOR']:
  rows=[v for v in curves if v['selected'] and v['arm']==arm]
  d=dict(arm=arm,n=len(y),split='dev',n_seeds=len(rows),teacher_version='W50 OR24 for SAIP_W50',legacy_precision=all(v['precision_check'] for v in rows),legacy_release=False)
  for metric in METRICS:d[metric],d[metric+'_sd']=sstat([v[metric] for v in rows])
  summary.append(d);print(arm,d['Brier'],d['AUROC'],d['legacy_precision'])
 dump('checks/table17_archive.csv',summary)
def finish():
 checkref()
 jobs=read(lock)['jobs'];data=[];srcs=[]
 for job in jobs:
  d=base/'scores'/job['name'];inputs={}
  for sp in ['dev','test']:
   fs=[d/f'{sp}_{i}.jsonl' for i in range(8)]
   for i,f in enumerate(fs):
    a=read(f.with_suffix('.json'))
    assert a['cp_sha']==job['sha'] and a['file_sha']==digest(f)
   inputs[sp]=fs
  z,_=vision('EVADE','dev',inputs['dev']);orig,_=vision('EVADE','dev',[Path(job['dev'])])
  x=abs(z-orig)
  data.append(dict(name=job['name'],max_diff=x.max(),mean_diff=x.mean(),n_diff=int((x>0).sum()),prob_diff_max=np.max(abs(expit(z)-expit(orig))),original_hash=vhash(orig,'<f4'),eval_hash=vhash(z,'<f4'),n_unique=len(set(z)),Dev_Brier_change=meanrisk(expit(z),yget('EVADE','dev'))-meanrisk(expit(orig),yget('EVADE','dev'))))
  srcs.append(Source('Q35rescored','EVADE',job['name'],Path(job['model']),inputs,'EVAL_ONLY',note='post hoc common evaluation runtime. Original release gate failed incl Raw_43 precision. No retrospective checkpoint search'))
 dump('checks/q35_runtime.csv',data)
 collect(srcs,'q35_common')
 db=recs()
 summary=[]
 for arm in ['Raw','SAIP_W50','NoisyOR']:
  for sp in ('dev','test'):
   m=[db['Q35rescored__'+arm+'_'+str(i),sp] for i in SEEDS]
   row=dict(setting=K,arm=arm,split=sp,legacy_release=False,evidence='post hoc evaluation')
   for met in METRICS:row[met],row[met+'_sd']=sstat([float(r[met]) for r in m])
   summary.append(row);print(sp,arm,row['Brier'],row['AUROC'])
 dump('checks/q35_eval_only.csv',summary)
if __name__=='__main__':
 if sys.argv[1]=='select':start()
 else:assert sys.argv[1]=='eval';finish()

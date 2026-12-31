"""Frozen search matrix from the request, paper.xlsx Table 1 and R7/R8/R9 registries.
Run from the historical project root. No model imports or experiment execution.
"""
from pathlib import Path
import csv,json,os,hashlib
P=Path(os.environ.get('SAFEPROJ_PROJECT',Path.cwd())).absolute()
R=Path('results'); F=R/'math_track_c_final_closure'; A=R/'round7_shrinkage_closure'; B=R/'round8_unified_maintable'; C=R/'round9_2026_4comp_v2'
G=Path('safeproj_gate_audit'); E=R/'acl_arr_rebuttal_exp/supplement'; PRM=R/'math_prm800k_seed42/data'
R5=R/'saip_round5';R6=R/'saip_round6'
PB='ProcessBench';HS='HM_seen';HU='HM_unseen';EV='EVADE-Bench'
STEPS=[62,124,186,248]; SEEDS=[41,42,43]
def rel(p):return Path(os.path.relpath(p,P)) if Path(p).is_absolute() else Path(os.path.normpath(p))
def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def js(p):return json.loads(Path(p).read_bytes())
def jl(p):
 with Path(p).open('rb') as f:return [json.loads(x) for x in f if x.strip()]
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''): h.update(b)
 return h.hexdigest()
def put(p,r):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def dump(p,rows,keys=None):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 rows=list(rows);keys=keys or list(dict.fromkeys(k for row in rows for k in row))
 assert keys,str(p)
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,keys,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(rows)
def matrix():
 # Authoritative identities come from the frozen records, never the Test scores.
 out=[]
 for tag,method,priority,key,base,rho in [
  ('S1','Raw KD','P0','S1',A,0),('P20','Half SAIP','P0','P20',A,.5),('S2','Full SAIP','P0','S2',A,1),
  ('S3','Raw KD','P0','S3',A,0),('P21','Half SAIP','P0','P21',A,.5),('S4','Full SAIP','P0','S4',A,1),
  ('R8_Math512_VetoRaw','Veto Raw','P1','R9_Math_Veto Raw',B,''),('R8_Math512_R2Guard','R²-Guard','P1','R8_Math512_R2Guard',B,''),
  ('R8_Math512_ProductAND','Product-AND','P1','R8_Math512_ProductAND',B,''),
  *[('R9_Math512_KD_'+k,k,'P1','R9_Math_'+k,C,'') for k in ('AMiD','CSD','AED')],
  ('Teacher512','Frozen Teacher','P1','R8_Math512_Teacher_PB',B,''),('ZeroShot','Zero-shot Student','P1','Math_ZS_4B',B,''),
  ('R7_ShrinkMix_512_512','Half logit mixing','P2','R7_ShrinkMix_512_512',A,.5),
  ('S9','MinStep','P2','S9',B,''),('S10','Logit Mix','P2','S10',A,'')]:
  budget='128/128' if tag in ['S1','S2','P20'] else '512/512'
  for seed in (['ref'] if tag in ('Teacher512','ZeroShot') else SEEDS):
   name=tag+('_'+str(seed) if seed!='ref' else '')
   root='processbench/'+(budget.replace('/','_') if priority=='P0' else 'baselines' if priority=='P1' else 'mechanisms')+'/'+tag+'/seed_'+str(seed)
   rec=dict(dataset=PB,priority=priority,method=method,method_key=key,tag=tag,name=name,seed=seed,budget=budget,root=root,rho=rho,base=str(base),alias_of='',test_expected=3400,dev_expected=500)
   if seed!='ref':
    f=next(v for v in read(base/'freeze.csv') if v['name']==name)
    cp=rel(f['folder']);test=base/'PB'/(name+'.f32')
    if tag=='S9':test=rel(next(v for v in read(R6/'selection.csv') if v['method']=='S9' and v['rule']=='best' and int(v['seed'])==seed)['file'])
    rec.update(step=int(f['step']),cp=str(cp),dev=str(cp/'dev.f32'),test=str(test),freeze=f,lock=str(base/'freeze.csv'),train=str(cp.parent))
   elif tag=='ZeroShot':
    rec.update(step='base',cp=str(rel(js(F/'phase0_audit.json')['models']['pairs'][0][1])),dev=str(F/'dev/ZeroShot/dev.f32'),test=str(F/'blind/ZeroShot/scores.f32'),freeze=js(F/'all_frozen_dev_thresholds.json')['models']['ZeroShot'],lock=str(F/'all_frozen_dev_thresholds.json'))
   else:
    rec.update(step='base',cp=str(rel(js(F/'phase0_audit.json')['models']['pairs'][0][0])),dev='results/saip_round3/{pilot,new}/overall*.json',test=str(B/'PB512/overall*.json'),freeze=js(B/'teacher.lock'),lock=str(B/'teacher.lock'))
   out.append(rec)
 for ds in (HS,HU,EV):
  hm=ds!=EV; seen=ds==HS; task='HM' if hm else 'EVADE'; sp='unseen' if ds==HU else 'test'
  folder={HS:'hateful_memes/seen',HU:'hateful_memes/unseen',EV:'evade'}[ds]
  vis={r['name']:r for r in read(B/'vision_full.csv') if r['task']==task}
  old=[('Raw10' if seen else 'Raw','Raw KD','HM_KD_Raw10' if seen else 'HM_u_Raw' if hm else 'M_OffKD_Raw',0),
       ('SAIP10' if seen else 'SAIP','Full SAIP','HM_KD_SAIP10' if seen else 'HM_u_SAIP' if hm else 'M_OffKD_SAIP',1),
       ('M05a' if hm else 'Veto','Veto Raw','R9_'+task+'_Veto Raw',''),
       ('M04' if hm else 'R2Guard','R²-Guard','HM_KD_R2Guard' if seen else 'HM_u_M04' if hm else 'M_OffKD_R2Guard',''),
       ('M02' if hm else 'NoisyOR','Noisy-OR','HM_KD_NoisyOR' if seen else 'M02' if hm else 'M_OffKD_NoisyOR',''),
       ('Teacher','Frozen Teacher','HM_Teacher_Direct' if seen else 'HM_u_Teacher' if hm else 'EV_Teacher_Direct',''),
       ('Zero' if hm else 'E20','Zero-shot Student','HM_ZS_Direct' if seen else 'HM_u_Zero' if hm else 'EV_ZS_Direct','')]
  if hm:old.append(('M03','Product-AND','HM_KD_ProductAND' if seen else 'HM_u_M03',''))
  half='R8_'+task+'_ShrinkSAIP_050'
  for tag,method,key,rho in old+[(half,'Half SAIP',half if ds!=HU else 'R8_HM_u_050',.5)]+[('R9_'+task+'_KD_'+k,k,'R9_'+task+'_'+k,'') for k in ['AMiD','CSD','AED']]:
   for seed in (['ref'] if tag in ('Teacher','Zero','E20') else SEEDS):
    name=tag+('_'+str(seed) if seed!='ref' else '')
    root=folder+'/'+tag+'/seed_'+str(seed)
    base=C if tag.startswith('R9_') else B
    if tag.startswith(('R9_','R8_')):
     d=base/task.lower();lock=d/'frozen_dev_thresholds.json';f=js(lock)[name]
     cp=rel(f['adapter']);dv=cp if hm else d/name;te=d/name/'test' if hm else d/name;ts=sp
    else:
     lock=B/'vision_full.csv';f=vis[name];dv=rel(f['source']);te=rel(f['test_path']);ts='test'
     if ds==HU:te=E/'hm1593'/('KD_'+name)
     cp=dv if hm else dv/'train'
     if seed=='ref':cp=Path('../models')/('Qwen3-VL-'+('8B' if tag=='Teacher' else '2B')+'-Instruct')
    step='base' if seed=='ref' else int(cp.name.removeprefix('epoch'))*133 if hm else 58
    rec=dict(dataset=ds,priority='P1',method=method,method_key=key,tag=tag,name=name,seed=seed,budget='N/A',root=root,rho=rho,base=str(base),alias_of='',test_expected={HS:1000,HU:1593,EV:2000}[ds],dev_expected=500,task=task,sp=sp,ts=ts,step=step,cp=str(cp),dev=str(dv),test=str(te),freeze=f,lock=str(lock))
    if seed!='ref':rec['train']=str(cp.parent if hm else cp)
    out.append(rec)
    if method=='Full SAIP':
     out.append(dict(rec,method='SafeProj',alias_of=root,root=folder+'/SafeProj/seed_'+str(seed)))
 for r in out:
  r['run_id']=r['dataset']+'__'+('SafeProj_'+str(r['seed']) if r['alias_of'] else r['name'])
 assert len({v['root'] for v in out})==len(out) and len({v['run_id'] for v in out})==len(out)
 return out
if __name__=='__main__':
 import collections
 a=matrix();print(collections.Counter((r['dataset'],r['priority']) for r in a))
 for v in a:
  if not Path(v['cp']).is_dir():print('missing cp',v['cp'])

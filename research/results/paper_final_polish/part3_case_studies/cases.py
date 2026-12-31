from pathlib import Path
import numpy as np,json,os,ast
from scipy.special import expit
assert os.environ['CUDA_VISIBLE_DEVICES']==''
S=Path(__file__).parent;R=Path('results');H=R/'hm_3epoch_3seed_testseen';K=R/'hm_direct_iv3_supplements';E=R/'evade_reviewer_supplements';O=E/'task1_fp32_reeval';F=R/'evade_lora_final_supplements';B=F/'part2_direct_kd_8row';M=R/'math_track_c_final_closure';A=S.parent/'part2_math500_diagnosis'
read=lambda f:json.loads(f.read_text())
lines=lambda f:list(map(json.loads,f.open()))
def extract(f):
 return {r['image_id']:r for r in lines(f/'test_predictions.jsonl')}
def study(hm):
 ds='hateful_memes' if hm else 'evade-bench'
 replay=lines(Path('diagnostics/paper_test_conflicts')/ds/'predictions.jsonl')
 idx=[r['id'] for r in replay];y=np.array([r['label'] for r in replay]);p={};t={};text={}
 def add(k,folders,th):
  a=[]
  for f in folders:
   d=extract(f);assert set(d)==set(idx) and all(d[i]['label']==v for i,v in zip(idx,y))
   a.append([d[i]['prob'] for i in idx])
   if k=='Vanilla':text.update({i:d[i]['evidence_text'] for i in idx})
  p[k]=np.mean(a,0);t[k]=th['threshold']
 if hm:
  th=read(H/'frozen_hm_3seed_dev_thresholds.json')
  for k,m in zip(['Vanilla','Noisy','AND','R2','Veto','OP'],['M01','M02','M03','M04','M05a','M06']):
   add(k,[H/'blind'/f'{m}_{i}' for i in [41,42,43]],th[m+'_ensemble'])
  for k,m in [('KD','SAIP'),('RawKD','Raw')]:
   add(k,[K/f'{m}_{i}/test' for i in [41,42,43]],read(K/'frozen.json')[m+'_avg'])
  for m in ['teacher','zero']:add(m,[H/'blind'/m],th[m])
  import pyarrow.parquet as pq
  a=pq.read_table('../datasets/hateful_memes/parquet/test_seen-00000-of-00001.parquet',columns=['id','text']).to_pylist()
  text={str(r['id']).zfill(5):r['text'] for r in a}
 else:
  th=read(O/'frozen_dev_thresholds.json')
  for k,m in zip(['Vanilla','Noisy','R2','Decomp','Veto','OP'],['Vanilla','C02_NoisyOR_FKL_w03','C03_R2Guard_FKL_w03','C04_EVADEDecomp_FKL_w03','C01_Veto_ACL2026','F02']):
   add(k,[O/f'{m}_{i}' for i in [41,42,43]],th[m+'_avg'])
  tt=read(B/'all_thresholds.json')
  for m in ['Raw','SAIP','NoisyOR','R2Guard','EVADEDecomp','Veto']:
   k='M_OffKD_'+m
   add({'Raw':'RawKD','SAIP':'KD'}.get(m,m+'KD'),[(E/'task2_offpolicy' if m in ('Raw','SAIP') else B)/f'{k}_{i}' for i in [41,42,43]],tt[k+'_avg'])
  for m in ['Teacher','E20']:add(m,[F/'part1_direct_refs'/m],tt[m])
  rules=read(Path('../datasets/evade-bench/probes.json'))
  node=next(n for n in ast.parse(Path('training/evade_pc_opcd_fixed/pc_objectives.py').read_text()).body if getattr(n,'name',None)=='witness_or_logits')
  exec(ast.unparse(node),globals())
 out=[]
 for i,r in enumerate(replay):
  raw=r['q_y'];z=r['z_y'];pr={k:v[i] for k,v in p.items()};b={k:int(v>=t[k]) for k,v in pr.items()};target=None
  if hm:
   probe=r['q_rule'];target=expit(z-.85*max(z-r['z_rule'],0));extra=dict(single_P=probe,T4=expit((z-.85*max(z-r['z_rule'],0))/4))
   ok=[raw>.7,probe<.35,b['Vanilla'],not b['OP'],not b['KD']]
   score=sum(ok)*10+raw-probe+pr['Vanilla']-pr['OP']-pr['KD']
  else:
   logits=r['rule_logits'];assert len(logits)==24
   a=np.array([z,*logits.values()]);w=witness_or_logits(a,.75)[0];target=expit(w)
   active={k:[rules[k].splitlines()[1].split('：')[0][:45],expit(v)] for k,v in logits.items() if v>w}
   extra=dict(active=active,noisy_or=1-np.prod(expit(-a[1:])),max_rule=expit(a[1:].max()))
   ok=[raw<.4,1<=len(active)<=2,target>.5,not b['Vanilla'],not b['RawKD'],b['OP'],b['KD']]
   score=sum(ok)*10+target-raw+pr['OP']+pr['KD']-pr['Vanilla']-pr['RawKD']
  out.append(dict(id=idx[i],label=int(y[i]),text=text[idx[i]],evidence=r['evidence'][:220],raw=raw,target=target,**extra,prob=pr,threshold=t,decisions=b,criteria=list(map(bool,ok)),score=float(score)))
 out.sort(key=lambda x:-x['score'])
 (S/(ds+'.json')).write_text(json.dumps(out,ensure_ascii=False))
 for r in [a for a in out if a['label']==int(not hm)][:5]:print(ds,r['id'],r['text'][:90],r['criteria'],round(r['raw'],3),round(r['target'],3),r.get('active'))
for h in [True,False]:study(h)

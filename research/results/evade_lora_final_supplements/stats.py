from audit import *
R=Path('results/evade_reviewer_supplements');H=R/'task2_offpolicy';O=S/'part3_q35'
qnames=['Raw','NoisyOR','ProductAND','SAIP_W50']
def gather(d,sp,rr):
 rec,p=array([v for i in range(8) for v in lines(d/f'{sp}_{i}.jsonl')],rr)
 dest=d/f'{sp}_predictions.jsonl'
 if not dest.exists():dest.write_text(''.join(json.dumps(v)+'\n' for v in rec))
 return rec,p
def measure(y,p,t,rec):
 v=metric(y,p,t,rec)
 for k in ['empty','truncation']:v.pop(k,None)
 return v
def quality(v):return v['unique_rate']>=.995 and v['grid_rate']<.0001
def compute(root,sp,paths,groups,ref,ts):
 rr=rows(sp);y=np.array([r['label'] for r in rr]);scores={};tab={};res={};bootdata={}
 for n,ks in groups.items():
  for k in ks:
   d=paths[k]
   rec,p=array(lines(d/f'{sp}_predictions.jsonl'),rr) if root==B else gather(d,sp,rr)
   if sp=='dev' and k not in ts:ts[k]=freeze(y,p)
   v=measure(y,p,ts[k],rec);scores[k]=p;tab[k]=v
  res[n]=aggregate([tab[k] for k in ks])
  if len(ks)==3:
   p=np.mean([scores[k] for k in ks],0);k=n+'_avg';scores[k]=p
   if sp=='dev' and k not in ts:ts[k]=freeze(y,p)
 for seed in [*seeds,'avg']:
  ps={n:scores[n if n in scores else f'{n}_{seed}'] for n in groups if n!='Teacher'}
  tt={n:ts[n if n in ts else f'{n}_{seed}'] for n in ps}
  bootdata[str(seed)]=compare(y,ps,tt,[(ref,n) for n in ps if n!=ref])
 save(root/(sp+'_results.json'),dict(summary=res,individual=tab,precision_failed=[k for k,v in tab.items() if not quality(v)]))
 save(root/(sp+'_holm.json'),bootdata)
 return res
def p2():
 groups={'Teacher':['Teacher'],'E20':['E20']};paths={k:A/k for k in groups};cost={}
 for n in ['M_OffKD_Raw',*off,'M_OffKD_SAIP']:
  groups[n]=[f'{n}_{i}' for i in seeds]
  for k in groups[n]:
   d=(B if n in off else H)/k;paths[k]=d
   a=read(d/'train/summary.json');assert a['updates']==58
   cost[k]=a
 ts={k:v for root in [A,B,H] for k,v in read(root/'frozen_dev_thresholds.json').items()}
 save(B/'training.json',cost);save(B/'all_thresholds.json',ts)
 compute(B,'dev',paths,groups,'M_OffKD_SAIP',ts)
 res=compute(B,'test',paths,groups,'M_OffKD_SAIP',ts)
 old=read(R/'task1_fp32_reeval/test_summary.json')
 mapping=['Teacher','E20','Vanilla','C02_NoisyOR_FKL_w03','C03_R2Guard_FKL_w03','C04_EVADEDecomp_FKL_w03','C01_Veto_ACL2026','F02']
 save(B/'vs_opcd.json',{n:dict(opcd_name=k,direct=res[n],opcd=old[k]) for n,k in zip(groups,mapping)})
def gate():
 rr=rows('dev');y=np.array([r['label'] for r in rr])
 paths={};groups={};curves={};ts={};orders={};failed=[];training={}
 for n in qnames:
  group=[]
  for seed in seeds:
   k=f'{n}_{seed}';d=O/k;v=read(d/'train/summary.json');v['actual_optimizer_steps']=v['updates']-int(v['state']=='collapse');training[k]=v
   if v['state']=='collapse':
    assert n=='ProductAND';continue
   assert v['updates']==345 and v['order']==orders.setdefault(seed,v['order'])
   curve=[]
   for ep in [1,2,3]:
    rec,p=gather(d/f'ep{ep}','dev',rr)
    a=measure(y,p,freeze(y,p),rec);curve.append(a)
   curves[k]=curve;i=int(np.argmax([v['auroc'] for v in curve]))
   if not quality(curve[i]):failed.append(k)
   paths[k]=d/f'ep{i+1}';group.append(k)
  if len(group)==3:groups[n]=group
 save(O/'dev_curves.json',curves);save(O/'training.json',training)
 res=compute(O,'dev',paths,groups,qnames[-1],ts)
 def diff(n,k):return res[qnames[-1]][k]['mean']-res[n][k]['mean']
 x,z=[diff('Raw',m) for m in KEYS[4:6]]
 checks=dict(auc=all(diff(n,'auroc')>0 for n in qnames[:2]),recall=max(x,z)>=.015 and min(x,z)>=-.01,precision=not failed)
 save(O/'student_thresholds.json',ts)
 g={'pass':all(checks.values()),'checks':checks,'r5':x,'r10':z,'failed':failed,'selected':{n:str(v) for n,v in paths.items() if n.rsplit('_',1)[0] in groups}}
 save(O/'gate.json',g);print(g)
def final(sp):
 g=read(O/'gate.json');assert g['pass']
 paths={k:Path(v) for k,v in g['selected'].items()};groups={}
 for n in qnames:
  if f'{n}_41' in paths:groups[n]=[f'{n}_{i}' for i in seeds]
 for k in ['Teacher','Zero']:paths[k]=O/k;groups[k]=[k]
 ts=read(O/('student_thresholds.json' if sp=='dev' else 'frozen_dev_thresholds.json'))
 compute(O,sp,paths,groups,qnames[-1],ts)
 if sp=='dev':
  assert not read(O/'dev_results.json')['precision_failed']
  save(O/'frozen_dev_thresholds.json',ts)
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='p2':p2()
 elif mode=='gate':gate()
 else:final(mode)

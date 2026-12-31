"""Align the newly computed math predictions. E4 analysis is conditional on the
already-registered disagreements. Do not compare these teachers to Table 15."""
from significance import *
from math_select import select
from bootstrap import stat_cols
from gates import mathq
from decomp import decompose,terms_rec,statblock
def jobs(locks):
 seen=set()
 for name in locks:
  for r in read(D/f'stage_c/locks/{name}.json')['jobs']:
   n=r['name'];assert n not in seen;seen.add(n)
   yield r
def scored(locks,tag,math=True):
 dest=D/'stage_c/metrics';observed=[];checks=[];existing=recs()
 for r in jobs(locks):
  n=r['name'];cp=Path(r['folder']);sel,log=select(cp.parent)
  for k in sel:assert sel[k]==r[k],(n,k)
  old=r['method'] in ['LS11','LS01']
  for part in ['Dev','PB']+(['Math'] if math else []):
   path=dest/part/(n+'.f32');v=read(path.with_suffix('.json'))
   assert v['adapter']==r['adapter_sha'] and v['sha']==digest(path)
   assert v['source']==digest(R/'math_track_c_final_closure/code/evaluator_c.py')
   reference=None
   if part=='Dev':reference=cp/'dev.f32'
   elif old and part=='PB':reference=Path(existing['PB__'+n,'test']['source_path'])
   same=v['sha']==digest(reference) if reference else N
   assert same!=False,(n,part)
   checks.append(dict(name=n,setting=r['setting'],split=part,new_path=rel(path),sha256=v['sha'],prior_file=rel(reference) if reference else N,exact=same,step=sel['step'],order=sel['order'],p_initial=log[0]['p'],gpu_h=v['gpu_h'],wall=v['wall'],gpus=v['gpus']))
  note={'continuous_pb':'Continuous, paired six-rank protocol, original 248-update Dev selection, full-precision Dev choice',
        'transfer_pb':'Continuous transfer, paired six-rank protocol, original 248-update Dev selection, full-precision Dev choice',
        'mix_matched':'Equal strength logit Mix, paired six-rank protocol, original 248-update Dev selection',
        'e2':'E2, six-rank protocol, matched initial probability, samples and learning rates'}.get(tag,'R6 matches 6-rank R5; order+LR all 248 and pre-update probability checked')
  observed.append(pbjob('AuditPB',n,cp,dest/'PB'/(n+'.f32'),dest/'Math'/(n+'.f32') if math else None,dest/'Dev'/(n+'.f32'),'EVAL_ONLY' if old else 'TRAINED',note))
 dump(f'checks/{tag}_score_check.csv',checks)
 collect(observed,tag)
def bon(z,y):
 assert len(z)==len(y)==3128
 z=z.reshape(-1,8);y=y.reshape(-1,8);mask=z==z.max(1,keepdims=True)
 return float(((y*mask).sum(1)/mask.sum(1)).mean())
def e4():
 db=recs();candidates=[v for v in table(D/'disagreement_settings.csv') if v['selected']=='True']
 t=Test(db)
 rows=[];contrasts=[];simple=[];decomps=[]
 for row in candidates:
  tag=row['candidate'];full='LS11' if row['H']=='512' else 'LS01'
  h='AuditPB__'+full+'Half';a='AuditPB__'+full
  meta=dict(Dataset='PB',Setting=tag,Method_A='Prox',Method_B='Direct',family='E4-conditional',region=row['region'],gamma=row['gamma'],prox_rho=row['Prox'],direct_rho=row['Direct'])
  for sp in ['test','math391']:
   contrasts+=t.compare(h,a,'PB',sp,meta)
  for sp in ['dev','test','math391']:
   allvals=[]
   for i in SEEDS:
    av=[]
    for which,k,rho in [('Direct',a,1.),('Prox',h,.5)]:
     uid=k+'_'+str(i);r=db[uid,sp];d={u:float(r[u]) for u in METRICS};yy=yget('PB',sp)
     if sp=='math391':d['BoN8']=bon(zget(uid,sp),yy)
     entry=dict(setting=tag,teacher=row['teacher'],student='Qwen3-4B',gamma=row['gamma'],split=sp,seed=i,n=len(yy),policy=which,rho=rho,uid=uid,training='REUSED' if which=='Direct' else 'TRAINED',prediction=r['origin'],checkpoint=r['checkpoint'],prediction_path=r['source_path'],**d,threshold=r['threshold'],platt_a=r['platt_a'],platt_b=r['platt_b'],scope='descriptive Dev, fitted here' if sp=='dev' else 'historical PB, Train overlap' if sp=='test' else 'old 391-problem mask, descriptive')
     rows.append(entry);av.append(d)
    allvals.append(av)
   for key1 in allvals[0][0]:
    base=np.array([[z[key1] for z in v] for v in allvals])
    diff=base[:,1]-base[:,0]
    simple.append(dict(setting=tag,split=sp,metric=key1,Direct=base[:,0].mean(),Prox=base[:,1].mean(),Direct_sd=base[:,0].std(ddof=1),Prox_sd=base[:,1].std(ddof=1),mean_delta=diff.mean(),sd_delta=diff.std(ddof=1),seed41=diff[0],seed42=diff[1],seed43=diff[2]))
    if key1 in ('Brier','AUROC'):print(tag,sp,key1,*base.mean(0),diff)
  v0,v1=mathq('R6_Llama',int(row['H']),int(row['L']))[:2];y=yget('PB','dev')
  decs={}
  for name,k,q in [('Direct',a,v1),('Prox',h,v0+.5*(v1-v0))]:
   decs[name]=np.stack([decompose(expit(zget(f'{k}_{s}','dev')),q,y) for s in SEEDS])
  decs['Prox-Direct']=decs['Prox']-decs['Direct']
  for key1,x in decs.items():
   pt,rep=statblock('PB',x)
   for j,s in enumerate(['41','42','43','mean']):
    decomps.append(dict(setting=tag,arm=key1,seed=s,split='dev',**terms_rec(pt[j] if j<3 else pt.mean(0),rep[:,j] if j<3 else rep.mean(1))))
 correct(contrasts,8)
 dump('paired_training_results.csv',rows);dump('paired_training_summary.csv',simple);dump('disagreement_significance.csv',contrasts)
 dump('checks/e4_dev_decomposition.csv',decomps);dump('checks/e4_draw_index.csv',t.validations)
if __name__=='__main__':
 checkref();opt=sys.argv[1]
 if opt=='e4':scored(['e4_full','e4_half11','e4_half01'],'e4');e4()
 elif opt=='e2':scored(sys.argv[2:],'e2',math=False)
 elif opt=='full':scored(['e4_full'],'archived_full_check')
 else:raise ValueError(opt)

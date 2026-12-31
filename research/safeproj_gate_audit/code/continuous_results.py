"""Primary continuous comparison plus the frozen Table 15 coverage check.
Every student outcome is obtained through the ordinary prediction/UID lookup.
"""
from significance import *
from continuous_lock import CASES,OPTIONS,CONTRASTS,binding
from continuous_fit import setting,reference
from continuity_coverage_lock import bind
from cp_reselect import loadstep
from decomp import decompose,TERMS,dev
from bootstrap import weights
from targets import train
from functools import lru_cache

@lru_cache(None)
def cr():
 g=gates_table();core={setting(v):v for v in CASES}
 ext={r['setting']:r for r in table(D/'continuous_transfer.csv') if r['scope']=='Table15'}
 curves={(r['setting'],r['method']):r for r in table(D/'continuous_weights.csv')}
 assert len(core)==5 and len(ext)==16 and len(curves)==20
 return g,core,ext,curves

def weights_for(k):
 g,core,ext,curves=cr()
 x=g[k]
 w={'Raw':0.,'Full':1.,'direct':float(x['r_plain']),'prox':float(x['r_prox']),'teacher_tail':float(ext[k]['teacher_tail_rho'])}
 if k in core:
  w['student_tail']=float(curves[k,'student_tail']['rho'])
  assert all(abs(float(curves[k,n]['rho'])-w[n])<1e-13 for n in OPTIONS)
  for n in OPTIONS:w[n]=float(curves[k,n]['rho'])
 return w

def aliases(db,k,sp):
 g,core,ext,curves=cr()
 eligible=k in core
 vname=core.get(k,{'HM_Qwen25VL':'HM_Qwen25VL_test'}.get(k,k))
 view=views(db).get(vname)
 if sp=='math391':view=views(db).get(k+'_MATH391')
 raw=full=None
 if view:raw,_,full=view.arms
 if k=='HM_Qwen35':raw='HM35pair__RawKD'
 if k=='EVADE_Qwen35':raw='Q35rescored__Raw'
 w=weights_for(k);families={}
 for m,rho in w.items():
  if rho==0:families[m]=raw
  elif rho==1:families[m]=full
  elif m in ['direct','prox']:
   if k=='HM_Qwen35':families[m]='HM35pair__Direct'
   elif k=='HM_Qwen3':families[m]='HMcontinuous__HMBF_'+('M3' if m=='direct' else 'M4')
   elif k.startswith('PB') and k!='PB1024_512':
    prefix='AuditOOD__' if sp=='math391' else 'AuditPB__'
    families[m]=prefix+'E2'+k+('_M3' if m=='direct' else '_M4')
   else:families[m]=None
  else:
   prefix='AuditPB__' if k.startswith('PB') else 'HMtail__'
   families[m]=None if k=='PB1024_512' else prefix+('CT' if m=='teacher_tail' else 'CS')+k
 for m,stem in families.items():
  if stem is not None and not all((stem+'_'+str(s),sp) in db for s in SEEDS):families[m]=None
 return w,families
def context(k,sp):
 g,core,_,_=cr()
 return dict(setting=k,dataset=SET[k].ds,split=sp,scope='core' if k in core and sp=='test' else 'coverage' if sp=='test' else 'secondary',exposure='previously evaluated, PB train question overlap' if sp=='test' and k.startswith('PB') else 'historical evaluation',original_release='rejected earlier, exploratory re-evaluation' if k.startswith('EVADE_Qwen35') else 'see inventory')

def student_rows(db,k,sp,identities,strict):
 w,fam=aliases(db,k,sp);out0=[]
 for arm,rho in w.items():
  stem=fam[arm]
  is_alias=next((z for z in list(w)[:list(w).index(arm)] if stem and stem==fam[z]),N)
  fixed=dict(**context(k,sp),policy=arm,rho=rho,stem=stem or M,alias_of=is_alias)
  if not stem:
   if strict:assert k in ['PB1024_512','HM_IV'] or (arm=='Full' and k in ('EVADE_Qwen35','HM_Qwen35')),(k,arm,sp)
   out0.append(dict(**fixed,seed='mean',status='MISSING_DATA',note='no comparable student for this endpoint or weight',n_seeds=0))
   continue
  vals=[]
  for s in SEEDS:
   uid=stem+'_'+str(s);data=db[uid,sp];d=identities.get(uid)
   if strict:assert d is not None,uid
   if d:
    assert int(d['K'])==0 and int(d['seed'])==s
    assert Path(d['checkpoint_path']).resolve()==Path(data['checkpoint']).resolve()
    if d['rho'] not in (N,M):assert abs(float(d['rho'])-rho)<1e-13,(uid,rho,d['rho'])
    if stem.startswith(('AuditPB__CT','AuditPB__CS','HM35pair__','HMtail__','AuditPB__E2PB','HMcontinuous__')):
     a,b=train(k)[:2]
     sha0=vhash(a+rho*(b-a),'<f4')
     ex={d['target_vector_hash'],d.get('target_input_hash_f64',M)}
     assert sha0 in ex or vhash(a+rho*(b-a)) in ex,(uid,ex)
   z=np.array([float(data[u]) for u in METRICS]);vals.append(z)
   out0.append(dict(**fixed,seed=s,n_seeds=1,uid=uid,status='IDENTICAL' if is_alias!=N else data['origin'],student_origin=data['origin'],checkpoint=data['checkpoint'],prediction=data['source_path'],logit=data['logit_f32_hash'],training_target=d['target_vector_hash'] if d else M,**dict(zip(METRICS,z))))
  for fn,method in [('mean',np.mean(vals,axis=0)),('sd',np.std(vals,axis=0,ddof=1))]:
   out0.append(dict(**fixed,seed=fn,n_seeds=3,status='IDENTICAL' if is_alias!=N else 'VERIFIED',**dict(zip(METRICS,method))))
 return out0

def comparisons(t,k,sp):
 d=SET[k].ds;w,fam=aliases(t.db,k,sp)
 pairs=list(CONTRASTS) if k in cr()[1] else [('teacher_tail','direct'),('teacher_tail','prox')]
 primary=[];extra=[]
 for a,b in list(dict.fromkeys(pairs+[('prox','direct')]+[(i,'Raw') for i in w if i not in ('Raw',)]+[(i,'Full') for i in w if i not in ('Raw','Full')])):
  iscore=sp=='test' and (a,b) in CONTRASTS and k in cr()[1]
  info=dict(Dataset=d,Setting=k,Method_A=a,Method_B=b,rho_A=w[a],rho_B=w[b],family='five settings x five contrasts x two metrics' if iscore else 'descriptive paired differences only')
  results=t.compare(fam[a],fam[b],d,sp,info)
  if iscore:primary+=results
  else:
   for r in results:r.update(P_Raw=N,P_Holm=N,Significant=N,Winner=N,Holm_slots=N)
   extra+=results
 return primary,extra

def robustness(data):
 lookup={(r['setting'],r['policy'],str(r['seed']),r['split']):r for r in data if r['status'] not in ('MISSING_DATA','INCOMPARABLE') and str(r['seed'])!='sd'}
 scopes=[('three_main',['HM_Qwen3','EVADE_Qwen3','PB512_512']),('five_locked',[setting(v) for v in CASES]),('transport_14',[k for k in SET if k not in ('HM_IV','PB1024_512')])]
 rows=[]
 for group,ks in scopes:
  for sd in [*SEEDS,'mean']:
   def stats(a):
    if not all((k,a,str(sd),'test') in lookup for k in ks):return None
    return np.array([[float(lookup[k,a,str(sd),'test'][m]) for m in METRICS] for k in ks])
   arms=['Raw','Full',*OPTIONS] if group!='transport_14' else ['Raw',*OPTIONS[:3]]
   ser={a:stats(a) for a in arms}
   if any(z is None for z in ser.values()):continue
   best=np.min([ser[k][:,0] for k in arms],axis=0)
   for method,x in ser.items():
    d=x[:,0]-ser['Raw'][:,0];to=x[:,0]-ser['direct'][:,0];dv=x[:,1]-ser['direct'][:,1]
    gain=d<0;harm=d>0;worst=int(d.argmax());reg=x[:,0]-best
    row=dict(cohort=group,seed=sd,policy=method,n_settings=len(ks),weighting='equal per listed setting, conditional on fixed students',settings='|'.join(ks),**dict(zip(METRICS,x.mean(0))),
     vs_Raw=d.mean(),vs_direct=to.mean(),vs_prox=(x[:,0]-ser['prox'][:,0]).mean(),AUROC_vs_direct=dv.mean(),
     improved=int(gain.sum()),same=int((d==0).sum()),worse=int(harm.sum()),negative_transfer=harm.mean(),largest_delta=d[worst],max_harm=max(0.,d[worst]),worst_setting=ks[worst],mean_positive_excess=np.maximum(d,0).mean(),mean_regret=reg.mean(),max_regret=reg.max(),regret_set='|'.join(arms))
    if group=='transport_14':row['weighting']='14 setting labels, includes shared Raw and repeated budgets; not independent tasks'
    rows.append(row)
 return rows
def main():
 binding();bind();db=recs();t=Test(db);strict='--draft' not in sys.argv
 g,core,ext,curves=cr()
 identities={r['uid']:r for r in table(D/'checks/observation_training_identity.csv')}
 study=[];primary=[];extra=[]
 for k in g:
  parts=['test']
  if k=='HM_Qwen3' or k=='HM_Qwen35':parts+=['unseen']
  if k in ('PB512_512','PB512_128','PB128_128','PB128_512'):parts+=['math391']
  for sp in parts:
   study+=student_rows(db,k,sp,identities,strict)
   a,b=comparisons(t,k,sp);primary+=a;extra+=b
 correct(primary,50)
 costs=robustness(study)
 print('frozen family',Counter(v['Comparison_Status'] for v in primary),'summary rows',len(costs),flush=True)
 if strict:
  assert all(v['Comparison_Status'] in ('IDENTICAL','VERIFIED') for v in primary)
  assert len(costs)==(6+6+4)*4
  for k in ('HM_Qwen3','EVADE_Qwen3','PB128_128','PB512_512','PB512_128'):
   x=next(r for r in extra if r['Setting']==k and r['Method_A']=='prox' and r['Method_B']=='direct' and r['split']=='test' and r['Metric']=='Brier')
   v=next(r for r in table(D/'core_paired_significance.csv') if r['Setting']==('HM_seen' if k=='HM_Qwen3' else core[k]) and r['contrast']=='M4-M3' and r['Metric']=='Brier')
   assert abs(float(x['Mean_Delta'])-float(v['Mean_Delta']))<1e-13
 prefix='' if strict else 'checks/preview_'
 for file,data in [('continuous_students',study),('continuous_paired',primary),('continuous_secondary',extra),('continuous_robustness',costs),('continuous_draw_index',t.validations)]:
  if data:dump(prefix+file+'.csv',data)
if __name__=='__main__':main()

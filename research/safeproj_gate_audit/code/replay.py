"""E3 policy replay. Fixed realized students, fixed Test metrics, Dev variability only."""
from policies import *
from stability import cachefile
from bootstrap import B,FRACTIONS,stat_cols
def replay(db,v,f,mode,meta):
 k=v.k;name=v.name;ds=v.ds
 info=dict(view=name,setting=k,dataset=ds,evaluation_split=v.split,scope=v.role,fraction=f,design=mode,original_units=meta['original_units'],sampled_units=meta['sampled_units'],draws=B,protocol=v.memo)
 baseinfo=dict(**info,direct_switch=float(meta['direct_switch']),prox_switch=float(meta['prox_switch']),disagreement_rate=float(meta['disagreement_rate']),target_brier_delta=float(meta['target_brier_delta_mean']),student_ids='|'.join(x or M for x in v.arms))
 if not complete(db,v):
  return [dict(**baseinfo,status='INCOMPARABLE' if not v.comparable else 'MISSING_DATA',seed='mean',subset='all',n_used=0)]
 arr=arm_metrics(db,v,['Brier','AUROC'])
 with np.load(D/cachefile(k,f,mode)) as draws:qd,qp=[(draws[n]*2).astype(int) for n in ('Q_direct','Q_prox')]
 assert len(qd)==len(qp)==B
 change=qd!=qp
 assert sum(change)==int(meta['disagreements'])
 data=dict(direct=qd*.5,prox=qp*.5);rows=[]
 dist=f'draws/replay/{name}_{mode}_{int(f*100)}.npz'
 for seed,mat in [('mean',arr.mean(1))]+[(s,arr[:,j]) for j,s in enumerate(SEEDS)]:
  b=mat[:,0];auc=mat[:,1];bd,bp=b[qd],b[qp];ad,ap=auc[qd],auc[qp]
  delta=bp-bd;delta_auc=ap-ad
  assert (delta[~change]==0).all() and (delta_auc[~change]==0).all()
  for key,vals in zip(['direct_brier','prox_brier','delta','direct_auroc','prox_auroc','delta_auc'],[bd,bp,delta,ad,ap,delta_auc]):data[key+'_'+str(seed)]=vals
  for tag,use in [('all',np.ones(B,bool)),('disagreement',change),('agree',~change)]:
   info2=dict(**baseinfo,status='VERIFIED' if sum(use) else 'NA',seed=seed,subset=tag,n_used=sum(use),distribution=dist)
   if not use.any():rows.append(dict(**info2,detail='no draws in this subset'));continue
   def avg(z):return float(z[use].mean())
   rows.append(dict(**info2,raw_brier=b[0],half_brier=b[1],full_brier=b[2],raw_auroc=auc[0],half_auroc=auc[1],full_auroc=auc[2],
    direct_brier=avg(bd),prox_brier=avg(bp),direct_auroc=avg(ad),prox_auroc=avg(ap),**stat_cols('delta_brier',delta[use]),**stat_cols('delta_auroc',delta_auc[use]),
    direct_harm=avg((qd>0)&(bd>b[0])),prox_harm=avg((qp>0)&(bp>b[0])),direct_worse_than_raw=avg(bd>b[0]),prox_worse_than_raw=avg(bp>b[0]),
    direct_full_worse_than_half=avg((qd==2)&(b[2]>b[1])),prox_full_worse_than_half=avg((qp==2)&(b[2]>b[1])),
    prox_better=avg(delta<0),direct_better=avg(delta>0),equal_brier=avg(delta==0),detail='fixed models, empirical Dev quantiles only'))
 np.savez_compressed(out(dist),**data)
 return rows
def main():
 checkref();db=recs();lookup=gates_table();vx=views(db);rows=[]
 meta={(r['setting'],float(r['fraction']),r['design']):r for f in ['dev_stability.csv','checks/vision_label_stability.csv'] for r in table(D/f)}
 for v in vx.values():
  for f in FRACTIONS:
   for mode in (['group','labels'] if v.ds!='PB' else ['group']):
    rows+=replay(db,v,f,mode,meta[v.k,f,mode])
 for k in lookup:
  if not any(v.k==k for v in vx.values()):
   for f in FRACTIONS:
    r=meta[k,f,'group']
    rows.append(dict(view=k,setting=k,dataset=r['dataset'],fraction=f,design='group',draws=B,status='MISSING_DATA',n_used=0,seed='mean',subset='all',detail='no matched all-tier test predictions. No substitution or deletion',direct_switch=r['direct_switch'],prox_switch=r['prox_switch'],disagreement_rate=r['disagreement_rate']))
 focus=[r for r in rows if r['fraction']==1 and r['design']=='group' and r['seed']=='mean' and r['subset']=='all']
 for r in focus:print(r['view'],r['status'],*[float(f"{r.get(k,np.nan):.7g}") for k in ['direct_brier','prox_brier','delta_brier_mean','delta_auroc_mean','direct_harm','prox_harm']])
 dump('bootstrap_policy_replay.csv',rows)
 dump('policy_replay_summary.csv',focus)
 out1=[]
 for r in rows:
  if r['seed']!='mean' or r['subset']!='all':continue
  rec=meta[r['setting'],r['fraction'],r['design']]
  for method in ['direct','prox']:
   out1.append(dict(view=r['view'],setting=r['setting'],design=r['design'],fraction=r['fraction'],units=rec['sampled_units'],method=method,raw=rec[method+'_raw'],half=rec[method+'_half'],full=rec[method+'_full'],switch=rec[method+'_switch'],disagreement=rec['disagreement_rate'],student_brier=r.get(method+'_brier',M),student_AUROC=r.get(method+'_auroc',M),delta=r.get('delta_brier_mean',M),delta_p025=r.get('delta_brier_p025',M),delta_p975=r.get('delta_brier_p975',M),status=r['status']))
 dump('policy_plot_data.csv',out1)
if __name__=='__main__':main()

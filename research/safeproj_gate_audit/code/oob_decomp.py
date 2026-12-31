"""Post hoc E5 checkpoint diagnostic motivated by the observed LOO instability.
No test labels, training, per-draw hyperparameter search, or fitting. Reuse E3 choices.
"""
from cp_reselect import preset,record,verify,spec_views,design,weights
from decomp import *
from datetime import datetime,timezone
spec=dict(trigger='After inspecting Figure 5 and sensitivity of Half to deletion of one Dev problem for checkpoint selection. Exploratory.',scope='All four PB budgets with existing Qwen3 trajectories. Every tier and seed. Specific to checkpoint selection. No Test evaluation. Original groups and weights.',method='For each of the existing 10000 paired 100%-unit E3 draws, use stored per-seed Dev-selected checkpoint on solution rows from absent problems. Compare to the ordinary full-Dev-selected checkpoint on the same absent problems as a diagnostic only. No replacement of the paper estimand. No independent evaluation claim. Compare means within seeds and then across seeds. Draw percentiles are not confidence limits.',choices=digest(D/'draws/cp_choices_PB.npz'),cp_lock=digest(D/'stage_c/e3_cp/extension.json'))
def run():
 preset();verify('PB');db=recs();ds='PB'
 fp=D/'stage_c/e3_cp/oob_extension.json'
 if not fp.exists():dumpjson(fp,dict(utc=datetime.now(timezone.utc).isoformat(),**spec))
 obj=read(fp);obj.pop('utc');assert obj==spec
 code=np.load(D/'draws/cp_choices_PB.npz',allow_pickle=False)
 x=weights(ds,'dev',1.0);w=(x==0).astype(float);n=w.sum(1)
 assert len(x)==10000 and np.all(n>0)
 w/=n[:,None]
 rows=[];cs=[]
 for v in spec_views(ds,db):
  a,b,y,ids=dev(v.k)[:4]
  assert ids==readids(ds,'dev') and np.array_equal(y,yget(ds,'dev'))
  raw={}
  for t,stem in enumerate(v.arms):
   tier=['Raw','Half','Full'][t];q=a+t*.5*(b-a)
   for sd in SEEDS:
    uid=v.uid(stem,sd);cp,base,z,crit=record(ds,uid,db)
    j=code[uid+'_100']
    losses=(expit(z)-y)**2
    assert np.array_equal(j,np.argmin(x.astype(float)@losses.T,axis=1))
    arr=np.stack([decompose(expit(z0),q,y) for z0 in z])
    sim=(w@arr.transpose(1,0,2).reshape(len(y),-1)).reshape(B,len(cp),4)
    fixed=sim[:,base];resel=sim[np.arange(B),j]
    raw['fixed',tier,sd]=fixed;raw['reselect',tier,sd]=resel
    assert np.array_equal(fixed[j==base],resel[j==base])
    cs.append(dict(view=v.name,uid=uid,seed=sd,tier=tier,current=cp[base].name,changed=np.mean(j!=base),OOB_fixed=fixed[:,3].mean(),OOB_reselect=resel[:,3].mean(),dif_OOB_mean=(resel-fixed)[:,3].mean()))
  for mode in ['fixed','reselect']:
   for t in ['Raw','Half','Full']:
    raw[mode,t,'mean']=np.mean([raw[mode,t,s] for s in SEEDS],axis=0)
   for sd in [*SEEDS,'mean']:
    for (t0,t1) in [('Full','Raw'),('Half','Raw'),('Half','Full')]:
     d=raw[mode,t0,sd]-raw[mode,t1,sd]
     assert np.max(abs(d[:,3]-d[:,:3].sum(1)))<1e-12
     rec=dict(setting=v.k,seed=sd,mode=mode,contrast=t0+'-'+t1,draws=B,oob_min=n.min(),oob_mean=n.mean(),oob_max=n.max(),share_student_higher=np.mean(d[:,3]>0),reversal_share=np.mean((d[:,0]<0)&(d[:,1]<0)&(d[:,2]>0)&(d[:,3]>0)))
     for j,t in enumerate(TERMS):
      rec[t]=d[:,j].mean()
      rec[t+'_p025'],rec[t+'_p975']=ci(d[:,j])
     rows.append(rec)
     if v.k=='PB512_512' and sd=='mean':print(mode,t0,t1,rec['Student'],rec['share_student_higher'],rec['reversal_share'])
  f=out(f'draws/cp_oob/{v.k}.npz')
  np.savez_compressed(f,terms=TERMS,draw_n=n,**{'_'.join(map(str,k)):v0 for k,v0 in raw.items()})
 dump('checks/cp_oob_deltas.csv',rows);dump('checks/cp_oob_choices.csv',cs)
if __name__=='__main__':run()

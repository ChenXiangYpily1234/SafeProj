"""E3 exploratory Dev/checkpoint coupling test. Fixed initialization and training.
'plan' reads only Dev predictions, weight manifests and the existence/path of
earlier evaluation files. It locks any needed extra scoring before analysis.
"""
from cp_extension_lock import CP,spec,datetime,timezone
from significance import *
from bootstrap import FRACTIONS
from stability import cachefile
def preset():
 checkref()
 s=read(CP/'extension.json');s.pop('utc');assert s==spec
 assert digest(CP/'extension.json')=='46280d5a3987f13559c53ac5d85324d8ed5329dbe5b9fa75588ceaf9bda39c1f'
def candidates(ds):
 return (1,2,3) if ds=='HM' else (62,124,186,248)
def loadstep(ds,path):
 if ds=='PB':
  z=f32(path/'dev.f32')
  assert vhash(z,'<f4')==read(path/'dev.json')['sha']
  assert read(path/'dev.json')['evaluator']==digest(R/'math_track_c_final_closure/code/evaluator_c.py')
  return z
 return vision(ds,'dev',parts(path,'dev'))[0]
def record(ds,uid,db):
 cp=Path(db[uid,'dev']['checkpoint'])
 assert cp.is_dir()
 tr=cp.parent
 c=candidates(ds)
 cp_list=[tr/(('epoch' if ds=='HM' else 'step')+str(v)) for v in c]
 baseline=cp_list.index(cp)
 dev=np.array([loadstep(ds,p) for p in cp_list])
 y=ids_y_for(ds,'dev')[1]
 criterion=[roc_auc_score(y,z) if ds=='HM' else meanrisk(expit(z),y) for z in dev]
 opt=int((np.argmax if ds=='HM' else np.argmin)(criterion))
 assert baseline==opt,(cp,criterion)
 if ds=='PB':assert np.array_equal(dev[opt],zget(uid,'dev'))
 else:
  h=uid.replace('HMrescored__R8_HM','R8HM__R8_HM').replace('HMrescored__','primaryHM__')
  assert np.array_equal(dev[opt],zget(h,'dev'))
 return cp_list,baseline,dev,criterion
def spec_views(ds,db):
 return [v for x,v in views(db).items() if v.ds==ds and x in spec['scope'] and x!='HM_unseen']
def file_for(ds):return D/('stage_c/locks/cp_'+ds+'.json')
def no_overwrite(file,payload):
 if file.exists():assert read(file)==payload
 else:dumpjson(file,payload)
def path_name(uid,j):
 key,seed=uid.split('__')[-1].rsplit('_',1)
 return 'CP_'+key+'_'+str(j)+'_'+seed
def plan(ds):
 db=recs()
 vv=spec_views(ds,db)
 assert len(vv)==(1 if ds=='HM' else 4)
 assert all(complete(db,v) for v in vv)
 roster={};resources={};choices={};csvrows=[]
 y=ids_y_for(ds,'dev')[1]
 fixed={r['folder']:r['file'] for r in table(R6/'selection.csv')}
 units=design(ds,'dev')[1];wc={f:weights(ds,'dev',f) for f in FRACTIONS}
 for v in vv:
  for t,m in enumerate(v.arms):
   for seed in SEEDS:
    uid=v.uid(m,seed)
    if uid not in roster:
     cp,base,z,crit=record(ds,uid,db)
     roster[uid]=(cp,base,z,crit)
     for f,w in wc.items():
      # HM midrank AUROC, PB evaluated by solution-level squared error
      if ds=='HM':values=np.stack([scoredraws(w,y,q)[:,1] for q in z]);sel=values.argmax(0)
      else:values=(expit(z)-y)**2@w.astype(float).T/w.sum(1);sel=values.argmin(0)
      choices[uid+'_'+str(int(f*100))]=sel.astype('u1')
    cp,base,z,crit=roster[uid]
    for f in FRACTIONS:
     sel=choices[uid+'_'+str(int(f*100))]
     with np.load(D/cachefile(v.k,f)) as src:
      qd=src['Q_direct'];qp=src['Q_prox']
     use=((qd==t/2)|(qp==t/2))
     for i,(pt,step) in enumerate(zip(cp,candidates(ds))):
      k=path_name(uid,step)
      if k not in resources:
       if ds=='PB':ad=read(pt/'weights.json')['adapter']
       else:ad=digest(pt/'adapter_model.safetensors')
       archived=db[uid,'test']['source_path'] if base==i else (fixed.get(rel(pt),M) if ds=='PB' else M)
       resources[k]=dict(uid=uid,seed=seed,ds=ds,step=step,selected=base==i,name=k,folder=rel(pt),adapter_sha=ad,train_dev=vhash(z[i],'<f4'),dev_metric='max AUROC' if ds=='HM' else 'min Brier',score=crit[i],total_choice_occurrences=0,archive_test_file=archived)
      n=int(sum(use&(sel==i)));resources[k]['total_choice_occurrences']+=n
      csvrows.append(dict(view=v.name,setting=v.k,uid=uid,seed=seed,tier=t/2,fraction=f,units=len(units),step=step,full_dev_selected=base==i,boot_selected=int(sum(sel==i)),chosen_by_at_least_one=n,chosen_by_direct=int(sum((qd==t/2)&(sel==i))),chosen_by_prox=int(sum((qp==t/2)&(sel==i))),n_draws=B,checkpoint=rel(pt),selection_array=uid+'_'+str(int(f*100))))
 jobs=[];hm={}
 for k,r in resources.items():
  a=r['archive_test_file']
  if r['total_choice_occurrences']==0 and not r['selected']:r['action']='NOT_REQUIRED'
  elif a!=M:
   assert all(Path(x).is_file() for x in a.split('|'))
   r['action']='REUSED'
  else:
   r['action']='EVAL_ONLY'
   assert not r['selected']
   f=Path(r['folder'])/'adapter_model.safetensors'
   assert f.exists() and r['adapter_sha']==digest(f)
   if ds=='PB':
    jobs.append(dict(name=k,folder=r['folder'],adapter_sha=r['adapter_sha'],step=r['step'],uid=r['uid'],seed=r['seed']))
   else:hm[k]=dict(adapter=r['folder'],sha256=r['adapter_sha'])
 assert len(jobs)<=90 and len(hm)<=18
 mapping=file_for(ds)
 if ds=='PB':
  if mapping.exists():assert read(mapping)['jobs']==jobs
  else:dumpjson(mapping,dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),jobs=jobs))
 else:no_overwrite(mapping,hm)
 dest=out('draws/cp_choices_'+ds+'.npz')
 if dest.exists():
  with np.load(dest,allow_pickle=False) as x:assert set(choices)==set(x) and all(np.array_equal(x[k],v) for k,v in choices.items())
 else:np.savez_compressed(dest,**choices)
 dump('checks/cp_'+ds+'_plan.csv',resources.values());dump('checks/cp_'+ds+'_selection.csv',csvrows)
 h=CP/('plan_'+ds+'.json')
 obj=dict(extension=digest(CP/'extension.json'),plan=digest(D/('checks/cp_'+ds+'_plan.csv')),lock=digest(mapping),draws=digest(dest),selected=digest(D/('checks/cp_'+ds+'_selection.csv')))
 if h.exists():
  saved=read(h);saved.pop('utc');assert saved==obj
 else:dumpjson(h,dict(utc=datetime.now(timezone.utc).isoformat(),**obj))
 print(ds,Counter(r['action'] for r in resources.values()),'trained arms',len(roster),'additional evaluation',len(jobs or hm))
def verify(ds):
 h=read(CP/('plan_'+ds+'.json'))
 assert h['extension']==digest(CP/'extension.json') and h['lock']==digest(file_for(ds))
 assert h['draws']==digest(D/f'draws/cp_choices_{ds}.npz')
 assert h['plan']==digest(D/f'checks/cp_{ds}_plan.csv')
 assert h['selected']==digest(D/f'checks/cp_{ds}_selection.csv')
def metrics(ds,db):
 lookup={};records=[]
 for row in table(D/f'checks/cp_{ds}_plan.csv'):
  if row['action']=='NOT_REQUIRED':continue
  uid=row['uid'];k=row['name'];cp=Path(row['folder']);step=int(row['step'])
  for sp in (['test'] if ds=='PB' else ['test','unseen']):
   ids,y=ids_y_for(ds,sp)
   if row['selected']=='True':
    e=db[uid,sp];z=zget(uid,sp);paths=e['source_path'].split('|')
    assert cp.resolve()==Path(e['checkpoint']).resolve() and vhash(z,'<f4')==e['logit_f32_hash']
    assert sourcehash(paths)[0]==e['source_hash']
   elif ds=='PB':
    if row['action']=='REUSED':
     f=Path(row['archive_test_file'])
     assert any(r['folder']==str(cp) and r['file']==str(f) for r in table(R6/'selection.csv'))
    else:
     f=D/f'stage_c/metrics/PB/{k}.f32';a=read(f.with_suffix('.json'))
     assert a['adapter']==row['adapter_sha'] and a['sha']==digest(f) and a['source']==digest(R/'math_track_c_final_closure/code/evaluator_c.py')
    z=f32(f,len(y));paths=[str(f)]
   else:
    b=D/'stage_c/hm_eval'/k
    paths=parts(b,sp)
    assert len(paths)==8
    for i,p in enumerate(paths):
     c=read(b/f'check_{i}.json')
     assert c['checkpoint_sha256']==row['adapter_sha'] and Path(c['source']).resolve()==cp.resolve()
     assert c[sp]['output_sha256']==digest(p)
     assert c['dev']['output_sha256']==digest(b/f'dev_{i}.jsonl')
    z=vision(ds,sp,paths)[0]
   br=meanrisk(expit(z),y);au=roc_auc_score(y,z)
   if row['selected']=='True':assert abs(br-float(e['Brier']))<1e-13 and abs(au-float(e['AUROC']))<1e-13
   lookup[uid,step,sp]=np.array([br,au])
   records.append(dict(**row,split=sp,n=len(z),Brier=br,AUROC=au,logit_hash=vhash(z,'<f4'),index=rel(D/indexpath(ds,sp)),id_hash=ihash(ids),label_hash=vhash(y,'u1'),prediction_path='|'.join(map(rel,paths)),prediction_bundle_hash=sourcehash(paths)[0],experiment_status=row['action'],scope='E3 exploratory CP sensitivity only, no checkpoint selection on Test'))
 return lookup,records
def analyze(ds,db):
 verify(ds)
 met,records=metrics(ds,db);rows=[];freq=[]
 choices=np.load(D/f'draws/cp_choices_{ds}.npz',allow_pickle=False)
 for name,v in views(db).items():
  if name not in spec['scope'] or v.ds!=ds:continue
  for f in FRACTIONS:
   with np.load(D/cachefile(v.k,f)) as a:qd,qp=[(2*a[q]).astype(int) for q in ('Q_direct','Q_prox')]
   seedarr=[];sel_records=[]
   for seed in SEEDS:
    scores=np.full((3,B,2),np.nan)
    baseline=np.zeros((3,2))
    for tier,m in enumerate(v.arms):
     uid=v.uid(m,seed);sp=v.split
     sel=choices[uid+'_'+str(int(f*100))]
     diag=next(r for r in records if r['uid']==uid and r['split']==sp and r['selected']=='True')
     baseline[tier]=[float(db[uid,sp][k]) for k in ['Brier','AUROC']]
     freq.append(dict(view=name,tier=tier/2,seed=seed,uid=uid,full_dev_step=diag['step'],fraction=f,cp_switch_rate=np.mean(np.array(candidates(ds))[sel]!=int(diag['step']))))
     for i,step in enumerate(candidates(ds)):
      if (uid,step,sp) in met:scores[tier,sel==i]=met[uid,step,sp]
    vec=np.stack((baseline[qd],baseline[qp],scores[qd,np.arange(B)],scores[qp,np.arange(B)]))
    assert np.isfinite(vec).all()
    assert np.array_equal(vec[2][qd==qp],vec[3][qd==qp])
    seedarr.append(vec)
   values=np.stack(seedarr)
   loc=out(f'draws/cp_replay/{name}_{int(f*100)}.npz')
   np.savez_compressed(loc,metrics=values,columns=['fixed_direct','fixed_prox','reselect_direct','reselect_prox'],seeds=SEEDS,qd=qd/2,qp=qp/2,metrics_order=['Brier','AUROC'])
   for seed,x in [('mean',values.mean(axis=0)),*zip(SEEDS,values)]:
    for tag,mask in [('all',np.ones(B,bool)),('disagreement',qd!=qp)]:
     if not mask.any():continue
     for j,field in enumerate(('Brier','AUROC')):
      sd,sp,rd,rp=x[:,:,j][:,mask]
      dd=sp-sd;dr=rp-rd
      ref=next(e for e in fixed_results if e['view']==name and e['fraction']==str(f) and e['seed']==str(seed) and e['subset']==tag)
      assert abs(float(ref['delta_'+field.lower()+'_mean'])-dd.mean())<1e-13
      rows.append(dict(view=name,setting=v.k,split=v.split,metric=field,seed=seed,fraction=f,subset=tag,n_used=int(mask.sum()),draws=B,fixed_direct=sd.mean(),fixed_prox=sp.mean(),delta_fixed=dd.mean(),reselect_direct=rd.mean(),reselect_prox=rp.mean(),delta_reselect=dr.mean(),delta_shift=(dr-dd).mean(),empirical_p025=ci(dr)[0],empirical_p975=ci(dr)[1],distribution=rel(loc),scope='post hoc Dev CP reselection, training and Test fixed'))
      if seed=='mean' and tag=='all' and f==1 and field=='Brier':print(name,float(dd.mean()),float(dr.mean()))
 choices.close()
 return records,rows,freq
def main():
 preset();cmd=sys.argv[1]
 if cmd=='plan':plan(sys.argv[2]);return
 assert cmd in ['report','hm_preview']
 global fixed_results
 fixed_results=[v for v in table(D/'bootstrap_policy_replay.csv') if v['design']=='group' and v['status']=='VERIFIED']
 db=recs();records=[];rows=[];freq=[]
 for ds in (['HM'] if cmd=='hm_preview' else ['HM','PB']):
  a,b,c=analyze(ds,db);records+=a;rows+=b;freq+=c
 if cmd=='hm_preview':
  dump('checks/cp_hm_preview.csv',rows);return
 dump('checks/cp_predictions.csv',records);dump('checkpoint_policy_replay.csv',rows);dump('checks/cp_switch.csv',freq)
if __name__=='__main__':main()


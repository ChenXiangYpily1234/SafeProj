"""Pair historical inputs by sample_id. Preserve source probabilities, masks and selected legacy comparisons.
No resampling, training, model inference, or synthetic Half predictions.
"""
from extract import *
from labels import ix
import gzip,shutil,sys,collections
def historical(d,b,m):
 # Independently exported probabilities, including the gate selected *by task*.
 checks=[];registry=[];raws=[]
 for task,keys in [('128/128',['S1','S2','P20','S2']),('512/512',['S3','S4','P21','P21']),('HM',['Raw10','SAIP10','R8_HM_ShrinkSAIP_050','SAIP10']),('EVADE',['Raw','SAIP','R8_EVADE_ShrinkSAIP_050','SAIP'])]:
  ds={'HM':HS,'EVADE':EV}.get(task,PB)
  for part in ['dev','test']:
   src=Path('motivation_experiments/results')/(task.replace('/','_')+'_'+part+'.csv.gz')
   with gzip.open(src,'rt',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
   fields=['task','dataset','split','sample_id','problem_id','ground_truth','teacher_model','student_model','seed']+[k+'_'+s for k in ('raw','full','half','gated') for s in ('student_probability','threshold','checkpoint')]
   dst=b/'historical'/src.name.removesuffix('.gz');dump(dst,rows,fields)
   for seed in SEEDS:
    rr=ix([v for v in rows if int(float(v['seed']))==seed],'sample_id')
    for col,tag in zip(['raw','full','half','gated'],keys):
     run=next(v for v in m if v['dataset']==ds and v['tag']==tag and int(v['seed'])==seed and not v['alias_of'])
     main=ix(jl(d/run[part+'_path']),'sample_id');assert set(main)==set(rr)
     assert all(int(float(x['ground_truth']))==main[k]['ground_truth'] for k,x in rr.items())
     groupkey=('problem_group' if part=='test' else 'problem_id') if ds==PB else 'sample_id'
     assert all(v['problem_id']==main[k][groupkey] for k,v in rr.items())
     delta=max(abs(float(x[col+'_student_probability'])-main[k]['probability']) for k,x in rr.items())
     td=max(abs(float(x[col+'_threshold'])-float(run['threshold'])) for x in rr.values())
     assert delta<1e-12 and td<1e-12,(task,tag,part,seed,delta,td)
     cps={x[col+'_checkpoint'] for x in rr.values()}
     assert len(cps)==1
     loc=Path(cps.pop());assert run['checkpoint'] in (absolute(loc),absolute(loc/'train'))
     checks.append(dict(task=task,seed=seed,split=part,role=col,run_id=run['run_id'],old_problem_id_matches=groupkey,n=len(rr),max_abs_probability_delta=delta,max_abs_threshold_delta=td,original_file=str(src),source_sha256=sha(src),packed_file=str(dst.relative_to(d)),status='VERIFIED'))
 dump(b/'historical_checks.csv',checks)
 # R6 cache key is specified by training/saip6/stats.py. Only retain the requested runs.
 blind=jl(F/'blind/inputs.jsonl')[:3400]
 _,grp=np.unique([' '.join(v['problem'].split()) for v in blind],return_inverse=True)
 y=np.array(js(F/'blind/labels.json')['pb'],'i')
 assert y.shape==(3400,) and len(np.unique(grp))==2842
 gfile=b/'historical/pb_cluster_order.csv'
 dump(gfile,[dict(position=i,sample_id=v['id'],group_int=int(grp[i])) for i,v in enumerate(blind)])
 for v in m:
  if v['dataset']!=PB or v['tag'] not in ('S1','S2','P20','S3','S4','P21','S9','S10'):continue
  root=d/v['packed_path'];z=raw(root/'dev.f32');q=raw(root/'test.f32',3400)
  key=digest(z.tobytes()+q.tobytes()+y.tobytes()+grp.tobytes())
  src=R6/f'boot/PB{key}.npy';dst=b/'historical/r6'/f"{v['name']}.npy"
  r=dict(run_id=v['run_id'],source=str(src),status='NOT_FOUND')
  if src.exists():
   a=np.load(src,allow_pickle=False);assert a.shape==(10001,14) and np.isfinite(a).all()
   assert np.max(abs(a[0,[0,12,13]]-[float(v['brier']),roc_auc_score(y,q),average_precision_score(y,q)]))<1e-12
   dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
   r.update(status='VERIFIED',source_sha256=sha(src),packed_file=str(dst.relative_to(d)),draws=10000,units=2842)
  registry.append(r)
 dump(b/'r6_draws.csv',registry)
 # Existing 512 risk decomposition input tensor. Check id, label, groups, S3 and S4, and teacher.
 src=R/'pb512_risk_decomposition';x=np.load(src/'frozen.npz',allow_pickle=False)
 ids=x['ids'];ref=ix(read(d/'labels/processbench_test.csv'),'sample_id');assert set(ref)==set(ids) and len(ids)==len(ref)
 assert all(x['y'][i]==int(ref[k]['ground_truth']) and x['groups'][i]==ref[k]['problem_group'] and x['G'][i]==int(ref[k]['n_steps']) for i,k in enumerate(ids))
 for name in ['Teacher512']+[f'S{j}_{s}' for j in (3,4) for s in SEEDS]:
  v=next(r for r in m if r['name']==name and r['dataset']==PB)
  byid=ix(jl(d/v['test_path']),'sample_id')
  if name=='Teacher512':assert np.array_equal(x['z'],[byid[k]['logit_margin'] for k in ids])
  else:assert np.max(abs(x['p'][:,int(v['seed'])-41,int(name[1])-3]-[byid[k]['probability'] for k in ids]))<1e-12
 with np.load(src/'bootstrap.npz',allow_pickle=False) as u:
  assert all(u[k].shape==(10000,4) and np.isfinite(u[k]).all() for k in ['raw','full','delta'])
 for s in ['frozen.npz','bootstrap.npz','seeds.csv','comparison.csv','summary.csv','targets.csv','losses.csv']:
  dst=b/'historical/pb512'/s;dst.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(src/s,dst)
 print('old verified',len(checks),collections.Counter(v['status'] for v in registry),flush=True)
def paired_tables(d,b,m):
 paths=[]
 def select(src,name,pred):
  data=[v for v in read(src) if pred(v)];assert data,src
  dst=b/'comparisons'/name;dump(dst,data)
  paths.append(dict(path=str(src),source_sha256=sha(src),packed_file=str(dst.relative_to(d)),rows=len(data),packed_sha256=sha(dst)))
 allowed={'Math':set('S1 S2 P20 S3 S4 P21 S9 S10 R7_ShrinkMix_512_512 R8_Math512_VetoRaw R8_Math512_R2Guard R8_Math512_ProductAND Teacher512 ZeroShot'.split())}
 for task,ds in [('HM',HS),('EVADE',EV)]:allowed[task]={v['tag'] for v in m if v['dataset'] in ([HS,HU] if ds==HS else [EV])}
 select(R5/'E28_pairs.csv','r5.csv',lambda v:v['schedule']=='formal' and v['contrast'] in ('S2-S1','S4-S3','S4-S9','S4-S10'))
 select(A/'tests.csv','r7.csv',lambda v:v['task']=='PB' and v['first'] in allowed['Math'] and v['second'] in allowed['Math'])
 select(B/'tests.csv','r8.csv',lambda v:v['task'] in allowed and v['split'] in ('test','unseen','PB') and v['method'] in allowed[v['task']] and v['baseline'] in allowed[v['task']])
 select(C/'holm.csv','r9.csv',lambda v:v['task'] in allowed and v['split'] in ('test','unseen','PB'))
 names={v['tag'] for v in m}
 def primary(s):
  return '__' in s and s.split('__')[0] in ('PB','R9','primaryEVADE','primaryHM','R8EV','R8HM') and s.split('__')[1] in names
 select(G/'core_paired_significance.csv','gate_audit.csv',lambda v:v['Setting'] in ('HM_seen','HM_unseen','PB512_512','PB128_128','EVADE') and primary(v['student_A']) and primary(v['student_B']))
 dump(b/'comparisons/sources.csv',paths)
def matrices(d,b,m):
 rows=[]
 for ds,name in [(PB,'ProcessBench'),(HS,'HM_seen'),(HU,'HM_unseen'),(EV,'EVADE')]:
  sel=[v for v in m if v['dataset']==ds and not v['alias_of']]
  for part in ('dev','test'):
   cols=[];z=[];prob=[];t=[];lab=None
   for v in sel:
    a=jl(d/v[part+'_path']);byid=ix(a,'sample_id')
    if lab is None:
     lab=a;ids=[x['sample_id'] for x in lab];y=np.array([x['ground_truth'] for x in lab],dtype='i1')
    assert set(ids)==set(byid) and all(byid[k]['ground_truth']==y[j] for j,k in enumerate(ids))
    z.append([byid[k]['logit_margin'] for k in ids]);prob.append([byid[k]['probability'] for k in ids]);cols.append(v['run_id']);t.append(float(v['threshold']))
   key='problem_id' if ds==PB else 'content_group'
   data=dict(sample_id=np.array(ids),ground_truth=y,group_id=np.array([x[key] for x in lab]),run_id=np.array(cols),seed=np.array([v['seed'] for v in sel]),threshold=np.array(t),logit_margin=np.array(z,dtype='<f4').T,probability=np.array(prob,dtype='<f8').T)
   assert np.array_equal(expit(data['logit_margin'].astype('f8')),data['probability'])
   if ds==PB and part=='test':
    for k in ('source','id','problem_group','label','final_answer_correct','hidden_error','overlap_prm_train'):data[k]=np.array([v[k] for v in lab])
   if ds==PB and part=='dev':data['first_error']=np.array([v['first_error'] for v in lab])
   dst=b/'inputs'/f'{name}_{part}.npz';dst.parent.mkdir(exist_ok=True,parents=True)
   np.savez_compressed(dst,**data)
   for j,v in enumerate(sel):
    rows.append(dict(dataset=ds,split=part,path=str(dst.relative_to(d)),column_index=j,run_id=v['run_id'],n=len(ids),groups=len(set(data['group_id'])),seed=v['seed'],method_key=v['method_key'],threshold=t[j],source_path=v[part+'_path']))
 dump(b/'inputs/columns.csv',rows)
if __name__=='__main__':
 d=Path(sys.argv[1]);b=d/'bootstrap';m=[r for r in read(d/'manifest.csv') if r['status']=='VERIFIED']
 historical(d,b,m);paired_tables(d,b,m);matrices(d,b,m)

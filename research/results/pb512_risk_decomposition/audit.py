from base import *
import itertools,importlib.metadata as meta,sys
assert os.environ['CUDA_VISIBLE_DEVICES']==''
files=[B/f for f in ['manifest.json','inputs.jsonl','labels.json']]+[M/'results/samples.csv.gz',M/'results/PB_teacher512.csv',M/'audit/sample_alignment.csv',R/'freeze.csv',O/'teacher.py',V/'dev_index.csv',Path('training/saip_risk.py'),R/'targets.py',R/'project.py',C/'c_cache.py',C/'workflow.py',C/'evaluator.py',C.parent/'phase0_audit.json']+[M/f'scripts/{a}.py' for a in ['audit_data','supplement','bootstrap_analysis']]+[Path(f'training/saip{i}/teacher.py') for i in [3,5]]
m=js(files[0]);assert sha(files[1])==m['sha'] and sha(files[2])==m['labels']
a=list(map(json.loads,itertools.islice(open(files[1]),3400)));y=np.array(js(files[2])['pb'],float)
ids=[v['id'] for v in a];G=[len(v['steps']) for v in a];groups=[digest(' '.join(v['problem'].split()).encode()) for v in a]
assert len(set(ids))==len(a)==len(y)==3400 and sum(G)==25697 and min(G)>0 and len(set(groups))==2842 and set(y)=={0,1} and y.sum()==1179
with gzip.open(files[3],'rt') as f:rows=[v for v in csv.DictReader(f) if (v['task'],v['dataset'],v['split'])==('512/512','ProcessBench','test')]
u={(v['sample_id'],int(v['seed'])):v for v in rows};assert len(u)==len(rows)==10200
print('table sha',sha(files[3]),len(u))
overall=sorted((O/'PB512').glob('overall*.json'));files+=overall
h=sorted([v for f in overall for v in js(f)],key=lambda v:v['i'])
assert len(h)==3400 and all(v['i']==i and v['j']==0 and v['cap']==512 for i,v in enumerate(h))
z=np.array([v['z'] for v in h]);q=expit(z/3)
te=[v for v in read(files[4]) if v['task']=='512/512'];t={v['sample_id']:v for v in te}
assert len(t)==len(te)==3400
freeze={v['name']:v for v in read(files[6])}
align=read(files[5]);p=np.empty((3400,3,2));ck={}
for s,k in enumerate([41,42,43]):
 for j,kind in enumerate(['raw','full']):
  name=f'S{3+j}_{k}';r=freeze[name];step=int(r['step'])
  assert step==(62 if j and k==41 else 124)
  folder=Path(r['folder']);f=R/f'PB/{name}.f32';files+=[f,folder/'adapter_model.safetensors']
  assert sha(files[-1])==r['adapter']
  assert any(v['task']=='512/512' and v['split']=='test' and float(v['seed'])==k and float(v['rho'])==j and v['checkpoint']==str(folder) and int(v['n'])==3400 and int(v['missing'])==0 for v in align)
  b=np.fromfile(f,'<f4').astype(float);assert b.shape==(3400,)
  ck[name]=str(folder)
  for i,id in enumerate(ids):
   v=u[id,k];assert v['teacher_model']=='Qwen3-8B' and v['student_model']=='Qwen3-4B' and v[kind+'_checkpoint']==str(folder)
   assert v['problem_id']==groups[i] and float(v['ground_truth'])==y[i] and int(v['num_steps'])==G[i] and v['teacher_local_logits']=='Missing'
   for x in [v,t[id]]:
    assert abs(float(x['teacher_holistic_logit'])-z[i])<1e-12 and abs(float(x['raw_target'])-q[i])<1e-12 and abs(float(x['teacher_holistic_probability'])-expit(z[i]))<1e-12
   p[i,s,j]=float(v[kind+'_student_probability'])
  assert np.max(abs(p[:,s,j]-expit(b)))<1e-12
loss=(p-y[:,None,None])**2
ref=[[.12886960,.13029555],[.11995807,.12905449],[.12030736,.12968908]]
assert np.max(abs(loss.mean(0)-ref))<1e-7 and abs(((q-y)**2).mean()-.09416625)<1e-7
delta=np.diff(loss.mean(1),axis=1);ci=np.quantile(boot(groups,delta),[.025,.975])
print('Brier',loss.mean(0),loss.mean((0,1)),((q-y)**2).mean(),delta.mean(),ci)
assert np.max(abs(np.r_[delta.mean(),ci]-[.00663470,.00339961,.00978655]))<1e-8
np.savez(D/'frozen.npz',ids=ids,groups=groups,G=G,z=z,y=y,p=p)
dev={};err=[]
for sub in ['pilot','new']:
 fs=list((V/sub).glob('*.json'));files+=fs+[V/(sub+'_targets.csv')]
 for f in fs:
  for v in js(f):
   if v['cap']==512:
    key=v['i'],v['j'];assert key not in dev;dev[key]=v
 for v in read(files[-1]):
  if v['cap']=='512':
   i=int(v['i']);out=project(dev[i,0]['z'],[dev[i,g]['z'] for g in range(1,1+int(read(V/'dev_index.csv')[i]['steps']))])
   err.append(abs(out-float(v['saip'])))
assert len(err)==500 and max(err)<1e-12
print('dev',len(dev),max(err))
write('audit.json',dict(inputs={str(f.resolve()):sha(f) for f in files},versions={a:meta.version(a) for a in ['numpy','scipy','torch','transformers','flash-attn']},python=sys.version,checkpoints=ck,student=loss.mean(0).tolist(),average=loss.mean((0,1)).tolist(),raw_target=float(((q-y)**2).mean()),delta=delta.mean(),ci=ci.tolist(),dev_max=max(err),n=len(y),steps=sum(G),positive=int(y.sum()),groups=len(set(groups)),table_sha_match=sha(files[3])=='cdca8370497e3c6b213c9edf4713978165170450734977ff5166d70f54d3a25c'))

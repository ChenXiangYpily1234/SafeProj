"""Merge complete, sealed generations only. No test labels used by workers."""
from base import *
import ast,collections,math
assert os.environ['CUDA_VISIBLE_DEVICES']==''
plan=js(D/'plan.json');tasks=js(D/'index.json');audit=js(D/'audit.json')
assert plan['config']==sha(D/'config.json') and plan['index']==sha(D/'index.json')
files=sorted((D/'shards').glob('*.json'))
assert len(files)==len(plan['parts'])
a=np.load(D/'frozen.npz');ids,groups,G,z,y,p=[a[k] for k in ('ids','groups','G','z','y','p')]
def csvout(name,head,rows):
 with (D/name).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(head);w.writerows(rows)
logits={};stop=collections.Counter();tokens=0;tm=0.;peak=0;by=collections.Counter();meta=[]
for j,f in enumerate(files):
 s=js(f);assert j==s['shard']
 tm+=s['seconds'];peak=max(peak,s['peak_MiB'])
 for v,k in zip(s['rows'],plan['parts'][j],strict=True):
  assert all(v[key]==val for key,val in tasks[k].items())
  i,g=v['i'],v['g'];x=v['z']
  assert v['config_sha256']==plan['config'] and v['sample_id']==ids[i] and v['G']==G[i] and g==v['j'] and 1<=g<=G[i]
  assert v['cap']==512 and 0<=v['tokens']<=512 and v['stop'] in ('think','eos','cap') and (v['stop']=='cap')==(v['tokens']==512)
  assert math.isfinite(x) and float(np.float32(x))==x and (i,g) not in logits
  logits[i,g]=x;tokens+=v['tokens'];stop[v['stop']]+=1;by[s['gpu']]+=1
 meta.append([f.name,sha(f),s['gpu'],s['uuid'],len(s['rows']),s['seconds'],s['peak_MiB']])
csvout('shard_manifest.csv',['file','sha256','gpu','uuid','steps','seconds','peak_MiB'],meta)
assert len(logits)==sum(G)==25697 and tokens<=13156864
L=[[logits[i,g] for g in range(1,n+1)] for i,n in enumerate(G)]
q=np.column_stack([expit(z/3),[project(v,l) for v,l in zip(z,L)]])
def archived(file,name):
 node=next(v for v in ast.parse(file.read_text()).body if getattr(v,'name',None)==name)
 exec(ast.unparse(node),globals())
archived(R/'project.py','solver')
b=np.full((len(z),max(G)),np.inf)
for i,l in enumerate(L):b[i,:len(l)]=l
err_proj=float(abs(q[:,1]-solver(z,b)()).max())
assert err_proj<1e-12 and np.all(q[:,1]<=q[:,0])
csvout('targets.csv',['i','sample_id','problem_id','G','z_Y','q_raw','q_full'],([i,ids[i],groups[i],G[i],z[i],*q[i]] for i in range(len(ids))))
e=q[:,None,:]-y[:,None,None];u=p-q[:,None,:]
loss=np.stack([np.broadcast_to(e**2,p.shape),u*u,2*e*u,(p-y[:,None,None])**2],axis=-1)
cols=['target','imitation','cross','student']
def delta(x):return x[...,1,:]-x[...,0,:]
def err(x):return float(abs(x[...,:3].sum(-1)-x[...,3]).max())
methods=['S3','S4'];seeds=[41,42,43]
csvout('losses.csv',['i','sample_id','seed','method','p','q',*cols],([i,ids[i],seed,name,p[i,k,m],q[i,m],*loss[i,k,m]] for i in range(3400) for k,seed in enumerate(seeds) for m,name in enumerate(methods)))
X=loss.mean(1);means=X.mean(0);per=loss.mean(0);d=delta(means)
seedrows=[]
for k,v in zip([*seeds,'mean'],[*per,means]):
 for name,row in zip([*methods,'Full-Raw'],[*v,delta(v)]):seedrows.append([k,name,*row])
csvout('seeds.csv',['seed','method',*cols],seedrows)
samples=boot(groups,X.reshape(3400,8)).reshape(-1,2,4)
archived(M/'scripts/bootstrap_analysis.py','weights')
W=weights(y,groups,True)[1:].astype(float)
ref=W@delta(X)/W.sum(1)[:,None]
err_boot=float(abs(ref-delta(samples)).max());assert err_boot<1e-12
ci=np.quantile(delta(samples),[.025,.975],axis=0)
assert np.max(abs(np.r_[d[3],ci[:,3]]-[.00663470,.00339961,.00978655]))<1e-8
errors={name:max(err(x),err(delta(x))) for name,x in [('answer_seed',loss),('answer',X),('mean',means),('seed',per),('bootstrap',samples)]}
assert max(errors.values())<1e-12
csvout('summary.csv',['term','Raw','Full','delta','lo95','hi95'],zip(cols,*means,d,*ci))
np.savez_compressed(D/'bootstrap.npz',raw=samples[:,0],full=samples[:,1],delta=delta(samples),terms=cols)
devfile=M/'results/residual_decomposition.csv'
devrow=next(v for v in read(devfile) if (v['task'],v['split'],v['group'],v['method'],v['seed'])==('512/512','dev','all','full','mean'))
dev=np.array([float(devrow['delta_'+c]) for c in cols])
csvout('comparison.csv',['dataset',*['delta_'+k for k in cols]],[['PRM800K Dev',*dev],['ProcessBench Test',*d]])
alloc=list(map(json.loads,open(D/'gpu_hours.jsonl')))
zz=np.array(list(logits.values()))
info=dict(n=3400,questions=2842,generated=len(logits),reused_local=0,tokens=tokens,stop=dict(stop),gpu_steps=dict(by),peak_MiB=peak,gpu_hours=sum(v['seconds'] for v in alloc)/3600,shard_hours=tm/3600,wall_seconds=max(v['started']+v['seconds'] for v in alloc)-min(v['started'] for v in alloc),failures=sum(v['rc']!=0 for v in alloc),solver_max=err_proj,bootstrap_max=err_boot,identity=errors,unique_rate=len(np.unique(zz))/len(zz),grid_hits=int(sum(zz*4==np.round(zz*4))),dev_sha=sha(devfile),same_direction=bool(d[0]<0 and d[1]<0 and d[2]>-sum(d[:2]) and d[3]>0))
write('validation.json',info)
print((D/'summary.csv').read_text(),info)

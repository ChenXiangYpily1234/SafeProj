from blindstats import measure,keys,qa,sha
from cpu import *
D=D/'llama_family';new=read(D/'math_models.json');y=np.array(read(B/'labels.json')['pb'],int)
bucket=np.digitize([len(x['steps']) for x in lines(B/'inputs.jsonl')[:3400]],[6,11])
V=np.ones((2001,3400),dtype=np.int32);rng=np.random.default_rng(42)
for k in (0,1):
 n=(y==k).sum();V[1:,y==k]=rng.multinomial(n,np.full(n,1/n),2000)
rec=[];groups={};names=keys[:8]+keys[9:12]
for method in read(D/'math/preregister.json')['methods']:
 res=[]
 for seed in (41,42,43):
  name=f'KD_{method}_{seed}';folder=D/'blind'/name;t=new[name]['threshold']
  assert sha(folder/'scores.f32')==read(folder/'metrics.json')['sha']
  z=np.fromfile(folder/'scores.f32','f').astype(float);assert len(z)==3400
  a=measure(z,t,y,bucket,V);res.append(a)
  rec.append(dict(method=method,seed=seed,threshold=t,step=new[name]['step'],**dict(zip(names,a[0])),**qa(z)))
 groups[method]=np.mean(res,0)
pairs=[('SAIP_Unnorm',m) for m in groups if m!='SAIP_Unnorm']
df=pd.DataFrame(rec);df.to_csv(D/'scores.csv',index=False);pd.DataFrame(tests(groups,pairs,names)).to_csv(D/'tests.csv',index=False)
g=df.groupby('method')[list(names)].agg(['mean','std']);g.columns=['_'.join(c) for c in g.columns];g.to_csv(D/'main.csv')

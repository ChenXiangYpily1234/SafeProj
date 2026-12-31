import sys
sys.path.insert(0,'training/saip3')
from compute import *
out=Path('results/saip_round5');base.O=out
db={(r['i'],r['j'],r['cap'],0):r for f in (out/'kd').glob('*.json') for r in json.loads(f.read_text())}
data=list(map(json.loads,open('results/math_prm800k_seed42/data/train.jsonl')))
ix=np.arange(len(data))
assert len(ix)==7956 and not set(group)&{data[i]['group'] for i in ix}
assert len(db)==2*sum(1+len(r['steps']) for r in data)
def get(cap):
 return np.array([db[i,0,cap,0]['z'] for i in ix]),[np.array([db[i,j+1,cap,0]['z'] for j in range(len(data[i]['steps']))]) for i in ix]
a,b=get(128);c,d=get(512)
select=[np.unique(np.linspace(0,len(v)-1,3).round().astype(int)) for v in d]
s=[v[j] for v,j in zip(d,select)]
p=np.column_stack([*project(a,b)[:2],*project(c,d)[:2],project(a,d)[1],project(c,s)[1],project(c,[v[-3:] for v in d])[1],project(c,b)[1],expit(np.array([min(v) for v in d])/3),project(c,d)[4]])
assert p.shape==(7956,10) and np.isfinite(p).all()
save('E28_targets',[dict(i=i,id=data[i]['id'],**{f'S{k+1}':u for k,u in enumerate(v)}) for i,v in zip(ix,p)])
costs=[]
for k,(h,r) in enumerate([(128,0),(128,128),(512,0),(512,512),(128,512),(512,512),(512,512),(512,128),(512,512),(512,512)],1):
 def indices(i):
    if not r:return []
    if k==6:return select[i]+1
    return range(max(1,len(d[i])-2) if k==7 else 1,len(d[i])+1)
 cost=np.array([cost_of(db,i,0,h)+sum(cost_of(db,i,j,r) for j in indices(i)) for i in ix])
 costs.append(dict(method=f'S{k}',H=h,R=r,**cost_metrics(cost)))
save('E31_cost',costs)

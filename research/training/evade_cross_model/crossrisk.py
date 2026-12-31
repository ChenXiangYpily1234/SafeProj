from three import *
assert os.environ['CUDA_VISIBLE_DEVICES']==''
from scipy.special import expit
from ast import parse,unparse
node=next(n for n in parse(Path('training/evade_pc_opcd_fixed/pc_objectives.py').read_text()).body if getattr(n,'name',None)=='witness_or_logits')
exec(unparse(node))
pair,stage=sys.argv[1:3];R=Path('results/evade_cross_model')/pair
if stage=='mass':
 data=[read(R/'mass'/f'{i}.json') for i in range(8)]
 for w in ('Yes','是'):assert all(r[w]['ids']==data[0][w]['ids'] for r in data)
 means={w:[float(np.mean(np.concatenate([r[w]["mass"] for r in data[i:i+4]]))) for i in (0,4)] for w in ('Yes','是')}
 pos=max(means,key=lambda w:min(means[w]))
 if min(means[pos])<.95:
  save(R/'gate.json',dict(passed=False,reason='candidate mass below .95',means=means));sys.exit()
 result=dict(words=['No','Yes'] if pos=='Yes' else ['否','是'],ids=data[0][pos]['ids'],teacher_student_mean_mass=means)
 save(R/'choices.json',result);print(result);sys.exit()
def stats(z):
 return dict(n=z.size,unique=len(np.unique(z)),unique_rate=len(np.unique(z))/z.size,grid_hits=int(np.sum(z*4==np.rint(z*4))))
d=R/('cache_'+stage)
records=[r for i in range(8) for r in lines(d/f'{i}.jsonl')]
data=read(Path('../datasets/evade-bench')/('dev_seen.json' if stage=='dev' else 'train.json'))
ids=[r['id'] for r in data];raw={r['id']:r['z'] for r in records}
assert len(records)==len(raw)==len(ids) and raw.keys()==set(ids)
z=np.array([raw[i] for i in ids]);assert z.shape==(len(ids),25) and np.isfinite(z).all()
audit=dict(all=stats(z),overall=stats(z[:,0]),rules=stats(z[:,1:]),per_column=[stats(t) for t in z.T],gpu_h=sum(read(d/f'time{i}.json')['seconds'] for i in range(8))/3600)
s=-np.logaddexp(0,z[:,1:]).sum(1)
targets={'Raw':z[:,0]/4,'Max':z[:,1:].max(1)/4,'Noisy':(np.log(-np.expm1(s))-s)/4,'Product':-np.logaddexp(0,-z[:,1:]/4).sum(1)}
targets.update({k:witness_or_logits(z,v)[:,0]/4 for k,v in [('W50',.5),('W75',.75),('W85',.85)]})
p={k:expit(t) if k!='Product' else np.exp(t) for k,t in targets.items()}
audit['targets']={k:stats(t) for k,t in targets.items()}
save(d/'quality.json',audit)
passed=audit['all']['grid_hits']/z.size<.0001 and all(c['unique_rate']>=.99 for c in audit['per_column'])
if stage=='train':
 assert passed
 sel=read(R/'gate.json')['selected']
 assert audit['targets'][sel]['unique_rate']>=.99
 save(R/'train_targets.json',{i:[float(p[k][j]) for k in ['Raw','Noisy','Product',sel]] for j,i in enumerate(ids)});sys.exit()
y=np.array([r['label'] for r in data]);tab={k:binary_metrics(y,t) for k,t in p.items()}
default='W75'
a='auroc';l='recall_at_5pct_fpr';u='recall_at_10pct_fpr'
ok=[k for k in ['W50','W85'] if tab[k][a]-tab[default][a]>=.005 and all(tab[k][j]>=tab[default][j] for j in [l,u])]
sel=max(ok+[default],key=lambda k:tab[k][a])
counts=np.zeros((2001,len(y)),int);counts[0]=1;rng=np.random.default_rng(42)
for j in (0,1):
 ix=np.flatnonzero(y==j);np.add.at(counts[1:],(np.arange(2000)[:,None],rng.choice(ix,(2000,len(ix)))),1)
delta=bootstrap_scores(y,p[sel],.5,counts)-bootstrap_scores(y,p['Raw'],.5,counts)
ci={KEYS[j]:[float(delta[0,j]),*np.quantile(delta[1:,j],[.025,.975]).tolist()] for j in (0,4,5)}
v=tab[sel];raw=tab['Raw'];noisy=tab['Noisy']
checks=dict(precision=passed,ranking=v[a]-raw[a]>=.002 and v['ap']>raw['ap'],tail=any(ci[j][0]>=.02 and ci[k][2]>=0 for j,k in [(l,u),(u,l)]),noisy=sum(v[j]>noisy[j] for j in (a,l,u))>=2 or (v[a]>=noisy[a]-.005 and any(v[j]-noisy[j]>=.02 for j in (l,u))))
save(R/'gate.json',dict(passed=all(checks.values()),checks=checks,selected=sel,default=default,ci=ci,metrics=tab))
print(checks,sel,ci)

from freeze8 import *
sys.path.insert(0,'results/acl_arr_rebuttal_exp')
from matrix import matrix
from concurrent.futures import ThreadPoolExecutor
A=Path('results/acl_arr_rebuttal_exp/supplement')
R=Path(__file__).parent
out=R/'history';out.mkdir(exist_ok=True)
def load(d,sp,gold):
 f=d/(sp+'_predictions.jsonl')
 fs=[f] if f.exists() else [d/f'{sp}_{i}.jsonl' for i in range(8)]
 rows=[r for f in fs for r in map(json.loads,open(f))]
 ix={r.get('image_id',r.get('id')):r for r in rows}
 assert len(ix)==len(gold)==len(rows) and all(ix[r['id']].get('label',r['label'])==r['label'] for r in gold),d
 z=np.array([ix[r['id']].get('logit_fp32',ix[r['id']].get('z')) for r in gold])
 assert np.isfinite(z).all() and np.array_equal(z,z.astype('f')),d
 return z
def gold(ds,sp):return js(A/'hm1593.json' if sp=='unseen' else Path('../datasets','hateful_memes' if ds=='HM' else 'evade-bench',sp+'_seen.json'))
def one(job):
 ds,k,v=job;hm=ds=='HM';t=Path(v['path']);d=Path(v['adapter']) if hm and v.get('adapter') else t.parent/'dev' if hm else t
 dev=gold(ds,'dev');z=load(d,'dev',dev);y=np.array([r['label'] for r in dev])
 par=freeze(y,z)
 a=dict(dev=z,test=load(t,'test',gold(ds,'test')))
 if hm:a['unseen']=load(A/'hm1593'/('KD_'+k),'test',gold(ds,'unseen'))
 np.savez(out/(ds+'_'+k+'.npz'),**a)
 return dict(task=ds,name=k,source=str(d),test_path=str(t),old_threshold=v['threshold'],**par)
if __name__=='__main__':
 jobs=[(ds,k,v) for ds in ['HM','EVADE'] for k,v in matrix(ds,'KD')[0].items() if not k.startswith('Hard')]
 with ThreadPoolExecutor(6) as pool:dump('vision_history',list(pool.map(one,jobs)))

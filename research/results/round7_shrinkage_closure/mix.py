from pathlib import Path
import numpy as np,json,csv
from scipy.special import expit
from concurrent.futures import ThreadPoolExecutor
O=Path('results/saip_round6')
P=Path('results/saip_round5')
def data(folder):
 with ThreadPoolExecutor(12) as pool:
    db={(r['i'],r['j'],r['cap']):r for rows in pool.map(lambda p:json.loads(p.read_text()),sorted(folder.glob('*.json'))) for r in rows}
 return db
def targets(stage,ids,d):
 assert all(len(v)==len(ids)==7956 and np.isfinite(v).all() for v in d.values())
 with (O/f'targets_{stage}.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['i','id',*d]);w.writerows(zip(range(len(ids)),ids,*d.values()))
def read_train(folder):
 db=data(folder);rows=list(map(json.loads,open('results/math_prm800k_seed42/data/train.jsonl')))
 assert len(rows)==7956
 n=np.array([len(r['steps']) for r in rows]);assert min(n)>0
 def get(cap):
    z=np.array([db[i,0,cap]['z'] for i in range(len(rows))])
    b=np.array([[db[i,j+1,cap]['z'] if j<m else np.inf for j in range(maxn)] for i,m in enumerate(n)])
    return z,b
 maxn=max(n)
 return [r['id'] for r in rows],dict(enumerate(map(get,[128,512])))
def mix(z,b):return expit((.25*z+.75*np.minimum(z,b.min(1)))/3)
if __name__=='__main__':
 ids,d=read_train(P/'kd')
 old=list(csv.DictReader(open(P/'E28_targets.csv')))
 assert [r['id'] for r in old]==ids
 q=mix(*d[1]);diff=max(abs(q-[float(r['S10']) for r in old]))
 print('S10 max error',diff,flush=True);assert diff<1e-12
 targets('B',ids,{f'QM{i}{j}':mix(d[i][0],d[j][1]) for i,j in [(0,0),(0,1),(1,0)]})

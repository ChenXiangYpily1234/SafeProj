from pathlib import Path
import os,json,sys
assert os.environ['CUDA_VISIBLE_DEVICES']==''
s=Path('scripts/r10_phase1_zero_gpu_audit.py').read_text().split('\nrun()')[0]
exec(s.replace("save('gates',gates)","save('math_dev_replay',gates)"))
assert (out/'preregistration.json').is_file()
db={}
for folder in ['pilot','new']:db.update(data(Path('results/saip_round3')/folder))
rows=read('results/saip_round3/dev_index.csv')
y=np.array([int(r['label']) for r in rows]);W=weights(y,[r['group'] for r in rows])
n=[int(r['steps']) for r in rows]
z=np.array([db[i,0,1024]['z'] for i in range(500)])
b=np.array([[db[i,j+1,512]['z'] if j<m else np.inf for j in range(max(n))] for i,m in enumerate(n)])
assert np.isfinite(z).all() and np.array_equal(z,z.astype('f')) and len(z)==500
audit.clear()
quality('H1024','overall','dev',z);quality('L512','steps','dev',b[np.isfinite(b)])
save('math_dev_quality',audit)
p=expit(z/3);q=solver(z,b)();m=mix(z,b)
check('H1024/L512 replay','SAIP',y,p,q,W);check('H1024/L512 replay','Mix',y,p,m,W)
pd.DataFrame(dict(id=[r['id'] for r in rows],label=y,z=z,Raw=p,FullSAIP=q,FullMix=m)).to_csv(out/'math_dev_replay_targets.csv',index=False)

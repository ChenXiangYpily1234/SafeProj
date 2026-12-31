"""Final remaining continuous PB control, never selected by Test outcomes."""
from continuity_coverage_lock import bind,fp,base
from targets import *
from datetime import datetime,timezone
from math_select import lock
k='PB128_512';name='CT'+k
folder=base/'transfer_pb'
def verify():
 bind()
 man=read(folder/'manifest.json')
 assert digest(folder/'manifest.json')==(folder/'sha256.txt').read_text().strip()
 for p,h in man['hashes'].items():assert digest(p)==h,p
 assert digest(folder/'targets_paired.csv')==man['target_hash'] and digest(folder/'planned.csv')==man['plan_hash']
def prep():
 bind()
 if (folder/'manifest.json').exists():verify();return
 a,b,ids,old,pairs=train(k);assert ids==readids('PB','train')
 r=next(r for r in table(D/'continuous_transfer.csv') if r['setting']==k)
 assert float(r['direct_rho'])==float(r['prox_rho'])==1
 rho=float(r['teacher_tail_rho']);assert 0<rho<1
 q=a+rho*(b-a)
 assert vhash(q,'<f4') not in {x['target_vector_hash'] for x in table(D/'checks/observation_training_identity.csv')}
 assert vhash(q,'<f4') not in {x['target_f32'] for x in table(D/'checks/continuous_targets.csv')}
 ref=table(base/'pb/planned.csv');rows=[]
 for seed in SEEDS:
  x=next(v for v in ref if int(v['seed'])==seed and v['policy']=='teacher_tail')
  x.update(experiment='Continuous transfer',setting=k,H=128,L=512,method=name,policy='teacher_tail',rho=rho,train_ids=ihash(ids),train_cache=tag_hash(pairs),target_f64=vhash(q),target_f32=vhash(q,'<f4'),source=rel(folder/f'formal/KD_{name}_{seed}/full'))
  assert x['train_order']==read(R5/f'formal/KD_S1_{seed}/full/summary.json')['order']
  rows.append(x)
 dump(folder/'targets_paired.csv',[dict(i=i,id=key,**{name:q[i]}) for i,key in enumerate(ids)])
 assert np.array_equal(q,column(folder/'targets_paired.csv',name,ids))
 dump(folder/'planned.csv',rows)
 refs=[fp,base/'pb/planned.csv',D/'continuous_transfer.csv',D/'code/train_math.py',D/'code/train_transfer_math.py',Path('training/saip6/kd.py'),Path(__file__)]
 dumpjson(folder/'manifest.json',dict(utc=datetime.now(timezone.utc).isoformat(),hashes={rel(f):digest(f) for f in refs},target_hash=digest(folder/'targets_paired.csv'),plan_hash=digest(folder/'planned.csv')))
 text(folder/'sha256.txt',digest(folder/'manifest.json')+'\n')
 verify();print(k,rho,name,'three students')
if __name__=='__main__':
 if sys.argv[1:]==['plan']:prep()
 elif sys.argv[1:]==['select']:verify();lock('transfer_pb',table(folder/'planned.csv'))
 elif sys.argv[1:]==['results']:
  from math_results import scored
  verify();scored(['transfer_pb'],'transfer_pb')
 else:raise ValueError(sys.argv)

"""Reproduce R10's historical gate rule and compare the manuscript rule on identical draws.
Even when the observed decisions agree, gate implementations and release criteria differ.
"""
from gates import *
from bootstrap import weights
import ast
def get_weights(ds):
 y=yget(ds,'dev');g=[r['group'] for r in gold('PB','dev')] if ds=='PB' else None
 src=R8/'analysis8.py';fn=next(e for e in ast.parse(src.read_text()).body if getattr(e,'name','')=='weights')
 ns={'np':np}
 exec(compile(ast.Module(body=[fn],type_ignores=[]),str(src),'exec'),ns)
 w=ns['weights'](y,g)
 assert np.all(w[0]==1) and w.shape==(10001,500)
 return w[1:].astype(float)
def main():
 checkref()
 archive=R10/'gates.csv';pre=read(R10/'preregistration.json')
 assert pre['data']['rule'].endswith('z=mean((y-q0)*(q1-q0))/D')
 rows=[];urows=[];data=table(archive)
 lock=read(R10/'math_gate.lock.json')
 assert lock['released']==False
 assert digest('scripts/r10_phase1_zero_gpu_audit.py')==digest(R10/'scripts/r10_phase1_zero_gpu_audit.py')
 weights0={ds:get_weights(ds) for ds in ['HM','EVADE','PB']}
 for x in data+lock['rows']:
  k=x['task'];mix=x['method']=='Mix'
  if '/' in k:k='PB1024_512' if k=='H1024/L512' else 'PB'+k.replace('/','_')
  cfg=SET[k];ds=cfg.ds;w=weights0[ds];a,b,y=dev(k)[:3]
  if mix:
   if ds=='PB':
    z,s=mathq('R10_H1024' if k=='PB1024_512' else 'R3_Qwen',cfg.H,cfg.L)[2:4]
    b=expit((.25*z+.75*np.minimum(z,s.min(1)))/3)
   else:
    z,s=vload(k,'dev')[:2]
    b=expit(((.15*z+.85*s[:,0]) if ds=='HM' else (.25*z+.75*s.max(1)))/4)
  u=b-a;den=w@(u*u)
  gamma=np.divide(w@((y-a)*u),den,out=np.full(len(w),-np.inf),where=den>0)
  plain=np.select([gamma<.25,gamma<.75],[0,.5],1.)
  prox=np.select([gamma<.625,gamma<.875],[0,.5],1.)
  res=scalar(a,b,y)
  olderr=max(abs(float(x[old])-res[new]) for old,new in [('R0','R0'),('Rhalf','Rhalf'),('R1','R1'),('D','D'),('z','gamma'),('gate','A')])
  assert olderr<1e-12,(k,x['method'],olderr)
  rr=dict(setting=k,model=x['method'],source=rel(archive) if x['task']!='H1024/L512' else str(R10/'math_gate.lock.json'),sampling='legacy problem order' if ds=='PB' else 'legacy label strata, no groups',n=500,draws=len(w),input_weights_hash=vhash(w,'<u2'),max_error=olderr,gamma=res['gamma'],historical_rule='Q(gamma), .25/.75, higher on tie',historical_choice=res['A'],prox_choice=res['C'],disagreement=np.mean(plain!=prox))
  for j,t in enumerate(['raw','half','full']):
   p=float(x['P_'+t])
   rr['original_'+t]=p;rr['direct_'+t]=np.mean(plain==j/2);rr['prox_'+t]=np.mean(prox==j/2)
   assert rr['direct_'+t]==p,(k,t,p,rr['direct_'+t])
  rows.append(rr)
 dump('checks/r10_gate_replay.csv',rows)
 old=mathq('R3_Qwen',1024,512);new=mathq('R10_H1024',1024,512)
 y=yget('PB','dev')
 d=abs(old[0]-new[0])
 comp=table(R10/'math_comparison.csv')[0]
 assert abs(float(comp['Raw_prob_MAE'])-d.mean())<1e-13
 for key,x,source,profile in [('old',old,'R3_Qwen_1024_512','candidate_stability.csv'),('prospective',new,'PB1024_512','dev_stability.csv')]:
  r=next(t for t in table(D/profile) if t['setting']==source and t['fraction']=='1.0')
  a,b,z,steps,files=x
  assert np.array_equal(steps,old[3])
  urows.append(dict(scope=key,source=source,version_hash=tag_hash(files),n=len(a),n_questions=197,q0=vhash(a),q1=vhash(b),H=1024,L=512,same_step_scores=np.array_equal(steps,new[3]),q0_discrepancies=int((d!=0).sum()),q0_MAE=d.mean(),q0_max=d.max(),q0_cross5=int(np.sum((old[0]>=.5)!=(new[0]>=.5))),R0=meanrisk(a,y),R1=meanrisk(b,y),gamma=r['full_gamma'],Direct=r['full_direct'],Prox=r['full_prox'],direct_half=r['direct_half'],prox_half=r['prox_half'],gamma_rule=.30<float(r['full_gamma'])<.70,legacy_p_rule=float(r['direct_half'])>=.75,release=False if key=='prospective' else N,train='NOT_RUN' if key=='prospective' else 'no matched train cache found',scope_note='old separately tracked. No substitution for the prospective experiment.'))
 dump('checks/pb1024_release.csv',urows)
 print('historical',len(rows),'SAIP',sum(x['model']=='SAIP' for x in rows),'exact archived direct frequencies')
 for q in urows:print(*[q[f] for f in ['source','gamma','Direct','Prox','direct_half','prox_half','q0_MAE','q0_cross5']])
if __name__=='__main__':main()

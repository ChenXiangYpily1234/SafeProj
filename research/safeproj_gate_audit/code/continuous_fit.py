"""Dev only, closed convex one-dimensional gate fits. Uses no Test labels or student Test scores."""
from continuous_lock import CASES,OPTIONS,binding,base,lock
from cp_reselect import loadstep
from samples import studentfile,zget
from targets import *
from bootstrap import weights,B
from scipy.optimize import minimize_scalar
from datetime import datetime,timezone
TOP=B//20
assert B==10000 and TOP==500
def setting(v):
 return {'HM_seen_rescored':'HM_Qwen3','EVADE':'EVADE_Qwen3'}.get(v,v)
def endpoints(v):
 if v=='HM_seen_rescored':return ['HMrescored__Raw10','HMrescored__SAIP10']
 if v=='EVADE':return ['primaryEVADE__Raw','primaryEVADE__SAIP']
 return ['PB__'+PBMAP[v][i] for i in (0,2)]
def reference(v,sd,t):
 k=setting(v);ds=SET[k].ds;uid=endpoints(v)[t]+'_'+str(sd)
 if ds=='EVADE':
  z=zget(uid,'dev');p=rel(D/studentfile(uid))+'#dev';step=58
  r=next(r for r in table(D/'checks/observation_training_identity.csv') if r['uid']==uid)
  assert r['training_steps']=='58' and r['K']=='0'
  folder=r['checkpoint_path']
 else:
  step=248 if ds=='PB' else 3
  r=next(r for r in table(D/f'checks/cp_{ds}_plan.csv') if r['uid']==uid and int(r['step'])==step)
  folder=r['folder'];z=loadstep(ds,Path(folder));assert r['train_dev']==vhash(z,'<f4')
  p=folder
 assert len(z)==500 and np.isfinite(z).all()
 return expit(z),dict(view=v,setting=k,uid=uid,seed=sd,tier=t,step_or_epoch=step,checkpoint=folder,dev_logits=p,dev_logit_f32=vhash(z,'<f4'),dev_logit_f64=vhash(z),dev_order=ihash(readids(ds,'dev')),dev_y=vhash(yget(ds,'dev'),'u1'))
def terms(a,b,y):
 u=b-a
 return np.stack(((y-a)*u,u*u),axis=-1)
def tail(co,r,side=1):
 c,d=co.T;v=d*r-2*c
 # For every positive r rank excess divided by r. At zero this takes its right limit.
 # Ties at positive r: right (left) keeps the largest (smallest) slopes.
 ind=np.lexsort((side*d,v))[-TOP:]
 return float(np.mean(v[ind])),float(np.mean((2*r*d[ind]-2*c[ind])))
def objective(co,r):
 x=co[:,1]*r*r-2*co[:,0]*r
 return float(np.partition(x,len(x)-TOP)[-TOP:].mean())
def bisect(top,go_right):
 lo=0.;hi=float(top)
 for _ in range(120):
  r=lo+(hi-lo)/2
  if r==hi or r==lo:break
  if go_right(r):lo=r
  else:hi=r
 return lo,hi
def feasible(co,q):
 c,d=q
 if d==0 or c<=0:return 0.,0.
 r=min(1.,float(2*c/d))
 if tail(co,r)[0]<=0:return r,r
 if tail(co,0)[0]>=0:return 0.,r
 return bisect(r,lambda x:tail(co,x)[0]<=0)[0],r
def optimum(co,cap):
 if cap==0 or tail(co,0)[1]>=0:return 0.
 if tail(co,cap)[1]<0:return float(cap)
 a,b=bisect(cap,lambda x:tail(co,x)[1]<0)
 return b
def check(co,r,cap):
 assert 0<=r<=cap
 err=abs(objective(co,r)-r*tail(co,r)[0]);assert err<2e-15
 # Independent objective implementation and bounded optimizer, including both endpoints.
 trial=minimize_scalar(lambda x:objective(co,x),bounds=(0.,cap),method='bounded',options={'xatol':1e-14}) if cap>0 else None
 y=0. if trial is None else min(0.,trial.fun,objective(co,cap))
 assert trial is None or trial.success
 assert objective(co,r)<=y+2e-14
 a=tail(co,max(0.,r-1e-12),-1)[1];b=tail(co,min(cap,r+1e-12))[1]
 if r>0:assert a<2e-12
 if r<cap:assert b>-2e-12
 return dict(guard_lower_derivative=a,guard_upper_derivative=b,independent_min_F=y,objective_minus_numerical_min=objective(co,r)-y)
def fit(v,grams,resample,anchor_records):
 k=setting(v);s=SET[k];ds=s.ds
 a,b,y,ids=dev(k)[:4];meta=grams[k]
 assert ids==readids(ds,'dev') and np.array_equal(y,yget(ds,'dev'))
 assert vhash(a)==meta['q0_sha256'] and vhash(b)==meta['q1_sha256']
 ref=[]
 for sd in SEEDS:
  z=[]
  for j in range(2):
   p,row=reference(v,sd,j);anchor_records.append(row);z.append(p)
  ref.append(terms(*z,y))
 w=weights(ds,'dev');md=resample[k]
 assert md['weight_sha256']==vhash(w,'<u2')
 x=terms(a,b,y);z=np.mean(ref,axis=0)
 X,Z=[w@src/w.sum(1,keepdims=True) for src in (x,z)]
 with np.load(D/md['distribution']) as old:
  assert np.max(np.abs(X[:,1]-old['D']))<2e-14
  assert np.max(np.abs(X[:,1]-2*X[:,0]-(old['R1']-old['R0'])))<2e-14
 for i in (0,42,B-1):
  ix=np.repeat(np.arange(len(y)),w[i].astype(int))
  for src,co in [(x,X),(z,Z)]:assert np.max(np.abs(src[ix].mean(0)-co[i]))<1e-14
 c,d=x.mean(0);h,j=z.mean(0)
 assert abs(d-float(meta['D']))<1e-14
 cap,riskcap=feasible(X,(c,d))
 vals=[float(meta['r_plain']),float(meta['r_prox']),optimum(X,cap),optimum(Z,cap)]
 f='draws/continuous/'+k+'.npz'
 np.savez_compressed(out(f),teacher=X,student=Z,columns=['C','D'],seeds=SEEDS)
 rows=[]
 for name,r in zip(OPTIONS,vals):
  coeff=Z if name=='student_tail' else X
  checks=check(coeff,r,cap) if name.endswith('_tail') else {}
  info=dict(view=v,setting=k,dataset=ds,method=name,rho=r,raw_teacher_cap=riskcap,robust_teacher_cap=cap,teacher_C=c,teacher_D=d,student_C=h,student_D=j,affine_optimum=np.clip(h/j,0,1) if j!=0 else 0.,seed_group='41/42/43',draws=B,tail_draws=TOP,weight_sha=md['weight_sha256'],terms=f,selection='frozen additional procedure' if name.endswith('_tail') else 'unmodified baseline',**checks)
  for prefix,co,(cc,dd) in [('teacher',X,(c,d)),('affine',Z,(h,j))]:
   excess=r*(co[:,1]*r-2*co[:,0]);obj=objective(co,r)
   info.update({prefix+'_full_excess':r*(r*dd-2*cc),prefix+'_tail_excess':obj,prefix+'_harm_freq':float((excess>0).mean()),prefix+'_draw_mean':float(excess.mean())})
   if name.endswith('_tail') and (prefix=='teacher' or name=='student_tail'):
    assert obj<=2e-15 and (excess>0).sum()<=TOP
  if name.endswith('_tail'):assert info['teacher_full_excess']<=2e-15 and r<=cap
  assert abs(meanrisk(a+r*(b-a),y)-meanrisk(a,y)-info['teacher_full_excess'])<1e-13
  rows.append(info)
 print(k,vals,'cap',cap,flush=True)
 return rows
def main():
 ts,hs=binding()
 grams={r['setting']:r for r in table(D/'gate_audit.csv')}
 resample={r['setting']:r for r in table(D/'dev_stability.csv') if r['design']=='group' and float(r['fraction'])==1}
 refs=[];rows=[]
 for v in CASES:rows+=fit(v,grams,resample,refs)
 dump('continuous_weights.csv',rows);dump('checks/continuous_reference.csv',refs)
 path=base/'weights_lock.json'
 payload=dict(registration=hs,weights=digest(out('continuous_weights.csv')),references=digest(out('checks/continuous_reference.csv')),fit=digest(__file__),source='Dev only, no outcome-dependent choices')
 if not path.exists():dumpjson(path,dict(utc=datetime.now(timezone.utc).isoformat(),**payload))
 obj=read(path);obj.pop('utc');assert obj==payload
 print('locked',digest(path))
if __name__=='__main__':main()

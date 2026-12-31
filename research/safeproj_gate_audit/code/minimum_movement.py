"""A second characterization of the already locked continuous gate.
Same inputs and decisions. No scoring, student selection or hyperparameter search.
"""
from reporting import *
from stability import sets,cachefile,Q,FRACTIONS
from continuous_transfer import fold_design
from targets import train

def movement(a,b,y,x,z):
 # Independent search for the first zero of R(r) - R(better endpoint).
 # Factor each sample's difference of squares before averaging. No intercept cancellation.
 a,b,y=[np.asarray(v,dtype=np.longdouble) for v in (a,b,y)]
 u=b-a;d=(u*u).mean()
 r0=((a-y)**2).mean();r1=((b-y)**2).mean()
 best=min(r0,r1)
 gain=((a+b-2*y)*(-u)).mean()
 if d==0 or gain<=0:
  lo=hi=np.longdouble(0.)
 else:
  lo=np.longdouble(0);hi=np.longdouble(1)
  for _ in range(90):
   r=(lo+hi)/2
   if lo==r or hi==r:break
   if ((r-1)*u*(a+b-2*y+r*u)).mean()>0:lo=r
   else:hi=r
 minr=hi
 err=abs(minr-z)
 risk=lambda rho:((a+rho*u-y)**2).mean()
 resid=abs(risk(z)-best)
 inc=best-risk(x)
 assert err<1e-12 and resid<1e-14 and inc>=-1e-14 and z<=x+1e-14,(err,resid)
 assert abs(inc-d*(x-z)**2)<1e-14
 t=float(Q(z));tier=risk(t)
 smallest=0 if gain<=0 else (.5 if risk(.5)<=best else 1.)
 flag='below_required' if t<minr else 'over_minimal_grid' if t>smallest else 'minimal_grid'
 if flag=='below_required':assert tier>best
 else:assert tier<=best+1e-14
 assert tier<=r0+1e-14
 rec=dict(r_plain=x,r_prox=z,first_feasible=float(minr),lower_bound_error=float(err),best_endpoint='Raw' if gain<=0 else 'Full',
   R0=r0,R1=r1,D=d,R_best=best,R_direct=risk(x),R_prox=risk(z),R_prox_identity_error=resid,
   price_vs_direct=inc,move_direct=d*x*x,move_prox=d*z*z,move_saved=d*(x*x-z*z),
   Q_prox=t,R_Q_prox=tier,Q_vs_best=tier-best,min_grid=smallest,quantization_effect=flag)
 return {k:(float(v) if isinstance(v,np.floating) else v) for k,v in rec.items()}
def resample(k,role):
 rows=[]
 for f in FRACTIONS:
  with np.load(D/cachefile(k,f),allow_pickle=False) as z:
   a,b,d,x,p,qp,qe=[z[j] for j in ('R0','R1','D','rho_direct','rho_prox','Q_prox','R_prox')]
   assert len(a)==10000
   def risk(t):return (1-t)*a+t*b-t*(1-t)*d
   m=np.minimum(a,b);red=risk(p);slack=m-risk(x)
   err=np.abs(red-m);residual=np.abs(slack-d*(x-p)**2)
   assert max(err.max(),residual.max(),np.abs(qe-risk(qp)).max())<1e-13
   assert np.all(qe<=a+1e-14) and np.all((p>=0)&(p<=x+1e-12))
   under=(qp<p)&(qp<1)&(p>0)
   assert np.all((~under)|(qe>=m-1e-14))
   rows.append(dict(setting=k,scope=role,fraction=f,draws=len(a),zero_D=int((d==0).sum()),identity_max_abs=err.max(),
    price_identity_max_abs=residual.max(),move_direct=np.mean(x*x*d),move_prox=np.mean(p*p*d),move_reduction=np.mean((x*x-p*p)*d),
    direct_gain_over_best=slack.mean(),Q_below_required_rate=float(under.mean()),
    Q_worse_than_best_rate=float((qe>m+1e-14).mean()),Q_better_than_best_rate=float((qe<m-1e-14).mean()),
    Q_excess_vs_best=np.mean(qe-m),Q_positive_excess=np.maximum(qe-m,0).mean(),Q_worse_than_Raw=int((qe>a+1e-14).sum())))
 return rows
def main():
 checkref();allrows=[];parts=[];draws=[]
 for k,ds,a,b,y,role in sets():
  ref=only('continuous_transfer',setting=k)
  z=movement(a,b,y,float(ref['direct_rho']),float(ref['prox_rho']))
  out0=dict(setting=k,dataset=ds,scope=role,**z)
  if role=='Table15':
   orig=only('gate_audit',setting=k)
   assert abs(z['r_prox']-float(orig['r_prox']))<1e-13 and z['Q_prox']==float(orig['C'])
   if orig['Target_Vector_Match']=='True':
    t0,t1=train(k)[:2];delta=(t1-t0)**2
    for tag,which in [('direct','r_plain'),('prox','r_prox'),('Q_prox','Q_prox')]:
     val=meanrisk(t0+z[which]*(t1-t0),t0)
     assert abs(val-delta.mean()*z[which]**2)<1e-14
     out0['Train_move_'+tag]=val
    out0.update(Train_move_saved=out0['Train_move_direct']-out0['Train_move_prox'],Train_move_fraction_saved=1-(z['r_prox']/z['r_plain'])**2 if z['r_plain'] else N)
  g,ids,fold,strata=fold_design(ds)
  held=[];OOF=defaultdict(list)
  for j in range(5):
   v=only('checks/continuous_folds',setting=k,fold=j)
   mask=fold[ids]==j
   f=movement(a[~mask],b[~mask],y[~mask],float(v['direct_rho']),float(v['prox_rho']))
   assert mask.sum()==int(v['n_eval'])
   h=dict(setting=k,dataset=ds,scope=role,fold=j,n_eval=mask.sum(),**f)
   def test(x):
    r=a[mask]+x*(b[mask]-a[mask])
    return (r-y[mask])**2
   anch=0 if f['best_endpoint']=='Raw' else 1
   for arm,r in [('fit_endpoint',anch),('direct',f['r_plain']),('prox',f['r_prox']),('Q_prox',f['Q_prox'])]:
    scores=test(r)
    if arm in ('direct','prox'):assert abs(scores.mean()-float(v[arm+'_Brier']))<1e-13
    h['eval_'+arm]=scores.mean();OOF[arm].extend(scores)
    OOF['move_'+arm].extend(((b[mask]-a[mask])*r)**2)
   parts.append(h)
  for name,q in OOF.items():
   assert len(q)==len(a)
   out0['oof_'+name]=np.mean(q)
  for name in ['direct','prox','Q_prox']:
   out0['oof_'+name+'_minus_fit_endpoint']=out0['oof_'+name]-out0['oof_fit_endpoint']
  assert all(abs(out0['oof_'+m]-float(ref['oof_'+m]))<1e-13 for m in ['direct','prox'])
  out0['oof_prox_minus_direct']=out0['oof_prox']-out0['oof_direct']
  allrows.append(out0)
  draws+=resample(k,role)
 assert len(allrows)==66 and len(parts)==330 and len(draws)==198
 dump('minimum_movement.csv',allrows)
 dump('checks/minimum_movement_folds.csv',parts)
 dump('checks/minimum_movement_resampling.csv',draws)
 print('verified fits',len(allrows)+len(parts),'resamples',sum(v['draws'] for v in draws))
 print('errors',max(v['lower_bound_error'] for v in allrows+parts),max(v['identity_max_abs'] for v in draws))
 for p in [allrows,[v for v in allrows if v['scope']=='Table15']]:
  print(Counter(v['quantization_effect'] for v in p),Counter(v['best_endpoint'] for v in p))
if __name__=='__main__':main()

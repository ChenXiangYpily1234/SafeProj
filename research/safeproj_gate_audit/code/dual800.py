"""Global bound for user-specified 800/50 empirical objective."""
import numpy as np
from common import vhash
N_DRAW=800
TOP=50
def f(v):
 assert len(v)==N_DRAW and np.isfinite(v).all()
 return float(np.sort(v)[-TOP:].mean())
def frac(c,d,hi):
 if d==0:
  assert c==0
  return 0.
 return float(np.clip(c/d,0.,hi))
def witness(c,d,r,limit):
 assert c.shape==d.shape==(N_DRAW,) and (d>=0).all() and 0<=r<=limit
 # Any mixture below is dual feasible, regardless of roundoff at a crossing.
 # Inspect the two active sets near the frozen point only to construct a lower bound.
 def extreme(t):
  ids=np.argsort(t*d-2*c,kind='stable')[-TOP:]
  p=np.zeros(N_DRAW)
  p[ids]=1/TOP
  return p
 a=extreme(max(0,r-1e-12))
 b=extreme(min(limit,r+1e-12))
 v=2*(r*d-c)
 x,y=map(lambda p:float(p@v),(a,b))
 if r==0:mix=float(y>x)
 elif r==limit:mix=float(y<x)
 elif x==y:mix=0.
 else:mix=float(np.clip(-x/(y-x),0,1))
 p=(1-mix)*a+mix*b
 assert abs(p.sum()-1)<3e-15 and min(p)>=0 and max(p)<=1/TOP+1e-16
 cw=float(p@c);dw=float(p@d)
 z=frac(cw,dw,limit)
 lo=z*(z*dw-2*cw)
 hi=f(r*(r*d-2*c))
 dual_r=r*(r*dw-2*cw)
 assert -1e-14<hi-lo<1e-13 and hi<1e-14
 assert lo-1e-14<=dual_r<=hi+1e-14
 return p,dict(upper=hi,lower=lo,primal_dual_gap=hi-lo,mean_C_w=cw,mean_D_w=dw,weighted_vertex=z,tail_support=int(np.count_nonzero(p)),max_mass=float(p.max()),active_same=int((a*b>0).sum()),left_slope=x,right_slope=y,min_possible_D=float(-f(-d)),dual_mass_hash=vhash(p))

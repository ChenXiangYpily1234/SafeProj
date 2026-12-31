import numpy as np
import torch

def sigmoid_np(x): return 1.0/(1.0+np.exp(-np.clip(x,-60.0,60.0)))
def saip_project_single_item(z_y,z_local,alpha,T,constraint):
 v=float(z_y);w=1-alpha;z_local=np.asarray(z_local,dtype=np.float64)
 if constraint=='OR':
  s=np.sort(z_local)[::-1]
  if len(s):
   v=(w*v+alpha*s[0])/(w+alpha);w+=alpha
   for val in s[1:]:
    if val<v: break
    v=(w*v+alpha*val)/(w+alpha);w+=alpha
 elif constraint in ('AND','SINGLE'):
  for val in np.sort(z_local):
   if val>=v: break
   v=(w*v+alpha*val)/(w+alpha);w+=alpha
 else: raise ValueError(constraint)
 return float(sigmoid_np(v/T))
def compute_proximal_gates(y,q0,q1):
 y=np.asarray(y,float);q0=np.asarray(q0,float);q1=np.asarray(q1,float);u=q1-q0
 R0=float(np.mean((q0-y)**2));R1=float(np.mean((q1-y)**2));D=float(np.mean(u*u));A=float(np.mean((y-q0)*u));
 gamma=A/D if D>1e-12 else 0.;rho=float(np.clip(2*gamma-1,0,1)) if D>1e-12 else 0.
 res0=y-q0;res1=y-q1;uc=u-u.mean();r0c=res0-res0.mean();Ddeb=float(np.mean(uc*uc));Asig=float(np.mean(r0c*uc));Abias=float((y.mean()-q0.mean())*u.mean());gdeb=Asig/Ddeb if Ddeb>1e-12 else 0.;vd=float(np.var(res0)-np.var(res1));rdeb=float(np.clip(vd/Ddeb,0,1)) if Ddeb>1e-12 else 0.
 return dict(R0=R0,R1=R1,D=D,A=A,A_sig=Asig,A_bias=Abias,gamma_raw=gamma,gamma_deb=gdeb,rho_old_cont=float(np.clip(gamma,0,1)),rho_prox=rho,rho_deb_prox=rdeb)
def compute_online_student_gate(y_dev,p_student_dev,q0_dev,q1_dev):
 u=np.asarray(q1_dev)-np.asarray(q0_dev);r=np.asarray(y_dev)-np.asarray(p_student_dev);uc=u-u.mean();rc=r-r.mean();v=float(np.mean(uc*uc));g=float(np.mean(rc*uc)/v) if v>1e-12 else 0.;return {'gamma_s_deb':g,'rho_t':float(np.clip(g,0,1)),'rho_t_prox':float(np.clip(2*g-1,0,1))}
def compute_kl_trust_weight(q_rho,q0,eps=1e-6):
 r=q_rho.clamp(eps,1-eps);q=q0.clamp(eps,1-eps);kl=r*torch.log(r/q)+(1-r)*torch.log((1-r)/(1-q));return torch.exp(-kl).detach()

from pathlib import Path
import csv,json,hashlib,os,gzip
import numpy as np
from scipy.special import expit
D=Path(__file__).resolve().parent
B=Path('results/math_track_c_final_closure/blind')
M=Path('motivation_experiments')
R=Path('results/round7_shrinkage_closure')
O=Path('results/round8_unified_maintable')
V=Path('results/saip_round3')
C=Path('results/math_prm800k_3routes_eval/code')
def js(p):return json.loads(p.read_text())
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return list(csv.DictReader(open(p)))
def write(name,x):
 f=D/name;tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(f)
def project(z,steps):
 a=np.sort(steps);v=z;w=.25
 for x in a:
  if x>=v:break
  v=(w*v+.75*x)/(w+.75);w+=.75
 q=expit(v/3)
 alt=expit(np.min((z+3*np.r_[0.,a.cumsum()])/(3*(1+3*np.arange(len(a)+1)))))
 assert abs(q-alt)<1e-13 and 0<=q<=expit(z/3)
 return q
def boot(groups,x):
 keys,g=np.unique(groups,return_inverse=True);n=len(keys);assert n==2842
 sums=np.zeros((n,x.shape[1]+1));np.add.at(sums,g,np.c_[x,np.ones(len(g))])
 rng=np.random.default_rng(42);a=[]
 for j in range(100):
  ix=rng.integers(n,size=(100,n))
  w=np.bincount((ix+n*np.arange(100)[:,None]).ravel(),minlength=n*100).reshape(100,n)
  z=w@sums;a.append(z[:,:-1]/z[:,[-1]])
 return np.vstack(a)

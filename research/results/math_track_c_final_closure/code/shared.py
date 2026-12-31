from workflow_c import *
import numpy as np,random
BASE=OUT.parent/'math_prm800k_track_c_qwen3_4b'
SEEDS=[41,42,43]
DIRECT=['Raw','ProductAND','R2Guard','MinStep','SAIP_Unnorm']
REF=['Teacher','ZeroShot']
OP={'R':'Vanilla','P':'ProductAND','V':'MinStep','U':'SAIP_Unnorm'}
def variant(m,s):return m+'_'+str(s)
def loc(name):return OUT/'dev'/name
def batches(seed):
 a=list(range(7956))
 for ep in range(2):
    random.Random(seed+ep).shuffle(a)
    for i in range(0,7936,64):yield a[i:i+64]
def checksum(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
    for block in iter(lambda:f.read(4194304),b''):h.update(block)
 return h.hexdigest()
def qa(z):
 assert np.array_equal(z,z.astype('f')) and np.isfinite(z).all()
 u=len(np.unique(z))/len(z);g=int(np.count_nonzero(z*4==np.rint(z*4)))
 return dict(n=len(z),unique_rate=u,grid_hits=g,grid_rate=g/len(z),passed=u>=.995 and g/len(z)<.0001)
def tokseq(ev,t,r):
 p=ev.prompt(t,r,'direct')+endpoint(t)
 assert p[-5:]==[151667,151668,27,9217,397]
 return p

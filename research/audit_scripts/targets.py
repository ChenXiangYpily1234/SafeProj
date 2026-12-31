"""Check *existing* training-target columns using recorded teacher margins.
No prediction is created by this module. No training text or target vectors are exported.
"""
from plan import *
from scipy.special import expit
import numpy as np,sys,collections
def audit(d):
 results=[]
 def verify(ds,k,path,values,ref,ids,formula):
  v=np.array(values,dtype='<f8')
  err=float(np.max(np.abs(v-ref)));assert len(set(ids))==len(v) and np.isfinite(v).all() and err<1e-11,(ds,k,err)
  results.append(dict(dataset=ds,column=k,n=len(v),rule=formula,max_abs_difference=err,status='PASS',id_sequence_sha256=digest(('\n'.join(ids)+'\n').encode()),values_float64_sha256=digest(v.tobytes()),source=str(rel(path)),source_sha256=sha(path)))
 train=jl(PRM/'train.jsonl');ids=[v['id'] for v in train];n=np.array([len(v['steps']) for v in train])
 assert len(train)==7956
 files=sorted((R5/'kd').glob('*.json'))
 sources=[];db={}
 for f in files:
  a=js(f);sources.append(dict(path=str(f),sha256=sha(f),records=len(a)))
  for v in a:
   key=(v['i'],v['j'],v['cap']);assert v['rep']==0 and key not in db
   db[key]=v['z']
 assert len(db)==2*(len(ids)+sum(n))
 dump(d/'configs/math_teacher_cache_shards.csv',sources)
 tables={}
 for path in (R5/'E28_targets.csv',R6/'targets_EF.csv',A/'targets_7.csv',B/'targets_8.csv'):
  arr=read(path);assert [r['id'] for r in arr]==ids and [int(r['i']) for r in arr]==list(range(len(ids)))
  for k in list(arr[0])[2:]:tables[k]=(path,np.array([float(v[k]) for v in arr]))
 for h,raw,full,half in [(128,'S1','S2','P20'),(512,'S3','S4','P21')]:
  z=np.array([db[i,0,h] for i in range(len(ids))])
  b=np.array([[db[i,j+1,h] if j<m else np.inf for j in range(max(n))] for i,m in enumerate(n)])
  s=np.c_[np.zeros(len(z)),np.cumsum(np.sort(b,axis=1),axis=1)]
  q=expit(((z[:,None]+3*s)/(3*(1+3*np.arange(s.shape[1])))).min(1))
  vals={raw:(expit(z/3),'Raw, overall T=3'),full:(q,'SAIP, H=L, alpha=0.75, T=3'),half:((tables[raw][1]+tables[full][1])/2,'Training target midpoint '+raw+' and '+full)}
  if h==512:
   mix=expit((.25*z+.75*np.minimum(z,b.min(1)))/3)
   vals.update(S9=(expit(b.min(1)/3),'MinStep T=3'),S10=(mix,'logit mix T=3'),R7_ShrinkMix_512_512=((tables['S3'][1]+tables['S10'][1])/2,'Training midpoint S3 and S10'),R8_Math512_ProductAND=(expit(b/3).prod(1),'Product-AND T=3'),R8_Math512_R2Guard=(expit(z/3+np.log((1+expit(b/3))/2).sum(1)),'R2-Guard T=3'),R8_Math512_VetoRaw=(z,'Raw teacher margin for Veto and R9 losses'))
  for key,(ref,formula) in vals.items():verify(PB,key,*tables[key],ref,ids,formula)
 # Compare only genuine training targets. Never average trained models or Test scores.
 hp=P/'results/hm_direct_iv3_supplements/targets.json';hh=P/B/'hm/targets.json';h10=P/'results/acl_supplement_e01_e11/hm/targets.json'
 h=js(hp);k=js(h10);u=js(hh)['R8_HM_ShrinkSAIP_050']
 ids=list(u);assert len(ids)==8500
 vec=lambda a:np.asarray([a[i] for i in ids],dtype=float)
 raw,full=vec(h['Raw']),vec(h['SAIP'])
 for col in ('Raw','SAIP'):verify('HM',col+'10',h10,vec(k[col+'10']),vec(h[col]),ids,'same targets as warmup 6')
 verify('HM','R8_HM_ShrinkSAIP_050',hh,vec(u),(raw+full)/2,ids,'Training midpoint Raw and SAIP, T=4, alpha=0.85')
 x=[P/'results/evade_stable_controls_seed42/raw_overall/rule_cache.json',P/'results/evade_ablation_seed42/E07/rule_cache.json',P/B/'evade/R8_EVADE_ShrinkSAIP_050.json']
 aa,bb,cc=[js(p)['logits'] for p in x];ids=list(cc);assert len(ids)==7332
 verify('EVADE','R8_EVADE_ShrinkSAIP_050',x[2],vec(cc),(expit(vec(aa)/4)+expit(vec(bb)/4))/2,ids,'Training midpoint Raw and E07, T=4, alpha=0.75')
 dump(d/'configs/target_checks.csv',results)
 return results
if __name__=='__main__':print([(v['column'],v['max_abs_difference']) for v in audit(Path(sys.argv[1]))])

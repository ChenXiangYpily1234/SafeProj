"""Train-side provenance. No new teacher calls or new teacher cache. Canonical target hashes
use the original train ID order. Keep arithmetic, consumption dtype and protocol separate.
"""
from gates import *
PBMAP={'PB128_128':('S1','P20','S2'),'PB128_512':('S1','R7_P2_SAIP_128_512','S5'),'PB512_128':('S3','R7_P2_SAIP_512_128','S8'),'PB512_512':('S3','P21','S4')}
DEL=(0,.5,1)
@lru_cache(None)
def cached_table(p):return table(p)
@lru_cache(None)
def jsondata(p):return read(p)
def column(path,name,ids):
 rows=cached_table(path);assert [v['id'] for v in rows]==ids
 assert all(int(v['i'])==i for i,v in enumerate(rows))
 return np.array([float(v[name]) for v in rows])
def jsoncol(p,name,ids,ix=None):
 d=jsondata(p)
 if name is not None:d=d[name]
 assert len(d)==len(ids) and set(d)==set(ids)
 a=np.array([d[i] for i in ids],dtype=float)
 return a if ix is None else a[:,ix]
def pbfile(m):
 if m.startswith('S'):return R5/'E28_targets.csv'
 if re.fullmatch(r'P[123][01]',m):return R6/'targets_EF.csv'
 if m.startswith('R7'):return R7/'targets_7.csv'
 if m.startswith('QM'):return R6/'targets_B.csv'
 if m.startswith('L'):return R6/'targets_CD.csv'
 if m.startswith('R8'):return R8/('targets_prox.csv' if m.endswith('Prox') else 'targets_8.csv')
 if m.startswith('PB512128_'):return AX/'pb512128/targets.csv'
 raise ValueError(m)
def tier_mapping(k):
 if k in PBMAP:return [(pbfile(key),key,None) for key in PBMAP[k]]
 if k=='HM_Qwen3':
  t=R/'acl_supplement_e01_e11/hm/targets.json'
  return [(t,'Raw10',None),(R8/'hm/targets.json','R8_HM_ShrinkSAIP_050',None),(t,'SAIP10',None)]
 if k=='EVADE_Qwen3':
  return [(R/'evade_stable_controls_seed42/raw_overall/rule_cache.json','logits','sigmoid4'),(R8/'evade/R8_EVADE_ShrinkSAIP_050.json','logits',None),(R/'evade_ablation_seed42/E07/rule_cache.json','logits','sigmoid4')]
 if k=='HM_Qwen25VL':return [(R10/'hm/targets.json',m,None) for m in ['Raw','HalfSAIP','FullSAIP']]
 if k in ['EVADE_InternVL3','EVADE_Qwen25VL']:return [(R8/'family'/k.split('_')[1]/'targets.json',m,None) for m in ['Raw','Shrink050','SAIP']]
 if k in ('EVADE_InternVL25','EVADE_InternVL3_14B','EVADE_Qwen35','EVADE_Qwen35_W50'):
  p=R/'evade_cross_model'/k.split('_',1)[1].removesuffix('_W50')/'train_targets.json'
  return [(p,None,0),None,((p,None,3) if k.endswith('W50') else None if k=='EVADE_Qwen35' else (p,None,2))]
 return [None]*3
def stored(src,ids):
 p,key,trans=src
 if p.suffix=='.csv':return column(p,key,ids)
 v=jsoncol(p,key,ids)
 if trans=='sigmoid4':return expit(v/4)
 if type(trans)==int:return v[:,trans]
 return v
@lru_cache(None)
def train(k):
 s=SET[k];ids=readids(s.ds,'train')
 assert ids==[v['id'] for v in gold(s.ds,'train')]
 if s.ds=='PB':
  a,b,z,x,pairs=mathq('R5_Train',s.H,s.L)
 else:
  z,x,pairs=vload(k,'train');a,b=project(z,x,s.alpha,s.T,s.rubric)
 assert np.max(abs(b-alternate(z,x,s.alpha,s.T,s.rubric)))<2e-14
 arr=[]
 for r,src in zip(DEL,tier_mapping(k)):
  target=a+r*(b-a)
  if src is not None:
   w=stored(src,ids);d=abs(w-target)
   if k in PBMAP or k in ['HM_Qwen3','EVADE_Qwen3','HM_Qwen25VL','EVADE_InternVL3','EVADE_Qwen25VL']:assert d.max()<2e-14,(k,r,d.max())
   expr=(str(src[1]) if src[1] else 'array')+(' '+str(src[2]) if src[2] is not None else '')
   e=dict(file=rel(src[0]),transformation=expr,file_sha256=digest(src[0]),archived_hash_f64=vhash(w),archived_hash_cast_f32=vhash(w,'<f4'),max_abs=float(max(d)),mae=float(np.mean(d)),changed_above_1e14=int(sum(d>1e-14)),mismatched_f32=int(np.sum(w.astype('f')!=target.astype('f'))),single_column_max_abs=N,archive_match=bool(max(d)<2e-14))
   if r==1 and k.startswith('EVADE_InternVL') and k not in ('EVADE_InternVL3',):
    e['single_column_max_abs']=max(abs(w-expit(x[:,2]/4)))
   if r==0 and e['archive_match']:a=w
   if r==1 and e['archive_match']:b=w
  else:e=dict(file=M,archive_match=M)
  arr.append(dict(setting=k,ds=s.ds,tier=r,n=len(a),train_ids_sha256=ihash(ids),teacher_cache_hash=tag_hash(pairs),recomputed_f64=vhash(target),recomputed_f32=vhash(target,'<f4'),**e))
 return a,b,ids,arr,pairs
def audit():
 checkref();out1=[];checks=[];sources=[]
 for r in table(D/'checks/dev_gates.csv'):
  k=r['setting'];s=SET[k];d=float(r['B']);p=float(r['C']);reason='同一有序 Train 缓存与已存档目标逐项核验'
  label='VERIFIED';arch=M
  extra=dict(train_ids_sha256=M,train_cache_sha256=M,train_n=M,Direct_train_sha256_f64=M,Prox_train_sha256_f64=M,Direct_train_sha256_f32=M,Prox_train_sha256_f32=M,Train_target_max_abs=M,Target_Vector_Match=M,archived_target_sha256=M,archived_file=M,archived_match=M,archive_max_train_error=M)
  if k in ('PB1024_512','HM_IV'):
   reason='没有查到同一协议的完整 Train 教师对，无法核验训练向量';label='MISSING_DATA'
  else:
   a,b,ids,ar,pairs=train(k)
   checks.extend(ar);sources.extend(dict(setting=k,path=p1,sha256=v1) for p1,v1 in pairs)
   v=a+d*(b-a);w=a+p*(b-a);q=ar[DEL.index(p)]
   extra.update(train_ids_sha256=ihash(ids),train_cache_sha256=tag_hash(pairs),train_n=len(ids),Direct_train_sha256_f64=vhash(v),Prox_train_sha256_f64=vhash(w),Direct_train_sha256_f32=vhash(v,'<f4'),Prox_train_sha256_f32=vhash(w,'<f4'),Train_target_max_abs=np.max(abs(v-w)),Target_Vector_Match=np.array_equal(v,w),archived_target_sha256=q.get('archived_hash_f64',M),archived_file=q['file'],archived_match=q['archive_match'],archive_max_train_error=q.get('max_abs',M))
   if q['archive_match']!=True:
    reason='同档公式生成的向量一致，尚未匹配历史监督文件' if q['archive_match']==M else '同档公式生成的向量一致，历史标称列与监督定义不符'
    label='MISSING_DATA' if q['archive_match']==M else 'INCOMPARABLE'
   if k.startswith('EVADE_Qwen35'):reason+='。历史主路径有 OPCD，单独登记'
   print(k,[(i['tier'],i.get('max_abs',M),i.get('mismatched_f32',M)) for i in ar],flush=True)
  out1.append(dict(**r,**extra,train_check=label,train_note=reason))
 dump('gate_audit.csv',out1)
 dump('checks/train_target_validation.csv',checks)
 dump('checks/train_sources.csv',sources)
if __name__=='__main__':audit()

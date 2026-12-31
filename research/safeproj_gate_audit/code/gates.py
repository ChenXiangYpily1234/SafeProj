"""E1/E4: independently replay cached verdicts. Does not run a model or write verdicts."""
from common import *
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import chain
from decimal import Decimal as Dec,localcontext
@dataclass
class Setting:
 key:str
 ds:str
 teacher:str
 student:str
 T:int
 alpha:float
 H:object=N
 L:object=N
 rubric:str='SINGLE'
 version:str='legacy'
def mapping():
 specs=[
 ('HM_Qwen25VL','Qwen2.5-VL-7B','Qwen2.5-VL-3B',.85),
 ('HM_Qwen35','Qwen3.5-27B','Qwen3.5-2B',.85),
 ('HM_IV','InternVL3-8B','InternVL3-2B',.85),
 ('EVADE_Qwen35','Qwen3.5-27B','Qwen3.5-2B',.75),
 ('EVADE_Qwen35_W50','Qwen3.5-27B','Qwen3.5-2B',.5),
 ('EVADE_InternVL3_14B','InternVL3-14B','InternVL3-2B',.75),
 (512,512),(1024,512),
 ('HM_Qwen3','Qwen3-VL-8B','Qwen3-VL-2B',.85),
 ('EVADE_Qwen3','Qwen3-VL-8B','Qwen3-VL-2B',.75),
 ('EVADE_InternVL3','InternVL3-8B','InternVL3-2B',.85),
 ('EVADE_Qwen25VL','Qwen2.5-VL-7B','Qwen2.5-VL-3B',.75),
 ('EVADE_InternVL25','InternVL2.5-8B','InternVL2.5-2B',.75),
 (512,128),(128,512),(128,128)]
 out={}
 for a in specs:
  if len(a)==2:
   h,l=a;k=f'PB{h}_{l}'
   out[k]=Setting(k,'PB','Qwen3-8B','Qwen3-4B',3,.75,h,l,'AND','R3 pilot+new' if h!=1024 else 'R10 two-row H1024 + R3 L512')
  else:
   k,t,s,w=a;ds=k.split('_')[0]
   out[k]=Setting(k,ds,t,s,4,w,N,N,'SINGLE' if ds=='HM' else 'OR24','R8 Train-channel standardized' if k in ('EVADE_InternVL3','EVADE_Qwen25VL') else 'legacy/R10')
 return out
SET=mapping()
def project(z,b,alpha,T,rule):
 # Independent vectorized active set, with no post-sigmoid temperature rescaling.
 # Only step padding may be +inf.
 z=np.asarray(z,float); b=np.asarray(b,float)
 assert np.isfinite(z).all() and np.isfinite(b[:,0]).all() and not np.isnan(b).any()
 if rule=='SINGLE':
  assert b.shape[1]==1
  v=z-alpha*np.maximum(0.,z-b[:,0])
 elif rule=='OR24':
  assert b.shape[1]==24 and np.isfinite(b).all()
  s=np.sort(b,axis=1)[:,::-1]; k=np.arange(1,s.shape[1]+1)
  means=((1-alpha)*z[:,None]+alpha*np.cumsum(s,axis=1))/(1+(k-1)*alpha)
  j=np.argmax(means>=np.c_[s[:,1:],np.full(len(z),-np.inf)],axis=1)
  v=means[np.arange(len(z)),j]
 else:
  assert rule=='AND' and alpha==.75
  s=np.sort(b,axis=1); c=np.c_[np.zeros(len(z)),np.cumsum(s,axis=1)]
  v=((z[:,None]+3*c)/(1+3*np.arange(c.shape[1]))).min(1)
 return expit(z/T),expit(v/T)
def alternate(z,b,a,t,r):
 # Separate scalar recurrence, including the witness even if Y exceeds all OR rules.
 ans=[]
 for y,x in zip(z,b):
  q=float(y);mass=1-a
  for j,m in enumerate(sorted(x,reverse=r=='OR24')):
   if r=='OR24':
    if j and m<=q:break
   elif m>=q:break
   q=(mass*q+a*m)/(mass+a);mass+=a
  ans.append(expit(q/t))
 return np.array(ans)
@lru_cache(None)
def mathdb(family):
 dirs={'R3_Qwen':[R3/'pilot',R3/'new'],'R6_Llama':[R6/'llama_dev'],'R10_H1024':[R10/'H1024_dev'],'R4_Distill':[R/'saip_round4/distill'],'R4_Rewrite':[R/'saip_round4/rewrite'],'R5_Train':[R5/'kd'],'R6_Train':[R6/'llama']}[family]
 files=sorted(chain.from_iterable(f.glob('*.json') for f in dirs))
 db={}; tags=defaultdict(set); per=Counter()
 def one(f):
  b=f.read_bytes();return f,sha(b),json.loads(b)
 with ThreadPoolExecutor(max_workers=10) as pool:
  for f,h,rows in pool.map(one,files):
   for v in rows:
    key=(v['cap'],v['i'],v['j'])
    assert v.get('rep',0)==0 and key not in db and math.isfinite(v['z']), (family,key)
    db[key]=v['z'];tags[key[0],int(key[2]!=0)].add((str(f),h));per[key[0],int(key[2]!=0)]+=1
 return db,tags,per
@lru_cache(None)
def matharray(fam,cap,role):
 db,tags,per=mathdb(fam)
 g=gold('PB','train' if 'Train' in fam else 'dev')
 n=[len(r['steps']) for r in g]
 assert len(g)==(7956 if 'Train' in fam else 500)
 if per[cap,role]!=(sum(n) if role else len(g)):raise LookupError(f'{fam} cap={cap} '+('steps' if role else 'overall')+f' {per[cap,role]}/{sum(n) if role else len(g)}')
 if role:
  x=np.array([[db[cap,i,j+1] if j<m else np.inf for j in range(max(n))] for i,m in enumerate(n)])
 else:x=np.array([db[cap,i,0] for i in range(len(g))])
 return x,sorted(tags[cap,role])
def mathq(fam,h,l):
 lf='R3_Qwen' if fam in ('R10_H1024','R4_Rewrite') else fam
 z,p=matharray(fam,h,0); b,q=matharray(lf,l,1)
 raw,full=project(z,b,.75,3,'AND')
 return raw,full,z,b,sorted(set(p+q))
def csvq(path,ids,i,a,b,y=None):
 rows=ordered(table(path),ids,i)
 if y is not None:assert [int(v['label']) for v in rows]==list(y)
 return tuple(np.array([float(x[k]) for x in rows]) for k in (a,b))
def tensorpairs(paths):
 return [(rel(f),digest(f)) for f in sorted(paths)]
def tag_hash(pairs):return sha(''.join(f'{s}  {p}\n' for p,s in sorted(set(pairs))).encode())
@lru_cache(None)
def vload(k,split):
 s=SET[k]; ds=s.ds;t=k.split('_',1)[1].replace('_W50','')
 data=gold(ds,split);ids,y=ids_y(data);train=split=='train'
 if ds=='HM':
  if t=='Qwen3':
   fs=[R/'hm_singlep_opcd/cache'/('train' if train else 'dev_seen')/'scores.jsonl']
   lookup=[(v['image_id'],[v['z_Y'],v['z_P']]) for v in lines(fs[0])]
  elif t=='IV':
   assert not train
   fs=sorted((R/'hm_direct_iv3_supplements/iv').glob('?.jsonl'))
   lookup=[(v['id'],[v['y'],v['p']]) for f in fs for v in lines(f)]
  else:
   path=R/'hm_cross_model_lora'/t
   if train:
    if t=='Qwen25VL':
     fs=sorted((R10/'hm').glob('train?.json'))
     lookup=[(v[0],v[1:3]) for f in fs for v in read(f)]
    else:
     assert t=='Qwen35'
     fs=sorted((path/'cache_train').glob('?.jsonl'))
     lookup=[(v['id'],[v['z_raw'],v['z_saip']]) for f in fs for v in lines(f)]
   else:
    fs=sorted(path.glob('dev?.json'))
    lookup=[(v[0],v[2:4]) for f in fs for v in read(f)]
 elif t=='Qwen3':
  fs=sorted((R/'evade_offline_rule_seed42').glob('no_evidence_?.jsonl')) if train else sorted((R/'evade_reviewer_supplements/task4_fp32_dev_cache').glob('?.jsonl'))
  lookup=[(r['id'],r['logits']) for f in fs for r in lines(f)]
 else:
  base=R/('acl_arr_rebuttal_exp/supplement/family' if train and t in ['InternVL3','Qwen25VL'] else 'evade_cross_model')/t
  fs=sorted((base/('cache_'+split)).glob('?.jsonl'));lookup=[(r['id'],r['z']) for f in fs for r in lines(f)]
 d=dict(lookup);assert len(d)==len(lookup)==len(ids) and set(d)==set(ids),(k,split,len(fs),len(d),len(lookup),len(ids))
 x=np.array([d[i] for i in ids],float);assert np.isfinite(x).all()
 if k in ('EVADE_InternVL3','EVADE_Qwen25VL'):
  f=R8/(t+'_'+split+'.npz');fs=fs+[f]
  with np.load(f,allow_pickle=False) as ar:
   assert list(ar['ids'])==ids
   m,v=ar['mu'],ar['sd']
   if train:assert np.array_equal(x.mean(0),m) and np.array_equal(x.std(0),v)
   x[:,1:]=(x[:,1:]-m[1:])/v[1:]*v[0]+m[0]
   assert np.array_equal(ar['x'],x)
 return x[:,0],x[:,1:],tensorpairs(fs)
@lru_cache(None)
def dev(k):
 s=SET[k]; ds=s.ds
 g=gold(ds,'dev');ids,y=ids_y(g);assert len(set(ids))==len(ids)==500 and set(y)=={0,1}
 ar=None; source='original logits → active set → sigmoid(z/T)'
 if ds=='PB':
  fam='R10_H1024' if s.H==1024 else 'R3_Qwen'
  a,b,z,x,pairs=mathq(fam,s.H,s.L)
  meta=table(R3/'dev_index.csv')
  assert all(int(m['i'])==j and m['id']==i['id'] and m['group']==i['group'] and int(m['label'])==i['label'] and int(m['steps'])==len(i['steps']) for j,(i,m) in enumerate(zip(g,meta,strict=True)))
  if s.H==1024:
   f=R10/'math_dev_targets.csv';ar=csvq(f,ids,'id','Raw','FullSAIP');source=str(f);pairs+=tensorpairs([f])
  elif s.H==s.L:
   fs=[R3/(n+'_targets.csv') for n in ['pilot','new']]
   rows=sorted([v for f in fs for v in table(f) if int(v['cap'])==s.H],key=lambda v:int(v['i']))
   assert len(rows)==500 and all(int(v['i'])==j and v['group']==g[j]['group'] and int(v['label'])==y[j] for j,v in enumerate(rows))
   ar=tuple(np.array([float(v[u]) for v in rows]) for u in ['raw','saip']);source='+'.join(map(str,fs));pairs+=tensorpairs(fs)
 else:
  z,x,pairs=vload(k,'dev');a,b=project(z,x,s.alpha,s.T,s.rubric)
  if k in ['HM_Qwen3','EVADE_Qwen3','HM_Qwen35','EVADE_Qwen35']:
   f=R/'saip_risk/oof.csv';rows=ordered([r for r in table(f) if r['task']==ds and r['teacher']==k.split('_')[1] and r['noise']=='clean'],ids)
   assert [int(v['label']) for v in rows]==list(y)
   ar=tuple(np.array([float(v[u]) for v in rows]) for u in ['Raw','SAIP']);source=str(f)+' clean Raw/SAIP';pairs=pairs+tensorpairs([f])
  elif k in ['HM_Qwen25VL','EVADE_Qwen35_W50']:
   f=R10/'reproducibility'/(k.replace('_W50','')+'_dev.csv')
   ar=csvq(f,ids,'sample_id','Raw','Full',y);source=str(f);pairs=pairs+tensorpairs([f])
  elif k in ['EVADE_InternVL3','EVADE_Qwen25VL']:
   f=R8/(k.split('_',1)[1]+'_dev.npz')
   with np.load(f,allow_pickle=False) as m:ar=m['Raw'],m['SAIP']
   source=str(f)
 alt=alternate(z,x,s.alpha,s.T,s.rubric)
 e=float(max(abs(b-alt)));d=max(float(np.max(abs(m-n))) for m,n in zip(ar,(a,b))) if ar is not None else N
 assert e<2e-14 and (d==N or d<2e-14),(k,e,d)
 if ar is not None:a,b=ar
 assert ((a>=0)&(a<=1)&(b>=0)&(b<=1)).all()
 return a,b,y,ids,dict(source=source,source_version=s.version,cache_hash=tag_hash(pairs),q0_sha256=vhash(a),q1_sha256=vhash(b),ids_sha256=ihash(ids),labels_sha256=vhash(y,'u1'),max_abs_alt=e,max_abs_export=d,rule_count=int(np.isfinite(x).sum())),pairs
def Q(r):
 r=np.asarray(r)
 return np.where(r<.25,0.,np.where(r<.75,.5,1.))
def scalar(a,b,y):
 u=b-a;r0,rh,r1=[meanrisk(a+t*u,y) for t in (0,.5,1)]
 d=np.mean(u*u); c=np.mean((y-a)*u)
 # Decimal using the exact stored IEEE-754 values to test cancellation and rounding.
 with localcontext() as ctx:
  ctx.prec=95
  n=Dec(len(a));D0=Dec(0);half=Dec('.5')
  sums=[D0]*5
  for x1,x2,t in zip(a,b,y,strict=True):
   x=Dec.from_float(float(x1));v=Dec.from_float(float(x2))-x;w=x-int(t)
   sums=[l+r for l,r in zip(sums,(w*w,(w+half*v)**2,(w+v)**2,v*v,-w*v))]
  r,mid,end,h,g=[s/n for s in sums]
  risk_grid=[r,mid,end];grid=max(range(3),key=lambda i:(-risk_grid[i],i))*.5
  if h:
   gamma=g/h; gamrisk=(r-end+h)/(2*h)
   direct=min(Dec(1),max(D0,gamma));prox=min(Dec(1),max(D0,(r-end)/h))
   choose=lambda p:0. if p<Dec('.25') else .5 if p<Dec('.75') else 1.
   qd,qp=choose(direct),choose(prox)
   bound=[abs(gamma-Dec(v)) for v in ['.25','.75','.625','.875']]
   tie='|'.join(str(v) for v,x in zip([.25,.75,.625,.875],bound) if not x) or 'none'
   higherr=float(abs(gamma-gamrisk));g64=c/d if d else np.nan;gg=(r0-r1+d)/(2*d) if d else np.nan
   near=min(bound)<=max(Dec('1e-12'),Dec.from_float(float(abs(g64-gg)))*8) if d else True
   gerr=float(abs(g64-gg));rerr=float(abs(np.clip(2*g64-1,0,1)-np.clip((r0-r1)/d,0,1))) if d else M
  else:
   grid=qd=qp=0.;gamma=gamrisk=g64=gg=higherr=rerr=gerr=N;direct=prox=D0;bound=[N]*4;tie='D=0';near=False
  assert grid==qd and (not h or higherr<1e-65)
  rt=[r0,rh,r1]
  vmax=max(abs(r0+t*t*d-2*c*t-v) for t,v in zip((0,.5,1),rt))
  assert vmax<1e-14
  return dict(R0=r0,Rhalf=rh,R1=r1,D=d,inner=c,gamma=float(gamma) if h else N,gamma_inner64=g64,gamma_risk64=gg,gamma_high_precision=format(gamma,'.32g') if h else N,gamma_error64=gerr,gamma_error95=higherr,
   r_plain=float(direct),r_prox=float(prox),r_prox_risk64=float(np.clip((r0-r1)/d,0,1)) if d else 0,r_prox_gamma64=float(np.clip(2*g64-1,0,1)) if d else 0,r_prox_error64=rerr,
   A=grid,B=qd,C=qp,Direct_Grid=grid,Continuous_Direct=float(direct),Continuous_Prox=float(prox),Quantized_Direct=qd,Quantized_Prox=qp,A_eq_B=grid==qd,Same_Decision=grid==qp,
   Delta_rho=qp-qd,Target_Risk_Difference=float(risk_grid[int(2*qp)]-risk_grid[int(2*qd)]),plain_boundary_gamma=float(min(bound[:2])) if h else N,prox_boundary_gamma=float(min(bound[2:])) if h else N,
   paper_prox_margin=float(min(abs(prox-Dec('.25')),abs(prox-Dec('.75')))),tie=tie,float_critical=bool(near),D_zero=not bool(h),grid_risk_error64=vmax,
   R_plain=meanrisk(a+float(direct)*u,y),R_prox=meanrisk(a+float(prox)*u,y),M7=float(end<r))
def main():
 checkref();rows=[];files=[]
 paper=table(D/'code/paper15.csv')
 refs={r['task']:r for r in table(R10/'gates.csv')+table(R10/'math_dev_new.csv') if r['method']=='SAIP'}
 for k,v in zip(SET,paper,strict=True):
  assert k==v['setting']
  a,b,y,ids,info,pairs=dev(k);s=SET[k]; z=scalar(a,b,y)
  tag=(f'{s.H}/{s.L}' if s.H!=1024 else 'H1024/L512') if s.ds=='PB' else k
  ref=refs[tag];err=max(abs(z[j]-float(ref[l])) for j,l in [('R0','R0'),('R1','R1'),('Rhalf','Rhalf'),('D','D'),('gamma','z')])
  assert err<1e-12,(k,err)
  cmp=[j for j in ['R0','R1','D','gamma','r_prox','paper_prox_margin'] if abs(z[j]-float(v[j]))>0.5*10**-len(v[j].split('.')[1])+1e-14]
  rows.append(dict(setting=k,dataset=s.ds,teacher=s.teacher,student=s.student,H=s.H,L=s.L,T=s.T,alpha=s.alpha,rubric=s.rubric,n=len(a),**z,paper_tier=float(v['tier']),paper_tier_match=z['C']==float(v['tier']),paper_display_mismatch='|'.join(cmp) or 'none',archive_max_error=err,**info))
  files.extend(dict(setting=k,split='dev',path=p,sha256=h) for p,h in pairs)
  print(k,z['gamma'],z['A'],z['C'],err,cmp,flush=True)
 dump('checks/dev_gates.csv',rows);dump('checks/dev_sources.csv',files)
 dump('gate_boundary_cases.csv',[r for r in rows if r['float_critical'] or r['tie']!='none'],list(rows[0]))
if __name__=='__main__':main()

"""Binding of fixed student predictions to the actual q0, q1, and half targets.
Aliases share the same UID so paired bootstrap never invents a new seed.
"""
from samples import *
from targets import PBMAP,SET,DEL
from dataclasses import dataclass,field
@dataclass
class View:
 name:str;k:str;split:str;arms:tuple;extras:dict=field(default_factory=dict)
 role:str='main';comparable:bool=True;memo:str='matched'
 @property
 def ds(self):return SET[self.k].ds
 def uid(self,base,seed):return f'{base}_{seed}' if base else M
 def get(self,a):return self.arms[int(2*a)]
def views(db):
 def have(stem):return all((f'{stem}_{s}','test') in db for s in SEEDS)
 h='primaryHM__';h8='R8HM__R8_HM_';ev='primaryEVADE__';e8='R8EV__R8_EVADE_'
 vx={}
 def add(v):assert v.name not in vx;vx[v.name]=v
 def hm(scope,suffix,sp,role,env):
  pr,p8=(h,h8) if env=='archive' else ('HMrescored__','HMrescored__R8_HM_')
  ext=dict(M3=p8+'ShrinkSAIP_DevRho',GatedMix=p8+'LogitMix',ShrinkMix=p8+'ShrinkMix_050')
  if env=='archive':ext.update(NoisyOR=h+'M02',ProductAND=h+'M03',R2Guard=h+'M04')
  else:
   for code,alias in [('M02','NoisyOR'),('M03','ProductAND'),('M04','R2Guard')]:
    if have(pr+code):ext[alias]=pr+code
  if have('HMcontinuous__HMBF_M4'):
   assert have('HMcontinuous__HMBF_M3')
   ext.update(M3='HMcontinuous__HMBF_M3',M4='HMcontinuous__HMBF_M4')
   suffix+=' | M3/M4 paired BF16, common re-evaluator. Archived endpoint inference differs' if env=='archive' else ' | M3/M4 paired BF16'
  add(View(scope,'HM_Qwen3',sp,(pr+'Raw10',p8+'ShrinkSAIP_050',pr+'SAIP10'),ext,role,True,suffix))
 hm('HM_seen','archived warmup10, best Dev AUROC','test','main','archive')
 hm('HM_unseen','same warmup10 cp as seen, matched re-evaluation','unseen','secondary','audit')
 hm('HM_seen_rescored','same warmup10 cp as unseen, matched re-evaluation','test','sensitivity','audit')
 add(View('EVADE','EVADE_Qwen3','test',(ev+'Raw',e8+'ShrinkSAIP_050',ev+'SAIP'),dict(GatedMix=e8+'LogitMix',ShrinkMix=e8+'ShrinkMix_050',NoisyOR=ev+'NoisyOR',R2Guard=ev+'R2Guard'),memo='one epoch, 58 updates, logits/4-sigmoid endpoints vs stored half'))
 for k,methods in PBMAP.items():
  a,b,c=tuple('PB__'+i for i in methods)
  matched=k in ['PB128_128','PB512_512'];note='6 ranks, min Dev Brier'
  extras={};base='AuditPB__E2'+k
  if k=='PB512_512':
   extras=dict(GatedMix='PB__S10',ShrinkMix='PB__R7_ShrinkMix_512_512',ProductAND='PB__R8_Math512_ProductAND',R2Guard='PB__R8_Math512_R2Guard')
  if k=='PB512_128':extras['ShrinkMix']='PB__R7_ShrinkMix_512_128'
  if k!='PB512_512':extras['GatedMix']='PB__'+{'PB128_128':'QM00','PB128_512':'QM01','PB512_128':'QM10'}[k]
  for method in ['M3','M4']:
   if have(base+'_'+method):extras[method]=base+'_'+method
  if not matched:
   if have(base+'_M2'):
    b=base+'_M2';matched=True;note='matched Half, 6 ranks, min Dev Brier'
   else:note='historical half 8-rank dropout partition, Raw and Full 6 ranks. Exclude unmatched arm'
  add(View(k,k,'test',(a,b,c),extras,'main' if k=='PB512_512' else 'secondary',matched,note))
  if k in ('PB512_512','PB128_128') or all(('AuditOOD__E2'+k+'_M2_'+str(sd),'math391') in db for sd in SEEDS):
   mk='AuditOOD__E2'+k+'_'
   oo={method:mk+method for method in ['M3','M4'] if all((mk+method+'_'+str(sd),'math391') in db for sd in SEEDS)}
   ob=mk+'M2' if k in ('PB512_128','PB128_512') else b
   add(View(k+'_MATH391',k,'math391',(a,ob,c),oo,'sensitivity',matched,'R7 fixed MATH391 mask. Extension to E2 continuous weights is post hoc'))
 for teach in ['InternVL3','Qwen25VL']:
  b='R8EV'+teach+'__';k='EVADE_'+teach
  add(View(k,k,'test',tuple(b+s for s in ('Raw','Shrink050','SAIP')),dict(NoisyOR=b+'NoisyOR',R2Guard=b+'R2Guard'),'transfer',True,'R8 Train-standardized channels, final step 58'))
 for sp in ['test','unseen']:
  add(View('HM_Qwen25VL_'+sp,'HM_Qwen25VL',sp,tuple('R10HM__'+s for s in ('Raw','HalfSAIP','FullSAIP')),{},'transfer',True,'R10 weights'))
 for pair in ('InternVL25','InternVL3_14B'):
  stem='Audit'+pair+'__'
  if have(stem+'FullSAIP') and have(stem+'RawKD'):
   k='EVADE_'+pair
   add(View(k,k,'test',(stem+'RawKD',None,stem+'FullSAIP'),{},'repair',True,'E7 corrected OR24, endpoint comparison only. No matched Half'))
 if have('Q35rescored__SAIP_W50'):
  assert have('Q35rescored__Raw')
  k='EVADE_Qwen35_W50'
  add(View(k,k,'test',('Q35rescored__Raw',None,'Q35rescored__SAIP_W50'),dict(NoisyOR='Q35rescored__NoisyOR'),'retrospective',True,'E7 post hoc only. Original release failed, Raw 43 unique rate .994. Common evaluation with torch kernels. No matched Half'))
 return vx
def gates_table():return {r['setting']:r for r in table(D/'gate_audit.csv')}
def arm_metrics(db,v,metrics=METRICS):
 return np.array([[[float(db[v.uid(base,s),v.split][metric]) for metric in metrics] for s in SEEDS] for base in v.arms])
def complete(db,v,sp=None):
 return v.comparable and all((v.uid(base,s),sp or v.split) in db for base in v.arms for s in SEEDS)
def policy_map(v,g):
 rho=dict(M0=0.,M1=1.,M2=.5,M3=float(g['r_plain']),M4=float(g['r_prox']),M5=float(g['B']),M6=float(g['C']),M7=float(g['M7']))
 m={k:v.get(r) if r in DEL else v.extras.get(k) for k,r in rho.items()}
 for k,a in v.extras.items():
  if k not in rho:m[k]=a
 return rho,m

"""After observing the first E4 reversal, descriptive label-shift diagnostics.
All rows retained. Do not use to modify the primary estimand, settings or endpoints.
"""
from samples import *
from bootstrap import clustered_values
from datetime import datetime,timezone
def register():
 p=D/'stage_c/e4_shift_diagnostic.json'
 if not p.exists():
  dumpjson(p,dict(utc=str(datetime.now(timezone.utc)),scope='Post hoc after seeing LS11 PB vs MATH391 reversal, labels and partial LS01 logs. This is not a prespecified estimand and does not change family tests.',design='Report Raw uncalibrated Brier conditional on label for both teacher settings. Evaluate the identity B=(1-P)y0+Py1 with common prevalence 0.5 as well as observed. Symmetric decomposition of cross-cohort delta into prevalence and conditional components. No fitting. Also report Dev-fitted Platt sensitivity separately. All rows retained.'))
def main():
 checkref();db=recs();rows=[];diag=[]
 for scope in ('LS11','LS01'):
  tag='R6_Llama_'+('512_512' if scope=='LS11' else '128_512')
  data={}
  for sp in ('dev','test','math391'):
   y=yget('PB',sp);pr=y.mean()
   zs=[np.stack([zget(f'AuditPB__{scope}{s}_{j}',sp) for j in SEEDS]) for s in ('','Half')]
   error=np.stack([(expit(z)-y)**2 for z in zs])
   cal=np.stack([np.array([float(db[f'AuditPB__{scope}{s}_{j}',sp]['Platt_Brier']) for j in SEEDS]) for s in ('','Half')])
   for j,label in enumerate([41,42,43,'mean']):
    e=error[:,j] if j<3 else error.mean(1)
    diff=e[1]-e[0];a=diff[y==0].mean();b=diff[y==1].mean()
    assert abs(diff.mean()-((1-pr)*a+pr*b))<1.e-13
    data[label,sp]=(pr,a,b,diff.mean())
    r=dict(setting=tag,split=sp,seed=label,n=len(y),positive=int(y.sum()),positive_share=pr,direct=e[0].mean(),prox=e[1].mean(),delta=diff.mean(),conditional_0=a,conditional_1=b,weighted_0=(1-pr)*a,weighted_1=pr*b,delta_equal_prevalence=(a+b)/2,delta_platt=(cal[1,j]-cal[0,j] if j<3 else cal[1].mean()-cal[0].mean()),scope='post hoc diagnostic, no new hypothesis test')
    for t in (0,1):r.update({f'direct_y{t}':e[0,y==t].mean(),f'prox_y{t}':e[1,y==t].mean()})
    rows.append(r)
  for label in (41,42,43,'mean'):
   p,a,b,d=data[label,'test'];q,c,e,f=data[label,'math391']
   comp=(q-p)*((b-a)+(e-c))/2;cond=(c-a)*(1-(p+q)/2)+(e-b)*(p+q)/2
   assert abs(f-d-comp-cond)<1.e-13
   diag.append(dict(setting=tag,seed=label,delta_pb=d,delta_math391=f,change_math391_minus_pb=f-d,prevalence_component=comp,conditional_component=cond,identity_error=f-d-comp-cond))
   if label=='mean':print(diag[-1])
 dump('checks/e4_by_label.csv',rows);dump('checks/e4_shift_attribution.csv',diag)
if __name__=='__main__':
 register()
 if sys.argv[1:]!=['register']:main()

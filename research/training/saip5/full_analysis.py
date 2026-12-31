from analysis5 import *
from calibrate import cal
import importlib
sys.path.insert(0,'training/saip3')
import common3 as c
# Common Dev scores already collected on identical IDs.
assert list(c.ids)==[r['id'] for r in idx]
Q=np.zeros((11,500));Q[:7]=q
for stage in ('pilot','new'):
 ix,_,db=c.read(stage);z=c.pull(db,ix,512,role='overall')
 b=c.pull(db,ix,512,role='steps')
 Q[7,ix]=c.project(z,[a[-3:] for a in b])[1]
 Q[8,ix]=c.project(z,c.pull(db,ix,128,role='steps'))[1]
 Q[9,ix]=expit(np.array([min(a) for a in b])/3)
 Q[10,ix]=c.project(z,b)[4]
assert np.all(Q[1:]>0)
results=[];per={};rows=[]
for r in read(R/'E28_curves.csv'):
 k=int(r['method'][1:]);s=int(r['seed']);p=expit(raw(R/f'formal/KD_S{k}_{s}/full'/('step'+r['step'])/'dev.f32'))
 ref=Q[1 if k in (1,2,5) else 3];a=Q[k]
 results.append(dict(method=f'S{k}',seed=s,step=r['step'],selected=r['selected'],**desc(y,p,a,ref)))
 for name in (['best'] if r['selected']=='1' else [])+(['last'] if r['step']=='248' else []):
    per[k,s,name]=np.array([(a-y)**2,(p-a)**2,2*(p-a)*(a-y),(p-y)**2])
for mode in ('best','last'):
 for j,k in [(4,3),(4,5),(4,6),(5,3),(2,1),(4,7),(4,8),(4,9),(4,10),(5,2),(5,8)]:
    if not all((m,s,mode) in per for s in (41,42,43) for m in (j,k)):continue
    ds=np.array([per[j,s,mode]-per[k,s,mode] for s in [41,42,43]])
    a=paired(ds.mean(0),0)
    rows.append(dict(mode=mode,contrast=f'S{j}-S{k}',seed41=ds[0,-1].mean(),seed42=ds[1,-1].mean(),seed43=ds[2,-1].mean(),**a))
store('E28_terms',results);store('E28_diffs',rows)
did=[]
for mode in ['best','last']:
 if all((k,s,mode) in per for k in [2,4,5,8] for s in [41,42,43]):
    a=np.array([per[2,s,mode]-per[5,s,mode]-per[8,s,mode]+per[4,s,mode] for s in [41,42,43]])
    for j,n in enumerate(['teacher','imitation','cross','student']):
        vals=w@a[:,j].mean(0);lo,hi=np.quantile(vals[1:],[.025,.975])
        did.append(dict(mode=mode,term=n,seed41=a[0,j].mean(),seed42=a[1,j].mean(),seed43=a[2,j].mean(),mean=vals[0],lo=lo,hi=hi))
store('E31_dev_interaction',did)

from pathlib import Path
import numpy as np, csv,json,sys,hashlib
from scipy.special import expit,xlogy
sys.path.insert(0,'training/saip2')
from base import metric
from stats2 import draws
R=Path('results/saip_round5');P=Path('results/saip_round4');F=Path('results/math_track_c_final_closure')
def read(p):return list(csv.DictReader(p.open()))
def store(name,rows):
 if not rows:return
 tmp=R/(name+'.tmp')
 with tmp.open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 tmp.replace(R/(name+'.csv'))
def raw(f):
 a=np.fromfile(f,'f').astype(float);assert np.isfinite(a).all();return a
def ent(x):return -xlogy(x,x)-xlogy(1-x,1-x)
def desc(y,p,q,ref):
 t=(q-y)**2;m=(p-q)**2;c=2*(p-q)*(q-y);s=(p-y)**2
 np.testing.assert_allclose(s,t+m+c,atol=1e-12)
 a=np.clip(p,1e-15,1-1e-15)
 row=dict(n=len(p),teacher=t.mean(),imitation=m.mean(),cross=c.mean(),student=s.mean(),gap=(s-t).mean(),kl=(-ent(q)-q*np.log(a)-(1-q)*np.log1p(-a)).mean(),grad_abs_MAE=np.abs(p-q).mean(),grad_sq=m.mean(),grad_mean=(p-q).mean(),correction=(ref-q).mean(),corrected=(ref>q+1e-12).mean())
 for name,v in [('T',q),('S',p)]:
    row.update({name+'_'+k:x for k,x in metric(y,v).items() if k in ['AUROC','NLL','ECE']})
    row.update({name+'_'+k:x for k,x in zip('mean std entropy positive p05 p25 p50 p75 p95'.split(),[v.mean(),v.std(),ent(v).mean(),(v>=.5).mean(),*np.quantile(v,[.05,.25,.5,.75,.95])])})
 return row
idx=read(P/'dev_index.csv');y=np.array([int(r['label']) for r in idx]);length=np.array([int(r['steps']) for r in idx])
w=draws(np.array([r['group'] for r in idx]));w/=w.sum(1,keepdims=True)
q=np.zeros((7,500))
for r in read(P/'E25_teacher_dev.csv'):
 i=int(r['i']);assert int(r['y'])==y[i];q[int(r['model'][1]),i]=float(r['p'])
assert np.all(q[1:]>0)
train=read(P/'E25_targets.csv')
ann={r['id']:r['label'] for r in map(json.loads,open('results/math_prm800k_seed42/data/annotations.jsonl'))}
yt=np.array([ann.get(r['id'],-1) for r in train])
qt=np.array([[float(r[f'S{k}']) for r in train] for k in range(1,7)])
def path(g,k):return (P/'student' if g=='A' else R/g)/f'KD_S{k}_42/full'
def terms(p,k):
 a=q[k];return np.array([(a-y)**2,(p-a)**2,2*(p-a)*(a-y),(p-y)**2])
def paired(left,right):
 d=w@(left-right).T
 row={}
 for j,n in enumerate(['teacher','imitation','cross','student']):
    row[n],row[n+'_lo'],row[n+'_hi']=d[0,j],*np.quantile(d[1:,j],[.025,.975])
    row[n+'_p']=(1+sum(abs(d[1:,j]-d[0,j])>=abs(d[0,j])-1e-15))/len(d)
 return row
def run():
 rows=[];strata=[];pairs=[];fit=[];logs=[];pred=[];grad=[]
 for g,N,W in [('A',16,10),('B',16,1),('C',64,3),('D',128,5)]:
    curves={}
    for k in range(1 if g=='A' else 3,7):
        d=path(g,k)
        if not (d/'summary.json').exists():continue
        records=list(map(json.loads,open(d/'log.jsonl')))
        assert len(records)==N and not any(r['guard'] for r in records)
        assert [a['batch_sha256'] for a in records[:16]]==[a['batch_sha256'] for a in map(json.loads,open(path('A',3)/'log.jsonl'))]
        logs.extend(dict(schedule=g,**r) for r in records)
        curves[k]={}
        for step in range(0,N+1,N//4):
            cp=d/f'step{step}'
            f=cp/'dev.f32' if step else F/'dev/ZeroShot/dev.f32'
            assert hashlib.sha256(f.read_bytes()).hexdigest()==json.load(open(f.with_suffix('.json')))['sha']
            z=raw(f);p=expit(z);ref=q[1 if k in (1,2,5) else 3]
            meta=dict(schedule=g,method=f'S{k}',step=step,total=N,warm=W)
            curves[k][step]=terms(p,k)
            rows.append(dict(**meta,**desc(y,p,q[k],ref)))
            if g=='A' or step:
                pred.extend(dict(**meta,i=i,z=z[i],p=p[i],q=q[k,i],y=y[i]) for i in range(500))
            for name,u in [('y0',y==0),('y1',y==1),('1-5',length<=5),('6-10',(length>5)&(length<=10)),('11+',length>10)]:
                strata.append(dict(**meta,subset=name,**desc(y[u],p[u],q[k,u],ref[u])))
            f=cp/'fit/train.f32' if g!='A' else R/'Afit'/f'S{k}'/f'{step}.f32'
            if f.exists():
                a=expit(raw(f));u=yt>=0;fit.append(dict(**meta,full_mse=np.mean((a-qt[k-1])**2),**desc(yt[u],a[u],qt[k-1,u],qt[0 if k in (1,2,5) else 2,u])))
        best=min(range(N//4,N+1,N//4),key=lambda s:curves[k][s][-1].mean())
        curves[k]['best']=curves[k][best]
        for r in rows[-5:]:r['selected']=int(r['step']==best)
    for j,k in [(2,1),(4,3),(4,5),(4,6),(5,3)]:
        if not {j,k}<=curves.keys():continue
        for s in curves[j]:
            pairs.append(dict(schedule=g,contrast=f'S{j}-S{k}',step=s,**paired(curves[j][s],curves[k][s])))
        for label,u in [('all',y>=0),('y0',y==0),('y1',y==1)]:
            a=(q[k]-q[j])[u];grad.append(dict(schedule=g,contrast=f'S{j}-S{k}',subset=label,shared_logit_grad_change=a.mean(),abs_change=np.abs(a).mean(),positive=np.mean(a>1e-12),negative=np.mean(a< -1e-12)))
 for g in 'ABCD':
    for step in set(r['step'] for r in pairs if r['schedule']==g):
        sub=sorted([r for r in pairs if r['schedule']==g and r['step']==step],key=lambda r:r['student_p']);prev=0
        for j,r in enumerate(sub):prev=max(prev,min(1,r['student_p']*(len(sub)-j)));r['holm']=prev
 for name,a in zip(['E26_curve','E26_strata','E26_pairs','E27_fit','E27_log','E27_predictions','E26_grad'],[rows,strata,pairs,fit,logs,pred,grad]):store(name,a)
if __name__=='__main__':run()

from analysis5 import *
from base import splits,model
from sklearn.metrics import roc_auc_score
def cal(z,t,va):
 n=len(t);u=np.r_[z,va];labels=np.r_[t,np.zeros(len(va))]
 return dict(Raw=expit(va),**{m:model(u,labels,np.arange(n),np.arange(n,len(u)),m) for m in ['TS','Platt']})
def dev():
 a=[];ps=[];prs=[]
 for g in 'ABCD':
    for mode in ['fixed','fold_best']:
        fits={}
        for k in range(3,7):
            d=path(g,k)
            if not (d/'summary.json').exists():continue
            z=np.array([raw(p/'dev.f32') for p in sorted(d.glob('step*'),key=lambda p:int(p.name[4:]))])
            pred={m:np.zeros(500) for m in ['Raw','TS','Platt']}
            for f,(tr,va) in enumerate(splits(y,np.array([r['group'] for r in idx]))):
                best=3 if mode=='fixed' else np.argmin(((expit(z[:,tr])-y[tr])**2).mean(1))
                pp=cal(z[best,tr],y[tr],z[best,va])
                for m in pred:pred[m][va]=pp[m]
                for i in va:ps.append(dict(schedule=g,mode=mode,method='S'+str(k),i=i,fold=f,quarter=best+1,y=y[i],**{m:v[i] for m,v in pred.items()}))
            for m,v in pred.items():
                fits[k,m]=(v-y)**2
                a.append(dict(schedule=g,mode=mode,method='S'+str(k),cal=m,**metric(y,v)))
        for m in ['Raw','TS','Platt']:
            for k in [3,5,6]:
                if (4,m) in fits and (k,m) in fits:
                    diff=w@(fits[4,m]-fits[k,m]);lo,hi=np.quantile(diff[1:],[.025,.975])
                    prs.append(dict(schedule=g,mode=mode,cal=m,contrast='S4-S'+str(k),delta=diff[0],lo=lo,hi=hi))
 store('E29_oof',a);store('E29_oof_pairs',prs);store('E29_oof_predictions',ps)
if __name__=='__main__':dev()

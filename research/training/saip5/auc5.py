from pb import *
tables={}
def auc(z):
 ix=np.argsort(z,kind='stable')
 cuts=np.flatnonzero(np.r_[np.diff(z[ix])!=0,True])
 vals=[]
 for v in np.array_split(W,32):
    v=v[:,ix]
    tp=np.cumsum(v*Y[ix],axis=1)[:,cuts]
    fp=np.cumsum(v*(1-Y[ix]),axis=1)[:,cuts]
    vals.append(((fp-.5*np.diff(fp,axis=1,prepend=0))*np.diff(tp,axis=1,prepend=0)).sum(1)/(tp[:,-1]*fp[:,-1]))
 a=np.concatenate(vals)
 assert abs(roc_auc_score(Y,z)-a[0])<1e-10
 return a
for j in range(1,11):
 tables[j]=np.array([auc(raw(R/'pb/formal'/f'formal_S{j}_{s}.f32')) for s in (41,42,43)])
rows=[]
for j,k in [(4,3),(4,5),(4,6),(5,3),(2,1),(4,7),(4,8),(4,9),(4,10),(5,2),(5,8),(7,3),(8,3)]:
 d=tables[j]-tables[k];avg=d.mean(0);lo,hi=np.quantile(avg[1:],[.025,.975])
 p=(1+np.sum(abs(avg[1:]-avg[0])>=abs(avg[0])-1e-14))/len(avg)
 rows.append(dict(contrast=f'S{j}-S{k}',seed41=d[0,0],seed42=d[1,0],seed43=d[2,0],mean=avg[0],lo=lo,hi=hi,p=p))
prev=0
for i,r in enumerate(sorted(rows,key=lambda r:r['p'])):
 prev=max(prev,min(1,r['p']*(len(rows)-i)));r['holm13']=prev
store('E28_AUC',rows)
extra=[]
for k in [6,7,8,9,10]:
 for mode in ['Raw','Platt']:
    def mat(j):
        a=[]
        for s in (41,42,43):
            f=R/'pb/formal'/f'formal_S{j}_{s}.f32'
            z=raw(next(Path(x['folder']) for x in read(R/'formal_freeze.csv') if x['name']==f.stem)/'dev.f32')
            a.append((cal(z,y,raw(f))[mode]-Y)**2)
        return np.array(a)
    d=mat(k)-mat(3);v=W@d.mean(0);lo,hi=np.quantile(v[1:],[.025,.975])
    extra.append(dict(contrast=f'S{k}-S3',cal=mode,mean=v[0],lo=lo,hi=hi))
store('E28_secondary',extra)

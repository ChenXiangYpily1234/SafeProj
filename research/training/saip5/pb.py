from calibrate import *
sys.path.insert(0,'training/hm_saip_opcd')
from metrics import best_dev_threshold,macro_f1_at_threshold
from scipy.special import logit
from stats2 import boot
D=F/'blind'
assert hashlib.sha256((D/'labels.json').read_bytes()).hexdigest()==json.load(open(D/'manifest.json'))['labels']
Y=np.array(json.load(open(D/'labels.json'))['pb'],int)
assert len(Y)==3400
W=np.ones((2001,len(Y)),np.float64);rng=np.random.default_rng(42)
for k in (0,1):
 n=(Y==k).sum();W[1:,Y==k]=rng.multinomial(n,np.full(n,1/n),2000)
W/=len(Y)
def stats(p,t):
 a=metric(Y,p)
 a.update(F1_05=macro_f1_at_threshold(Y,p,.5),F1_dev=macro_f1_at_threshold(Y,p,t),threshold=t)
 return a
def evaluate(stage):
 records=[];pairs=[];pred=[];out={};per={};interaction=[];dev=[]
 for r in json.load(open(R/(stage+'_freeze.json'))):
    z=raw(Path(r['folder'])/'dev.f32');v=raw(R/'pb'/stage/(r['name']+'.f32'))
    assert len(v)==3400
    g=r['schedule'];k=int(r['method'][1:]);s=r['seed']
    dev.append(dict(schedule=g,method=r['method'],seed=s,step=r['step'],**metric(y,expit(z))))
    pp=cal(z,y,np.r_[z,v])
    for m,a in pp.items():
        p=a[500:];t=best_dev_threshold(y,a[:500])['threshold']
        records.append(dict(schedule=g,method=r['method'],seed=s,cal=m,**stats(p,t)))
        per[g,k,m,s]=p
        out.setdefault((g,k,m),[]).append(a)
    pred.extend(dict(name=r['name'],i=i,y=Y[i],z=v[i],**{m:p[i+500] for m,p in pp.items()}) for i in range(len(Y)))
 prefix='E29' if stage=='small' else 'E28'
 store(prefix+'_dev',dev)
 for (g,k,m),a in out.items():
    if len(a)==1:continue
    v=np.mean(a,0)
    records.append(dict(schedule=g,method=f'S{k}',seed='ensemble',cal=m,**stats(v[500:],best_dev_threshold(y,v[:500])['threshold'])))
    vals=[r for r in records if r['schedule']==g and r['method']==f'S{k}' and r['cal']==m and isinstance(r['seed'],int)]
    for label,fn in [('mean',np.mean),('sd',lambda x:np.std(x,ddof=1))]:
        records.append(dict(schedule=g,method=f'S{k}',seed=label,cal=m,**{u:fn([r[u] for r in vals]) for u in list(vals[0])[4:]}))
 for g in ('ABCD' if stage=='small' else ['formal']):
    for m in ['Raw','TS','Platt']:
        contrasts=[(4,3),(4,5),(4,6),(5,3)]
        if stage=='formal':contrasts.extend([(2,1),(4,7),(4,8),(4,9),(4,10),(5,2),(5,8)])
        seeds=[42] if stage=='small' else [41,42,43]
        loss={k:np.array([(per[g,k,m,s]-Y)**2 for s in seeds]) for k in set(sum(([a,b] for a,b in contrasts),[]))}
        sub=[]
        for j,k in contrasts:
            ds=loss[j]-loss[k];d=W@ds.mean(0)
            lo,hi=np.quantile(d[1:],[.025,.975])
            pv=(1+np.sum(abs(d[1:]-d[0])>=abs(d[0])-1e-14))/len(d)
            sub.append(dict(schedule=g,cal=m,contrast=f'S{j}-S{k}',delta=d[0],lo=lo,hi=hi,p=pv,seeds=len(ds),positive=sum(ds.mean(1)>0),sd=np.std(ds.mean(1),ddof=1) if len(ds)>1 else ''))
        prev=0.
        for i,r in enumerate(sorted(sub,key=lambda r:r['p'])):
            prev=max(prev,min(1,r['p']*(len(sub)-i)));r['holm']=prev
        pairs+=sub
        if stage=='formal':
            d=loss[2]-loss[5]-loss[8]+loss[4]
            v=W@d.mean(0);lo,hi=np.quantile(v[1:],[.025,.975])
            interaction.append(dict(cal=m,seed41=d[0].mean(),seed42=d[1].mean(),seed43=d[2].mean(),mean=v[0],lo=lo,hi=hi))
 store(prefix+'_pb',records);store(prefix+'_pairs',pairs);store(prefix+'_pred',pred);store('E31_interaction',interaction)
if __name__=='__main__':evaluate(sys.argv[1])

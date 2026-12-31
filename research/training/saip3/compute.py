"""Observed batch costs, diagnostic expected-risk matching and hindsight action frontiers."""
from scale import *

def envelope(cost,loss):
    # Lower convex envelope per example, then merge marginal savings across examples.
    start=np.zeros(3)
    moves=[]
    for c,l in zip(cost,loss):
        chain=[]
        for i in sorted(range(len(c)),key=lambda i:(c[i],l[i])):
            if chain and l[i]>=l[chain[-1]]:continue
            while len(chain)>1:
                a,b=chain[-2:]
                if (l[a]-l[b])*(c[i]-c[b])>(l[b]-l[i])*(c[b]-c[a]):break
                chain.pop()
            chain.append(i)
        j=chain[0]
        start+=[c[j],l[j],int(j==2)]
        for a,b in zip(chain,chain[1:]):
            dx=c[b]-c[a]
            dy=l[b]-l[a]
            moves.append((dy/dx,dx,dy,int(b==2)-int(a==2)))
    increments=[start]+[v[1:] for v in sorted(moves)]
    return np.cumsum(increments,axis=0)/len(cost)

def run(stage):
    ix,caps,db=read(stage)
    yy=y[ix]
    w=draws(group[ix]);w/=w.sum(1,keepdims=True)
    measured={};summary=[];matched=[];oracle=[];frontier=[];sampled=[]
    def register(method,cap,p,c):
        measured[method,cap]=(p,c)
        summary.append(dict(stage=stage,method=method,cap=cap,**metric(yy,p),**cost_metrics(c)))
    for cap in caps:
        z=pull(db,ix,cap,role='overall')
        b=pull(db,ix,cap,role='steps')
        q=expit(z/3)
        raw=np.array([cost_of(db,i,0,cap) for i in ix])
        register('Raw',cap,q,raw)
        for kind in ['Full','Last','Spaced3','Uncertain']:
            selected=[];costs=raw.copy()
            for j,i in enumerate(ix):
                n=steps[i]
                if kind=='Last':indices=[n-1]
                elif kind=='Spaced3':indices=np.unique(np.linspace(0,n-1,3).round().astype(int))
                elif kind=='Uncertain' and abs(q[j]-.5)>.15:indices=[]
                else:indices=np.arange(n)
                selected.append(b[j][indices])
                for idx in indices:costs[j]+=cost_of(db,i,idx+1,cap)
            register(kind,cap,project(z,selected)[1],costs)
    # Additional structural endpoint used in the budget-reversal comparison.
    for cap in [512,1024]:
        c=measured['Raw',128][1]+measured['Full',cap][1]-measured['Raw',cap][1]
        p=project(pull(db,ix,128,role='overall'),pull(db,ix,cap,role='steps'))[1]
        register('Y128_Steps',cap,p,c)
    if stage!='llama' and not '--skip-sampling' in sys.argv:
        sample='sample_new' if stage=='new' else 'sample'
        si,scaps,rep=read(sample);assert np.array_equal(si,ix)
        extra='sample_extra_new' if stage=='new' else 'sample_extra'
        ex,ec,ed=read(extra)
        assert ec==scaps and np.array_equal(ex,ix) and rep.keys().isdisjoint(ed)
        rep.update(ed)
        assert set(key[-1] for key in rep)==set(range(15))
        for cap in scaps:
            probs=expit(np.array([pull(rep,ix,cap,rep=r,role='overall') for r in range(15)])/3)
            for count in (3,5,7,9,11,13,15):
                costs=np.array([sum(cost_of(rep,i,0,cap,r) for r in range(count)) for i in ix])
                register('Vote'+str(count),cap,(probs[:count]>.5).mean(0),costs)
                register('Mean'+str(count),cap,probs[:count].mean(0),costs)
    def costs(c):
        return dict(tokens=c[:,0],prefill=c[:,1],total_tokens=c[:,0]+c[:,1],seconds=c[:,2:5].sum(1))
    for unit in ['tokens','seconds','prefill','total_tokens']:
        for (method,cap),(p,c) in measured.items():
            if method=='Raw' or method.startswith(('Vote','Mean')):continue
            target=costs(c)[unit].mean()
            for family in ['Raw','Vote3','Mean3','Vote5','Mean5','Vote15','Mean15','VoteAt512','MeanAt512']:
                options=sorted([(costs(C)[unit].mean(),k) for (m,k),(P,C) in measured.items() if m==family])
                if family.endswith('At512'):
                    options=sorted((costs(C)[unit].mean(),int(m[4:])) for (m,k),(P,C) in measured.items() if m.startswith(family[:4]) and k==512)
                if not options:continue
                left=[m for m in options if m[0]<=target+1e-9]
                if not left:continue
                lo=left[-1]
                hi=next((m for m in options if m[0]>=target),lo)
                frac=(target-lo[0])/(hi[0]-lo[0]) if hi[0]>lo[0] else 0.
                frac=np.clip(frac,0,1)
                def get(key):
                    return measured[family[:4]+str(key),512] if family.endswith('At512') else measured[family,key]
                ref1,c1=get(lo[1])
                ref2,c2=get(hi[1])
                loss=(1-frac)*(ref1-yy)**2+frac*(ref2-yy)**2
                adv=w@(loss-(p-yy)**2)
                lower,upper=bounds(adv)
                actual=lo[0]+frac*(hi[0]-lo[0])
                matched.append(dict(stage=stage,method=method,cap=cap,reference=family,unit=unit,
                          target=target,actual=actual,equal=abs(target-actual)<1e-6,low_cap=lo[1],high_cap=hi[1],
                          high_rate=frac,brier=np.mean((p-yy)**2),ref_brier=loss.mean(),gain=adv[0],lo=lower,hi=upper))
    # Continue reuses the initial reasoning prefix, plus the initial verdict reading.
    accept,init=measured['Raw',128]
    for long in [512,1024,2048]:
        if long not in caps:continue
        cont,cc=measured['Raw',long]
        cc=cc.copy();cc[:,4]+=init[:,4]
        for kind,cap in [('Full',128),('Last',128),('Spaced3',128),('Y128_Steps',512)]:
            verify,vc=measured[kind,cap]
            loss=(np.column_stack([accept,cont,verify])-yy[:,None])**2
            for unit in ['tokens','seconds','total_tokens']:
                C=np.column_stack([costs(c)[unit] for c in [init,cc,vc]])
                scale=max(1e-9,C[:,1].mean()-C[:,0].mean())
                paths={}
                for n in [2,3]:
                    curve=[]
                    for lam in np.r_[0.,np.logspace(-5,3,161),1e9]:
                        obj=loss[:,:n]+lam*C[:,:n]/scale
                        pick=obj.argmin(1)
                        s=np.arange(len(ix)),pick
                        risk=loss[s].mean();cost=C[s].mean()
                        curve.append([cost,risk,np.mean(pick==2)])
                        if lam in [0.,.001,.01,.1,1.] or len(curve)%10==0:
                            oracle.append(dict(stage=stage,unit=unit,long=long,verify=kind,steps=cap,actions=n,lam=lam/scale,
                                               cost=cost,risk=risk,accept=np.mean(pick==0),cont=np.mean(pick==1),verification=np.mean(pick==2)))
                    paths[n]=envelope(C[:,:n],loss[:,:n])
                for share in [.25,.50,.75,1.]:
                    target=C[:,0].mean()+share*scale
                    def point(n,j):
                        c=paths[n]
                        return np.interp(target,c[:,0],c[:,j])
                    frontier.append(dict(stage=stage,unit=unit,long=long,verify=kind,steps=cap,share=share,cost_budget=target,
                        risk_AC=point(2,1),risk_ACV=point(3,1),gain=point(2,1)-point(3,1),verification=point(3,2)))
    for name,rows in [('cost',summary),('matched',matched),('oracle',oracle),('frontier',frontier)]:
        save(stage+'_'+name,rows)
if __name__=='__main__':
    for stage in sys.argv[1:]:
        if not stage.startswith('--'):run(stage)

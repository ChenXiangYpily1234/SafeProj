from common3 import *
from stats2 import holm

def cost_of(db,i,j,cap,rep=0):
    a=db[i,j,cap,rep]
    return np.array([a['tokens'],a['prompt'],a['prefill_sec'],a['decode_sec'],a['answer_sec'],1,a['limit']])

def cost_metrics(c):
    means=c.mean(0)
    total=c[:,2:5].sum()
    return dict(generated=means[0],prefill=means[1],gpu_s=total/len(c),gpu_total=total,
                prefill_s=means[2],decode_s=means[3],answer_s=means[4],calls=means[5],
                limit=means[6]/means[5],natural=1-means[6]/means[5],
                calls_per_s=c[:,5].sum()/total,trajectories_per_s=len(c)/total)

def run(stage):
    ix,caps,db=read(stage)
    yy=y[ix];g=group[ix]
    scores=[];interaction=[];pairs=[];local=[];rows=[];decomp=[];out=[]
    pred={};w=draws(g);w/=w.sum(1,keepdims=True)
    calculations={}
    for cap in caps:
        z=pull(db,ix,cap,role='overall')
        b=pull(db,ix,cap,role='steps')
        raw=expit(z/3)
        rc=np.array([cost_of(db,i,0,cap) for i in ix])
        sc=np.array([sum(cost_of(db,i,j,cap) for j in range(1,steps[i]+1)) for i in ix])
        calculations[cap]=(z,b,rc,sc)
        loc=locate(ix,z,b,stage,cap)
        local+=local_summary(loc);rows+=loc
        q,p,k,hard,mix=project(z,b)
        C=controls(q,p,yy,g)
        for method,pr,c in [('Raw',q,rc),('StepsOnly',expit(np.array(list(map(min,b)))/3),sc),
                            ('SAIP',p,rc+sc),('Mix',mix,rc+sc),('Hard',hard,rc+sc),
                            ('PlattRaw',C['PlattRaw'],rc),('PlattSAIP',C['PlattSAIP'],rc+sc),
                            ('MeanMatched',C['MeanMatched'],rc)]:
            scores.append(dict(stage=stage,cap=cap,method=method,n=len(ix),groups=len(set(g)),**metric(yy,pr),
                         **cost_metrics(c),conflict=np.mean(k>0),active=k.mean(),limit_overall=rc[:,6].mean(),
                         limit_step=sc[:,6].sum()/sc[:,5].sum(),forced_suffix=1.))
        decomp.append(dict(stage=stage,cap=cap,**breakdown(yy,q,p,g)))
        for l,i in enumerate(ix):
            out.append(dict(stage=stage,cap=cap,i=i,group=g[l],label=yy[l],raw=q[l],saip=p[l],k=k[l],
                        overall_tokens=rc[l,0],step_tokens=sc[l,0],overall_limit=rc[l,6],step_limits=sc[l,6]))
    for a in caps:
        z,_,rc,_=calculations[a]
        for bcap in caps:
            _,b,_,sc=calculations[bcap]
            q,p,k,hard,mix=project(z,b)
            pred[a,bcap]=p
            v=breakdown(yy,q,p,g)
            C=controls(q,p,yy,g)
            interaction.append(dict(stage=stage,BY=a,BR=bcap,**v,**metric(yy,p),**cost_metrics(rc+sc),
                 raw_brier=np.mean((q-yy)**2),hard_brier=np.mean((hard-yy)**2),mix_brier=np.mean((mix-yy)**2),
                 meanmatched_brier=np.mean((C['MeanMatched']-yy)**2),platt_raw_brier=np.mean((C['PlattRaw']-yy)**2),
                 platt_saip_brier=np.mean((C['PlattSAIP']-yy)**2)))
    def gain(a,b):
        return (expit(calculations[a][0]/3)-yy)**2-(pred[a,b]-yy)**2
    def test(name,u):
        v=w@u
        l,h=bounds(v)
        pv=(1+np.sum(np.abs(v[1:]-v[0])>=abs(v[0])-1e-12))/len(v)
        pairs.append(dict(stage=stage,comparison=name,metric='Brier',gain=v[0],lo=l,hi=h,p=pv))
    for r in [512,1024]:
        test(f'reversal_{r}',gain(128,r)-gain(r,128))
        test(f'raise_steps_Y128_{r}',gain(128,r)-gain(128,128))
        test(f'raise_Y_R128_{r}',gain(r,128)-gain(128,128))
        test(f'diag_change_{r}',gain(r,r)-gain(128,128))
        test(f'interaction_{r}',gain(128,r)-gain(128,128)-gain(r,r)+gain(r,128))
        test(f'versus_raw_long_{r}',(expit(calculations[r][0]/3)-yy)**2-(pred[128,r]-yy)**2)
        test(f'versus_mix_{r}',(project(calculations[128][0],calculations[r][1])[-1]-yy)**2-(pred[128,r]-yy)**2)
    holm(pairs)
    for name,r in [('scaling',scores),('matrix',interaction),('pairs',pairs),('decomp',decomp),('loc',local),('steps',rows),('targets',out)]:
        save(stage+'_'+name,r)
    print(stage,len(ix),len(set(g)),flush=True)
    for r in decomp:print(r['cap'],*(round(r[k],4) for k in ['bias','systematic','covariance','cost','gain']),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)

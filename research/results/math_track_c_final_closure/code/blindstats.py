from freeze import *
from gate import locked_models
import paired_eval as pe
D=OUT/'blind'
def measure(z,t,y,bucket,V):
 p=expit(z)
 def chunk(w):
    auc,ap,r5,r10=fixed_rank(p,w,y)
    n=w.sum(1)
    def f(th):
        tp=w@((p>=th)*y);tn=w@((p<th)*(1-y));e=n-tp-tn
        return tp/np.maximum(1,2*tp+e)+tn/np.maximum(1,2*tn+e)
    br=w@((p-y)**2)/n
    ece=np.abs(w@((p-y)[:,None]*np.eye(15)[np.minimum(14,(p*15).astype(int))])).sum(1)/n
    buckets=[fixed_rank(p[bucket==j],w[:,bucket==j],y[bucket==j])[0] for j in range(3)]
    return np.column_stack([auc,ap,f(.5),f(t),r5,r10,br,ece,*buckets])
 return np.vstack([chunk(w) for w in np.array_split(V,16)])
def process():
 models=locked_models();done=read(D/'complete.json')
 meta=read(D/'manifest.json');assert sha(D/'labels.json')==meta['labels']
 labels=read(D/'labels.json')
 y=np.array(labels['pb'],int);mathy=np.array(labels['math'],int).reshape(500,8)
 bucket=np.digitize([len(x['steps']) for x in rows(D/'inputs.jsonl')[:3400]],[6,11])
 V=np.ones((2001,3400),dtype=np.int32);rng=np.random.default_rng(42)
 for k in (0,1):
    n=(y==k).sum();V[1:,y==k]=rng.multinomial(n,np.full(n,1/n),2000)
 M=np.vstack([np.ones(500),np.random.default_rng(42).multinomial(500,np.full(500,.002),2000)])/500
 for task,metrics in [('pb',keys[:8]+keys[9:12]),('math',('bon8',))]:
    records=[];tables={};summary={};tests=[]
    for method,names in specs().items():
        rec=[];samples=[]
        for name in names:
            folder=D/name;info=read(folder/'metrics.json')
            assert sha(folder/'metrics.json')==done[name] and sha(folder/'scores.f32')==info['sha']
            z=np.fromfile(folder/'scores.f32','f').astype(float)
            t=models[name]['threshold']
            if task=='pb':
                z=z[:3400];s=measure(z,t,y,bucket,V)
                assert abs(s[0,0]-roc_auc_score(y,z))<1e-9
            else:
                z=z[3400:];p=expit(z.reshape(500,8));mask=p==p.max(1,keepdims=True)
                credit=(mathy*mask).sum(1)/mask.sum(1)
                s=(M@credit)[:,None]
                unique(folder/'credit.f64',credit.tobytes())
            assert qa(z)==info[task]
            samples.append(s)
            rec.append(dict(name=name,threshold=t,**dict(zip(metrics,map(float,s[0]))),**qa(z)))
        records.extend(rec);tables[method]=np.mean(samples,0);summary[method]=describe(rec,metrics+('unique_rate','grid_rate'))
        print(task,method,summary[method][metrics[0]],flush=True)
    pe.keys=metrics
    for a,b0 in pairs():tests.extend(contrast(tables,a,b0,task,dict.fromkeys(tables,'frozen')))
    for key in metrics:
        f=[x for x in tests if x['metric']==key];holm(f,'holm10')
        for side in ['KD_','OP_']:holm([r for r in f if r['candidate'].startswith(side) and not (side=='KD_' and r['baseline'].startswith('OP_'))],'holm_family')
    for r in tests:r.setdefault('holm_family',r['p'])
    write_csv(task+'_selected.csv',records);write_csv(task+'_paired.csv',tests)
    aux=dict(first=float(mathy[:,0].mean()),oracle=float(mathy.max(1).mean())) if task=='math' else dict(buckets=np.bincount(bucket).tolist(),positive=int(y.sum()))
    save(OUT/(task+'_summary.json'),dict(summary=summary,selected=records,tests=tests,aux=aux))
if __name__=='__main__':process()

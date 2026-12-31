from paired_eval import *
from shared import *
W=weights()
def assess(p,z,t=None,boot=False):
 if t is None:t=best_dev_threshold(Y,p)['threshold']
 q=rp.buckets(D,p,Y)
 data=q['all'].copy()
 data['macro_f1_at_tstar']=macro_f1_at_threshold(Y,p,t)
 data.update({k:q[s]['auroc'] for k,s in zip(keys[9:12],BINS[1:])})
 data['auc_centered']=float(roc_auc_score(Y,debias(z,W[:1,mapping])[0]))
 return dict(threshold=t,**{k:data[k] for k in keys},**qa(z)),(evaluate(z,p,t,W) if boot else None)
def loadscore(folder):
 z=np.fromfile(folder/'dev.f32','f').astype(float)
 assert z.size==500 and sha(folder/'dev.f32')==read(folder/'dev.json')['sha']
 return expit(z),z
def refs():
 cost=read(OUT/'runs/ref/cost.json')
 assert not cost['exit']
 reports={}
 for name in REF:
    r,_=assess(*loadscore(loc(name)))
    r['gpu_h']=read(loc(name)/'cost.json')['wall']/450
    reports[name]=r
    print(name,r)
 save(OUT/'references.json',dict(complete=True,models=reports,total_gpu_h=cost['launcher_gpu_h']))
if __name__=='__main__':refs()

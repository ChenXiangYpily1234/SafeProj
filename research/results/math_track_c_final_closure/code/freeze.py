from devreport import *
from scipy.special import logit
def specs():
 return {**{name:[name] for name in REF},**{m:[variant(m,s) for s in SEEDS] for m in ['OP_'+a for a in OP.values()]+['KD_'+a for a in DIRECT]}}
def pairs():
 for m,l in [('OP_',OP.values()),('KD_',DIRECT)]:
    for r in ['ZeroShot']+[m+n for n in l if n!='SAIP_Unnorm']:yield m+'SAIP_Unnorm',r
 yield 'KD_SAIP_Unnorm','OP_SAIP_Unnorm'
def describe(rec,metrics):
 return {k:dict(mean=float(np.mean(a)),sd=float(np.std(a,ddof=1)) if len(a)>1 else None,values=list(map(float,a))) for k in metrics for a in [[q[k] for q in rec]]}
def run():
 source_gate()
 assert not read(OUT/'runs/kd/cost.json')['exit']
 models={};curves=[];result={};draws={};ensembles={};qcs=[];orders={}
 old=read(OUT/'opcd_pins.json')
 for method,names in specs().items():
    scores=[];samples=[];rec=[]
    for name in names:
        if name in REF:
            p,z=loadscore(loc(name));info=dict(folder=None,threshold=read(OUT/'references.json')['models'][name]['threshold'],step=0)
        elif name in old:
            info=old[name];d=Path(info['folder'])/'dev'
            assert sha(d/'ordered.jsonl')==info['scores_sha']
            src=rows(d/'ordered.jsonl');assert [r['id'] for r in src]==ids
            p=np.array([r['prob'] for r in src]);z=np.array([r['logit_fp32'] for r in src])
        else:
            f=loc(name)/'full';seed=int(name[-2:])
            summ=read(f/'summary.json');assert summ['steps']==248 and summ['reason'] is None
            assert summ['order']==sig(list(map(sig,batches(seed))))
            orders[seed]=summ['order']
            local=[]
            for step in [62,124,186,248]:
                a,_=assess(*loadscore(f/f'step{step}'));local.append(dict(name=name,step=step,**a))
            best=min(local,key=lambda a:(a['brier'],a['step']))
            for a in local:curves.append(dict(**a,selected=a is best))
            cp=f/('step'+str(best['step']));p,z=loadscore(cp)
            info=dict(folder=str(cp),adapter_sha=read(cp/'weights.json')['adapter'],threshold=best['threshold'],step=best['step'])
            assert checksum(cp/'adapter_model.safetensors')==info['adapter_sha']
        assert abs(best_dev_threshold(Y,p)['threshold']-info['threshold'])<1e-14
        q,dr=assess(p,z,info['threshold'],True)
        rec.append(q);scores.append(p);samples.append(dr)
        models[name]=info;qcs.append(dict(name=name,**q))
    result[method]=describe(rec,keys);draws[method]=np.mean(samples,0)
    if len(names)>1:
        avg=np.mean(scores,axis=0)
        ensembles[method]=best_dev_threshold(Y,avg)
 assert len(models)==29 and len(ensembles)==9
 contrasts=[]
 for a,b in pairs():contrasts.extend(contrast(draws,a,b,'Dev',dict.fromkeys(draws,'fixed')))
 for key in keys:
    family=[r for r in contrasts if r['metric']==key]
    holm(family,'holm10')
    for side in ['KD_','OP_']:
        holm([r for r in family if r['candidate'].startswith(side) and not (side=='KD_' and r['baseline'].startswith('OP_'))],'holm_family')
 for c in contrasts:c.setdefault('holm_family',c['p'])
 write_csv('dev_curves.csv',curves);write_csv('dev_selected.csv',qcs);write_csv('dev_paired.csv',contrasts)
 save(OUT/'dev_summary.json',dict(summary=result,tests=contrasts,selected=qcs,order_hashes=orders))
 f=OUT/'all_frozen_dev_thresholds.json'
 save(f,dict(models=models,ensemble_mean_probability=ensembles,selection='minimum Dev Brier, earlier step on ties',threshold='argmax PRM Dev macro F1, lowest tie',dev_sha=sha(OUT/'dev_summary.json'),eval_sha=sha(L),spec=specs(),NoisyOR='Collapse @ step 10, seeds 41/42/43. No test weight.'))
 save(OUT/'freeze.lock.json',dict(sha=sha(f),at=time.time(),count=29))
 print('frozen',sha(f),[(q['name'],q['unique_rate'],q['grid_hits']) for q in qcs if not q['passed']])
if __name__=='__main__':run()

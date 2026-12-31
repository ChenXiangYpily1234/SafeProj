"""Validate and summarize saved PB and separate PRM dev logits on CPU."""
from pathlib import Path
import csv, json, io, os
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from anchors import HERE as O, R, B, L, sha, lines, load, table, verify_data, pb_metrics

def new(p,body):
    if p.exists():
        assert p.read_bytes()==body, f'Output differs, refusing to replace {p}'
        return
    with p.open('xb') as f:
        f.write(body)
def save(p,data):
    new(p,(json.dumps(data,allow_nan=False,indent=2,ensure_ascii=False)+'\n').encode())

def platt(z,y):
    # Same 2-parameter calibration as results/round7_shrinkage_closure/lock.py fit(z)[2].
    def f(ab):
        a,b=ab
        u=a*z+b
        e=expit(u)-y
        return (np.logaddexp(0,u)-y*u).sum(),np.array([e@z,e.sum()])
    r=minimize(f,[1e-6,0],jac=True,bounds=[(1e-6,100),(None,None)],method='L-BFGS-B',
               options=dict(maxiter=1000,ftol=1e-12))
    assert r.success or np.linalg.norm(f(r.x)[1])<1e-4,r
    return [float(x) for x in r.x]

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    anchors=load(O/'anchors.json')
    protocol=load(O/'protocol.json')
    hit=load(O/'evade_prefix_hit.json')
    scores=load(O/'inference_complete.json')
    for record in (anchors['input_sha256'],protocol['sources'],scores['environment']['sources']):
        for path,h in record.items():
            sha(Path(path),h)
    y,buckets,dy,pb,dev,_=verify_data()
    assert pb==anchors['protocol']['pb'] and dev==anchors['protocol']['dev']
    print('Original evaluator',L/'blindgpu.py','\nOriginal metrics',L/'stats.py')
    print('ProcessBench',pb,'\nPRM dev',dev)
    for name,ref in anchors['anchors'].items():
        print(name,ref['latex'],'seeds 41-43, PASS')
    ids={}
    for split,items in [('dev',table(R/'saip_round3/dev_index.csv')),('pb',lines(B/'inputs.jsonl')[:3400])]:
        rec=protocol[split]
        sha(Path(rec['path']),rec['sha256'])
        ids[split]=[r['id'] for r in items]
        with np.load(rec['path'],allow_pickle=False) as tokens:
            assert tokens['ids'].tolist()==ids[split] and len(set(ids[split]))==rec['n']
    assert set(ids['dev']).isdisjoint(ids['pb'])
    results={}
    for i,(role,label) in enumerate([('frozen_teacher','Frozen teacher'),('zero_shot_student','Zero-shot student')]):
        src=scores['results'][role]
        assert src['model']==protocol['pair'][i]['path']
        z={}
        for split in ('dev','pb'):
            v=src[split]
            sha(Path(v['path']),v['sha256'])
            vec=np.load(v['path'],allow_pickle=False)
            assert vec.dtype==np.float32 and vec.shape==(len(ids[split]),) and np.isfinite(vec).all()
            z[split]=vec.astype(np.float64)
        a,b=platt(z['dev'],dy)
        p=expit(z['pb'])
        q=expit(a*z['pb']+b)
        for arr in (p,q):
            assert np.isfinite(arr).all() and 0<=arr.min()<=arr.max()<=1
        raw=pb_metrics(y,p,0.5,buckets)
        metrics=dict(n=len(y),auroc=raw['auroc'],auroc_percent=raw['auroc']*100,
                     brier=raw['brier'],ece_15_equal_width=raw['ece_15_equal_width'],
                     platt_brier=float(np.mean((q-y)**2)),platt_dev=dict(a=a,b=b,n=len(dy)),
                     min_probability=float(p.min()),max_probability=float(p.max()))
        text=io.StringIO()
        w=csv.writer(text,lineterminator='\n')
        w.writerow(['id','label','logit_yes_minus_no','probability','platt_probability'])
        w.writerows(zip(ids['pb'],y,z['pb'],p,q,strict=True))
        path=O/f'{role}.csv'
        new(path,text.getvalue().encode())
        back=table(path)
        assert [r['id'] for r in back]==ids['pb']
        for key,arr in [('label',y),('logit_yes_minus_no',z['pb']),('probability',p),('platt_probability',q)]:
            assert np.array_equal([float(r[key]) for r in back],arr)
        latex=f"{label} & {metrics['auroc_percent']:.2f} & {metrics['brier']:.4f} "+chr(92)*2
        results[label]=dict(**metrics,latex=latex,csv=str(path),csv_sha256=sha(path),scores=src,
                            checks=dict(finite=True,in_range=True,ids_order_labels_exact=True,csv_roundtrip=True))
        print(latex,'Platt Brier',metrics['platt_brier'],'ECE',metrics['ece_15_equal_width'])
    print('Table 17',hit['latex_fill'])
    attempts=[load(p) for p in sorted(O.glob('qs_job*.json'))]
    receipt=next((r for r in attempts if f"-{r['trial_id']}-" in scores['environment']['host']),None)
    report=dict(status='COMPUTED_FROM_SAVED_SCORES',source='New single-GPU forward passes, frozen base checkpoints only',
                task='Table 3, Llama-3.1-8B-Instruct to Llama-3.2-3B-Instruct',qs=receipt,
                inference=scores['environment'],results=results,protocol=protocol,qs_attempts=attempts,
                retry_note='Trial 2710649 stopped before any scoring due to a torchao import failure. The successful BF16 run disabled only this optional quantization integration.',
                evaluation=dict(temperature=1.0,probability='scipy.special.expit(float64(float32(Yes - No)))',
                    auroc='rank probabilities with half credit for ties; scale 100',brier='mean((p - label)^2)',
                    ece='15 equal-width bins; bin=min(14,int(15*p))',
                    platt='Additional diagnostic only. Fit slope and intercept by bounded logistic NLL on 500 PRM dev examples only, then apply to PB.',
                    platt_reference=str(R/'round7_shrinkage_closure/lock.py'),platt_reference_sha256=sha(R/'round7_shrinkage_closure/lock.py'),
                    cache='No matching 3400-row Llama teacher or zero-shot cache. Archived PRM teacher draft scores do not use the blind direct protocol.',
                    prompt_note='The blind script uses the student chat template for both references. 128 is a teacher draft generation limit outside the blind scoring path. The original dynamic date was reconstructed from timestamps.'),
                anchor_audit=anchors,table17=dict(path=str(O/'evade_prefix_hit.json'),prefix_hit_percent=hit['prefix_hit_percent'],
                    definition=hit['definition'],all_anchors_match=hit['all_anchors_match']),
                scripts={str(p):sha(p) for p in [O/f for f in ('prepare.py','anchors.py','forward.py','env.sh','run.sh','run_bf16.sh','bf16_entry.py','finish.py','recompute_evade_prefix_hit.py')]})
    save(O/'summary.json',report)
    old=O.parents[1]/'audit_missing_table_cells.json'
    if old.is_file():
        saved=load(old)['items']
        assert [d['item'] for d in saved]==[1,2,3,4]
        checks=load(O/'appendix_checks.json')
        saved[1]['exact_from_scores']=checks['table9']
        saved[1]['protocol']['ddof']=1
        saved[2]['verification']=checks['table12']
        items=[dict(item=1,paper_location=saved[0]['paper_location'],status=report['status'],results=results,summary=str(O/'summary.json'),protocol=report['evaluation'],anchors=anchors['anchors']),*saved[1:3],dict(item=4,**hit)]
        save(O/'audit_missing_table_cells_completed.json',dict(items=items,previous_read_only_audit=str(old),previous_sha256=sha(old),
            final_summary=dict(computed_or_found=[1,2,3,4],training_started=False,existing_experiment_files_modified=False)))
if __name__=='__main__':
    main()

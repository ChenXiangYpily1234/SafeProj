from common_b import *
SHARED=OUT/'shared';SHARED.mkdir(exist_ok=True)
route=os.environ.get('ROUTE','A')
L=HERE/'evaluator_c.py'
VETO='sigmoid(min(step_logits)/T + (1-(step-1)/(total-1))*stopgrad(student_logit))'
ALIAS={k:route+'_'+name for k,name in zip('VULRNP',['M05_Veto','M06_SAIP_Unnorm','M06_SAIP_LenNorm','M01_Vanilla_OPCD','M02_NoisyOR_OPCD','M03_ProductAND_OPCD'])}
ORDER=tuple(ALIAS)
BINS=('all','1-5','6-10','11+')
ARCHIVE=ROOT/'results/math_prm800k_128t_seed42'
GRAPH_PROOF=ROOT/'results/math_prm800k_128t_pairwise/runtime/accepted.json'
def root(seed):
    return OUT/f'seed{seed}'
def dest(seed,m):return root(seed)/ALIAS[m]
def allowed(seed,m):
    assert route=='C'
    if seed==42 and m in 'VUL':return True
    if seed==42 and m=='R' and (root(42)/'collapse_V.json').exists():return True
    ch=read(OUT/'champion.json')['winner']
    assert ch and ch['route']==route and seed in (41,42,43) and (m in 'RNP' or (seed!=42 and m in ('V',ch['variant'])))
    return True
CACHE=OUT.parent/'math_prm800k_3routes_eval/C_cache'
def source_gate():
    a=read(OUT/'track_c_waiver.json')
    assert a['passed'] and all(sha(CACHE/name/'scores.jsonl')==a['cache'][name]['sha256'] for name in ('dev','train'))
def inputs(seed,m):
    assert allowed(seed,m)
    source_gate()

    tmp=read(OUT/'selection_protocol.json')['plans'][route]['T']
    d=load('train');raw=rows(CACHE/'train/scores.jsonl');targets=[]
    p=SHARED/'projections_c.jsonl';c=CACHE/'train/scores.jsonl'
    for r,x,q in zip(d,raw,rows(p),strict=True):
        assert r['id']==x['id']==q['id']
        if m in 'VULR':v=q[{'V':'weak','R':'raw'}.get(m,m)]/tmp
        else:
            z=[s/tmp for s in x['steps']]
            if m=='P':v=-math.log(math.expm1(sum(math.log1p(math.exp(-u)) for u in z)))
            else:v=math.log(math.expm1(24/len(z)*sum(math.log1p(math.exp(u)) for u in z)))
        targets.append(v)
    return d,targets,sig([sha(p),sha(c),tmp,route])
def frozen():
    import evaluator_c as evaluator
    assert Path(evaluator.__file__).resolve()==L and evaluator.END==SUFFIX
    return evaluator
def endpoint(t):
    ids=t.encode(SUFFIX,add_special_tokens=False)
    assert ids==[151668,27,9217,397]
    for w,token in [('Yes',9454),('No',2753)]:
        assert t.encode(w,add_special_tokens=False)==[token]
        assert t.encode(SUFFIX+w,add_special_tokens=False)==ids+[token]
    return ids
def verdict_ids(t,prefix,diag):
    return prefix+diag+endpoint(t)
def eventcost(directory):
    d=read(directory/'cost.json')
    return d['launcher_gpu_h']

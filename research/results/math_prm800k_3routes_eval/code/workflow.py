from common_b import *
SHARED=OUT/'shared';SHARED.mkdir(exist_ok=True)
route=os.environ.get('ROUTE','A')
L=HERE/'evaluator.py'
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
    if seed==42 and m in 'VUL':return True
    ch=read(OUT/'champion.json')['winner']
    assert ch and ch['route']==route and seed in (41,42,43) and (m in 'RNP' or (seed!=42 and m in ('V',ch['variant'])))
    return True
def source_gate():
    assert sha(ARCHIVE/'train_cache_audit.json')==sha(K/'train_audit.json')=='6e54a7853ae6f13da6c39ed09bb58556dc8a2efafde6620aaebf052d25894b85'
    assert sha(ARCHIVE/'code/train_math.py')=='2b0d41f93115bf48e960d6ed5446f6d8ac120a94d5b793b9f3bdca468bd3c407'
    assert sha(K/'train.jsonl')=='7c6419b680362f30236fbb86d249567cdb11d17d188bf784ecc4eed66c9a43c7'
    graph=read(GRAPH_PROOF)
    assert graph['passed'] and graph['weights_equal'] and graph['states_rng_tokens_equal']
    assert graph['engine']==sha(HERE/'graph_engine.py')=='0739fc955533c91a83c8e4539af770764c87e6849264634bf6a8fb540809f6dc'
    d=read(K/'train_audit.json')
    assert set(d['criteria'])=={'coverage','grid_zero','finite_and_fp32','both_signs'} and d['passed'] and all(d['criteria'].values()) and d['active_temperature']==4 and d['alpha']==.75
    assert sha(K/'recipe.json')==d['recipe'] and d['protocol']['dev_cache']==sha(V/'b128/dev.jsonl')
    assert sha(K/'targets_T4.jsonl')==d['targets_sha256'] and sha(K/'train.jsonl')==d['train_sha256']
    assert sha(K/'shards.sha256.json')==d['shards_sha256']
    return d
def inputs(seed,m):
    assert allowed(seed,m)
    source_gate()
    assert route in ('A','B')
    tmp=read(OUT/'selection_protocol.json')['plans'][route]['T']
    d=load('train');raw=rows(K/'train.jsonl');targets=[]
    p=SHARED/'projections.jsonl';c=SHARED/'diagnostics.jsonl'
    for r,x,q,ch in zip(d,raw,rows(p),rows(c),strict=True):
        assert r['id']==x['id']==q['id']
        if m in 'VULR':v=q[{'V':'weak','R':'raw'}.get(m,m)]/tmp
        else:
            z=[s/tmp for s in x['steps']]
            if m=='P':v=-math.log(math.expm1(sum(math.log1p(math.exp(-u)) for u in z)))
            else:v=math.log(math.expm1(24/len(z)*sum(math.log1p(math.exp(u)) for u in z)))
        targets.append(v)
        if route=='B' and m!='R':
            active=q[m+'_active'] if m in 'UL' else [q['weakstep']]
            r['private']='\n'.join(f'Step {j}: {ch[j]}' for j in active)
    return d,targets,sig([sha(p),sha(c),tmp,route])
def frozen():
    import evaluator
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

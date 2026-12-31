from analysis5 import *
def freeze(stage):
 a=[]
 for g in ('ABCD' if stage=='small' else ['formal']):
    for k in (range(3,7) if stage=='small' else range(1,11)):
        for seed in ([42] if stage=='small' else [41,42,43]):
            d=path(g,k) if stage=='small' else R/g/f'KD_S{k}_{seed}/full'
            assert json.load(open(d/'summary.json'))['reason'] is None
            opts=[]
            for p in d.glob('step*'):
                z=raw(p/'dev.f32')
                assert len(z)==500
                opts.append((np.mean((expit(z)-y)**2),int(p.name[4:]),p))
            assert len(opts)==4
            b,step,p=min(opts)
            a.append(dict(name=f'{g}_S{k}_{seed}',method=f'S{k}',seed=seed,schedule=g,step=step,folder=str(p),Brier=b,adapter=json.load(open(p/'weights.json'))['adapter']))
 f=R/(stage+'_freeze.json')
 if f.exists():assert a==json.load(open(f))
 else:f.write_text(json.dumps(a,indent=2))
 store(stage+'_freeze',a)
freeze(sys.argv[1])

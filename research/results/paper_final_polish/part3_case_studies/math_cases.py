exec(open(__file__.replace('math_cases.py','cases.py')).read().split('def extract')[0])
a=np.load(A/'aligned.npz');cfg=read(M/'all_frozen_dev_thresholds.json');th=cfg['ensemble_mean_probability'];names=cfg['models']
a={n:expit(np.fromfile(M/"blind"/n/"scores.f32","f").astype(float)) for n in names}
pb={r['id']:r for r in lines(Path('diagnostics/math_verification_joint/data/test.jsonl'))};rs=lines(M/'blind/inputs.jsonl');Y=read(M/'blind/labels.json')
p={};t={}
for k in ['Teacher','ZeroShot',*th]:
 ns=[k] if k in names else [k+'_'+str(i) for i in [41,42,43]]
 p[k]=np.mean([a[n] for n in ns],0);t[k]=(names if k in names else th)[k]['threshold']
out=[]
for i,r in enumerate(rs[:3400]):
 g=pb[r['id']];assert g['steps']==r['steps'] and Y['pb'][i]==g['label']
 if g['label'] or len(r['steps'])<11:continue
 d={k:v[i] for k,v in p.items()};b={k:int(v>=t[k]) for k,v in d.items()}
 if b['Teacher'] and b['OP_Vanilla'] and not b['OP_SAIP_Unnorm'] and not b['KD_SAIP_Unnorm']:
  e=g['first_error'];out.append(dict(id=g['id'],label=0,text=g['problem'][:240],error_step=e+1,steps=len(g['steps']),error=g['steps'][e][:420],prob=d,decisions=b,threshold=t,raw=d['Teacher'],target=None,score=d['OP_Vanilla']-d['OP_SAIP_Unnorm']-d['KD_SAIP_Unnorm']))
out.sort(key=lambda r:-r['score']);print(len(out))
for r in out[:6]:print(r['id'],r['steps'],r['error_step'],r['text'][:55],r['error'][:70])
(S/'pb.json').write_text(json.dumps(out,ensure_ascii=False))
out=[]
for i,y in enumerate(Y['math']):
 sl=slice(3400+8*i,3408+8*i);d={k:v[sl].tolist() for k,v in p.items()};choices={k:int(np.argmax(v)) for k,v in d.items()};credit={k:y[v] for k,v in choices.items()}
 if not credit['ZeroShot'] or credit['KD_SAIP_Unnorm'] or credit['OP_SAIP_Unnorm']:continue
 r=rs[sl];a1=choices['ZeroShot'];a2=choices['KD_SAIP_Unnorm'];votes={n:y[np.argmax(a[n][sl])] for n in names}
 out.append(dict(id=str(i),label=y,text=r[0]['problem'][:300],steps=[len(v['steps']) for v in r],prob=d,choices=choices,correct=credit,seed_credit=votes,correct_end=r[a1]['steps'][-1][-200:],wrong_end=r[a2]['steps'][-1][-200:],target=None,score=sum(v==0 for v in votes.values())))
out.sort(key=lambda r:-r['score'])
for r in out[:3]:print(r['id'],r['text'][:90],r['steps'],r['choices'],r['score'])
(S/'math.json').write_text(json.dumps(out,ensure_ascii=False))

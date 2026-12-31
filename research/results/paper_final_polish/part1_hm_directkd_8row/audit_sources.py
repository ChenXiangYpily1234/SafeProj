from static_replay import *
S=Path(__file__).parent;R=OUT.parent;H=R/'hm_direct_iv3_supplements';a={}
for sp in ['train','dev_seen']:
 d=OUT/'teacher_cache'/sp;s=read(d/'cache_summary.json')
 assert s['merged_sha256']==sha256(d/'scores.jsonl') and s['fp32_cache_gate_passed'] and s['split_sha256']==sha256(DATA/(sp+'.json'))
 records=[json.loads(r) for r in (d/'scores.jsonl').open()]
 ids=[r['image_id'] for r in records];assert ids==[r['id'] for r in rows(sp,labels=False)]
 single={r['image_id']:r['z_P'] for f in (R/'hm_singlep_opcd/cache'/sp).glob('p?.jsonl') for r in map(json.loads,f.open())}
 assert set(single)==set(ids)
 z=np.array([[r[k] for k in ['z_Y','z_A','z_P']] for r in records]);p=probabilities(z,[])[0]
 a[sp]=dict(n=len(ids),hash=s['merged_sha256'],readout=s['readout'],singleP=len(single))
 if sp=='train':
  targets=read(d/'targets.json');a['hash']=sha256(d/'targets.json')
  for k,name in zip(['M02','M03','M04','M05a'],['Noisy-OR','Product-AND','R2-Guard HM PGM adaptation','Raw Overall']):
   cfg=read(R/'hm_3epoch_3seed_testseen/seed41'/k/'train_config.json')
   assert cfg['signature']['targets_sha256']==a['hash'] and cfg['decision_temperature']==4
   v=np.array([targets[k[:3]][i] for i in ids]);a[k]=dict(max_error=max(abs(p[name]-v)),decision=cfg['decision_loss'])
   assert a[k]['max_error']<1e-12
  old=read(H/'targets.json')
  for k,ref in [('Raw',p['Raw Overall']),('SAIP',expit((z[:,0]-.85*np.maximum(z[:,0]-[single[i] for i in ids],0))/4))]:
   assert np.max(abs(ref-[old[k][i] for i in ids]))<1e-12
   for i in [41,42,43]:
    f=H/f'{k}_{i}/full/log.jsonl';log=list(map(json.loads,f.open()));assert len(log)==399
    a[f'{k}_{i}']=dict(hash=sha256(f),warmup=1+np.argmax([r['lr'] for r in log]).item())
print(a);(S/'sources.json').write_text(json.dumps(a,indent=2))

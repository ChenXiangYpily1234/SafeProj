from history import *
rows=read(R/'vision_history.csv')
base=Path('results/acl_supplement_e01_e11')
for ds,methods in [('HM',['Raw10','SAIP10','Hard']),('EVADE',['Hard','Frechet'])]:
 for m in methods:
  for s in [41,42,43]:
   k=m+'_'+str(s)
   if ds=='HM':
    d=base/'hm';v=js(d/'frozen.json')[k];dev=Path(v['adapter']);test=d/k/'test'
   else:
    dev=test=base/'evade'/('M_OffKD_'+k)
   a=gold(ds,'dev');z=load(dev,'dev',a);y=np.array([r['label'] for r in a]);par=freeze(y,z)
   np.savez(R/'history'/(ds+'_'+k+'.npz'),dev=z,test=load(test,'test',gold(ds,'test')))
   rows.append(dict(task=ds,name=k,source=str(dev),test_path=str(test),old_threshold='',**par))
dump('vision_full',rows)

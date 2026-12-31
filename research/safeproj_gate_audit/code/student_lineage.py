"""Bind the aligned archive to actual objective files, training entries and data IDs.
No method is pooled by name. Exact provenance keys and checks are explicit below.
"""
from policies import *
from targets import column,jsoncol,pbfile,train,stored,tier_mapping,vload,tag_hash
from discover_runs import anchor
from gates import SET
G=gates_table()
EFFECT={v['name']:v for v in table(D/'checks/effective_evade_targets.csv')}
LLAMA={r['candidate']:r for r in table(D/'disagreement_settings.csv') if r['family']=='R6_Llama'}
VERS={v['model']:v for v in table(D/'checks/model_versions.csv')}
@functools.lru_cache(None)
def h(p):return digest(p)
@functools.lru_cache(None)
def ids0(ds):return readids(ds,'train')
def name_model(s):
 if s in (M,N):return s
 s=Path(s).name.replace('InternVL2.5','InternVL2_5')
 return s+'-Instruct' if s+'-Instruct' in VERS else s
def rev(s):
 if s==N:return N
 return VERS.get(name_model(s),{}).get('revision',M)
def setmodel(entry,typ,s):
 m=name_model(s);meta=VERS.get(m,{})
 entry[typ+'_model']=s
 entry[typ+'_revision']=rev(s)
 entry[typ+'_local_manifest']=N if s==N else meta.get('local_manifest',M)
def registr(entry,src,model,student,ds,k,arm,rho,description,T,alpha,rule,cache,ver,ht=N,lt=N):
 p=Path(src)
 setmodel(entry,'teacher',model);setmodel(entry,'student',student)
 assert p.is_file(),p
 entry.update(setting=k,method=arm,dataset=ds,route='Direct-KD',K=0,entry=rel(p),entry_sha256=h(p),H=ht,L=lt,temperature=T,T=T,alpha=alpha,rubric=rule,rho=rho,objective_definition=description,teacher_cache_hash=cache,cache_version=ver,loss='binary cross entropy with logits',train_index=rel(D/indexpath(ds,'train')),training_id_hash=ihash(ids0(ds)))
def common_params(entry,cp,steps,world,batch,warm,select,dtype='BF16 backbone, FP32 head',schedule='cosine'):
 if (cp/'adapter_config.json').is_file():
  cfg=read(cp/'adapter_config.json')
  assert cfg['r']==64 and cfg['lora_alpha']==128 and cfg['lora_dropout']==.05,(entry['uid'],cfg['r'],cfg['lora_alpha'],cfg['lora_dropout'])
  assert name_model(cfg['base_model_name_or_path'])==name_model(entry['student_model']),(entry['uid'],cfg['base_model_name_or_path'])
  entry.update(adapter_config=rel(cp/'adapter_config.json'),adapter_peft_version=cfg.get('peft_version',M))
 entry.update(LoRA_rank=64,LoRA_alpha=128,LoRA_dropout=.05,optimizer='AdamW',learning_rate=5e-5,weight_decay=.01,batch_size=batch,training_steps=steps,world_size=world,training_dtype=dtype,scheduler=schedule,warmup_updates=warm,checkpoint_policy=select,early_stopping='no metric-based stopping; safety guards may stop failed jobs',test_used_for_tuning=M)
def assigned(entry,p,col,q,dynamic=False,effective=None):
 dest=rel(p);entry.update(target_source=dest,target_file_sha256=h(Path(p)),target_column=col)
 if q is not None:
  assert len(q)==len(ids0(entry['dataset'])) and np.all(np.isfinite(q))
  entry.update(target_input_hash_f64=vhash(q),target_vector_hash=N if dynamic else effective if effective is not None else vhash(q,'<f4'),target_hash_scope='dynamic student-dependent, only input hash' if dynamic else 'CUDA FP32 consumption replay' if effective else 'ordered inputs cast to FP32')
@functools.lru_cache(None)
def math_info(arm):
 h1=l=512;w=.75;rho=N
 src=Path('training/saip5/formal6.py');t=pbfile(arm) if not arm.startswith(('E2PB','CTPB','CSPB','LC11','U800PB')) and not arm.endswith('Half') else None
 world=6;model='Qwen3-8B';ver='R5 kd; checks/train_sources.csv';other=False
 if arm=='MatchedMixHalf':
  t=D/'stage_c/mix_match/targets_paired.csv';src=Path('training/saip6/kd.py');rho=.5;desc='equal-strength Half of R5 S10 logit Mix, R6 six ranks';ver='R5 logit mix. E2 exploratory same-rank control'
  assert vhash(column(t,arm,ids0('PB')),'<f4')==vhash(column(pbfile('R7_ShrinkMix_512_512'),'R7_ShrinkMix_512_512',ids0('PB')),'<f4')
 elif arm.startswith('S'):
  h1,l,desc,rho={
   'S1':(128,N,'Raw',0),'S2':(128,128,'Full SAIP',1),'S3':(512,N,'Raw',0),'S4':(512,512,'Full SAIP',1),'S5':(128,512,'Full SAIP',1),
   'S6':(512,512,'SAIP, three evenly spaced steps only',1),'S7':(512,512,'SAIP, last three steps only',1),'S8':(512,128,'Full SAIP',1),
   'S9':(N,512,'minimum step only',N),'S10':(512,512,'Full logit mix',1)}[arm]
  if arm in ('S1','S3','S9'):w=N
 elif arm in ('LC11Direct','LC11Prox'):
  src=Path('training/saip6/kd.py');t=D/'stage_c/continuous/ls_pair/targets_paired.csv'
  model='Llama-3.1-8B-Instruct';ver='R6 llama; unrounded E4 follow-up'
  rho=float(read(t.parent/'registered.json')['ordered_arms'][arm])
  desc='unrounded continuous '+arm[4:]+' on the first frozen E4 setting'
  from gates import mathq
  a,b=mathq('R6_Train',512,512)[:2]
  assert vhash(a+rho*(b-a),'<f4')==vhash(column(t,arm,ids0('PB')),'<f4')
 elif arm.startswith(('LS','LM','QM')) or re.fullmatch('P[123][01]',arm):
  src=Path('training/saip6/kd.py')
  if arm.startswith('P'):
   h1=l=[128,512][int(arm[-1])];rho=.5
   desc={'P1':'bias-shifted SAIP matched train mean','P2':'Fixed Half, SAIP endpoints','P3':'constrained mean, shifted projection'}[arm[:2]]
  else:
   h1,l=[128*4**int(x) for x in arm[2:4]];rho=1.;desc='Full logit mix'
   if arm.startswith('L'):model='Llama-3.1-8B-Instruct';ver='R6 llama; independent teacher branch'
   if arm.startswith('LS'):desc='Full SAIP'
   if arm.endswith('Half'):rho=.5;desc='E4 Half SAIP';t=D/'stage_c/e4/targets_paired.csv'
 elif arm.startswith('R7_'):
  src=R7/'kd.py';world=8;h1,l=map(int,arm.split('_')[-2:]);rho=.5;desc='Fixed Half '+('SAIP' if '_SAIP_' in arm else 'logit mix')
 elif arm.startswith('R8_Math'):
  src=R8/'kd.py';world=8
  typ=arm.split('_',2)[2]
  if typ=='ShrinkSAIP_DevRho':rho=.742344;desc='R8 continuous Direct from rounded gamma'
  elif typ=='ShrinkSAIP_Prox':rho=float(G['PB512_512']['r_prox']);desc='AX continuous Prox via inverse of rounded direct, clipped';src=R8/'kd_prox.py'
  else:desc=typ;w=N;other=typ=='VetoRaw'
 elif arm.startswith('PB512128'):
  src=AX/'pb512128/kd_pb512128.py';world=8;rho=.5 if arm.endswith('_Half') else float(G['PB512_128']['r_prox'])
  t=pbfile(arm);desc='AX label 512/128, actual endpoints 512/512; see checks/pb_continuous_source.csv'
 elif arm.startswith('U800PB'):
  src=Path('training/saip6/kd.py');t=D/'stage_c/gate800/pb/targets_paired.csv';key=arm[4:]
  h1=SET[key].H;l=SET[key].L
  row=next(r for r in table(D/'gate800_targets.csv') if r['method']==arm)
  rho=float(row['rho']);desc='800/50 continuous Dev tail, 800 full-size draws, worst 50'
 elif arm.startswith(('CTPB','CSPB')):
  src=Path('training/saip6/kd.py');t=D/'stage_c/continuous/pb/targets_paired.csv';key=arm[2:]
  h1=SET[key].H;l=SET[key].L
  if key=='PB128_512':
   t=D/'stage_c/continuous/transfer_pb/targets_paired.csv'
   v=next(e for e in table(D/'continuous_transfer.csv') if e['setting']==key)
   row={'rho':v['teacher_tail_rho'],'method':'teacher_tail'}
  else:row=next(r for r in table(D/'checks/continuous_targets.csv') if r['actual']==arm)
  rho=float(row['rho']);desc='exploratory unrounded '+row['method']
 elif arm.startswith('E2PB'):
  src=Path('training/saip6/kd.py');t=D/'stage_c/e2/targets_paired.csv';key=arm[2:].rsplit('_',1)[0]
  h1=SET[key].H
  if key=='PB128_512':t=D/'stage_c/secondary_math/targets_paired.csv'
  l=int(key.split('_')[-1]);rho={'M3':float(G[key]['r_plain']),'M4':float(G[key]['r_prox']),'M2':.5}[arm.split('_')[-1]]
  desc='E2 exact '+{'M3':'Continuous Direct','M4':'Continuous Prox','M2':'Fixed Half'}[arm.split('_')[-1]]
 else:raise ValueError(arm)
 k='PB'+str(h1)+'_'+str(l) if not arm.startswith('L') else f'R6_Llama_{h1}_{l}'
 q=column(t,arm,ids0('PB'));v=LLAMA[k] if arm.startswith('L') else G[k if k in G else 'PB512_512']
 if arm.startswith('L'):
  train_cache=v['train_cache']
  if arm.startswith('LS') and not arm.endswith('Half'):assert vhash(q)==v['train_full_hash'] or max(abs(q-math_endpoint(h1,l)))<1e-14
 else:train_cache=v['train_cache_sha256']
 if k in G and rho!=N and arm not in ('S6','S7','S10','MatchedMixHalf') and not arm.startswith(('R7_ShrinkMix','R8_','PB512128','QM','P1','P3')):
  a,b=train(k)[:2];assert np.max(abs(q-(a+float(rho)*(b-a))))<2e-14,arm
 return src,t,model,k,rho,w,desc,train_cache,ver,h1,l,q,world,other
def math_endpoint(hh,l):
 from gates import mathq
 return mathq('R6_Train',hh,l)[1]
def pb(entry,cp,arm):
 src,t,model,k,rho,w,desc,cache,ver,hh,l,q,world,dynamic=math_info(arm)
 registr(entry,src,model,'Qwen3-4B','PB',k,arm,rho,desc,3,w,'AND' if w!=N else N,cache,ver,hh,l)
 if arm.startswith('PB512128'):entry['declared_setting']='PB512_128'
 if arm.startswith('E2PB') or arm.endswith('Half'):entry['runner']=rel(D/'code/train_math.py')
 if arm.startswith(('CTPB','CSPB')):entry.update(runner=rel(D/'code/train_cont_math.py'),eligible_scope='continuous-only post hoc procedure')
 if arm in ('LC11Direct','LC11Prox'):entry.update(runner=rel(D/'code/train_ls_pair.py'),eligible_scope='exploratory unrounded comparison following E4, same six-rank protocol')
 if arm.startswith('U800PB'):entry.update(runner=rel(D/'code/train_800_math.py'),eligible_scope='800/50 paired six-rank continuous, descriptive')
 if arm=='CTPB128_512':entry['runner']=rel(D/'code/train_transfer_math.py')
 if arm=='MatchedMixHalf':entry.update(runner=rel(D/'code/train_mix.py'),eligible_scope='post hoc equal-strength study, last missing Mix control for P21')
 if 'Mix' in arm or arm.startswith(('QM','LM')) or arm=='S10':entry['rubric']='logit Mix based on minimum of verdict and step scores'
 if arm=='E2PB128_512_M2':entry['runner']=rel(D/'code/train_secondary_math.py')
 common_params(entry,cp,248,world,64,10,'min Dev Brier over steps 62/124/186/248')
 assigned(entry,t,arm,q,dynamic)
 if 'Prox' in arm or arm.startswith('E2PB'):entry['lambda']=1 if 'Prox' in arm or arm.endswith('_M4') else N
 if arm.startswith('R8_Math512_ShrinkSAIP_Prox') and (cp/'recovered_dev').exists():entry['recovery']='recovered Dev; see selection audit'
 s=read(cp.parent/'summary.json')
 assert s['steps']==248
 entry.update(train_order=s['order'],chosen_step=cp.name[4:],run_record=rel(cp.parent/'summary.json'))
 if (cp/'weights.json').is_file():entry['checkpoint_digest_declared']=read(cp/'weights.json')['adapter']
def umbrella(e,k,src,arm,rho,desc,cache=None,ver=None):
 cfg=SET[k];g=G[k]
 registr(e,src,cfg.teacher,cfg.student,cfg.ds,k,arm,rho,desc,cfg.T,cfg.alpha if rho!=N and rho!=0 else N,cfg.rubric if rho!=N and rho!=0 else N,cache or g['train_cache_sha256'],ver or g['source_version'])
 if arm in ('SAIP_W50',):e.update(alpha=N,rubric='single scoring column, no SAIP')
@functools.lru_cache(None)
def tensor(p,col,ds):return jsoncol(p,col,ids0(ds))
def match_formula(q,k,rho,tol=2e-14):
 a,b=train(k)[:2]
 err=max(abs(q-(a+float(rho)*(b-a))))
 assert err<tol,(k,rho,err)
@functools.lru_cache(None)
def compute_hm35():
 z,x,p=vload('HM_Qwen35','train')
 return [np.array([1./(1.+math.exp(-max(-40.,min(40.,v/4)))) for v in zz]) for zz in [z,x[:,0]]],p
def hm(e,cp,arm):
 f=e['family'];p=cp.parent/'summary.json';sm=read(p);assert sm['updates']==399
 warm=10;choice='max Dev AUROC over 3 epochs';dtype='BF16 backbone, FP32 head'
 k='HM_Qwen3';rho=N;d=arm;ver=cache=None;col=arm;dynamic=False
 if arm.startswith('R8_HM_'):
  src=R8/'hm/train.py';path=src.with_name('targets.json')
  rho={'R8_HM_ShrinkSAIP_DevRho':.9287970577102789,'R8_HM_ShrinkSAIP_050':.5,'R8_HM_LogitMix':1.,'R8_HM_ShrinkMix_050':.5}[arm]
  d='Continuous Direct, original R8' if 'DevRho' in arm else 'Half SAIP' if 'SAIP' in arm else 'logit mix baseline'
 elif f=='R10HM':
  k='HM_Qwen25VL';src=R10/'hm/train.py';path=src.with_name('targets.json');rho=0 if arm=='Raw' else .5 if arm.startswith('Half') else 1
 elif arm=='U800HM_Qwen3':
  src=R8/'hm/train.py';path=D/'stage_c/gate800/hm/targets.json'
  rec=next(u for u in table(path.parent/'planned.csv') if int(u['seed'])==int(e['seed']))
  rho=float(rec['rho']);d='800/50 continuous Dev tail, 800 full-size draws, worst 50'
  e.update(runner=rel(D/'code/train_800_hm.py'),eligible_scope='800/50 HM paired no_cudnn, descriptive')
 elif arm=='AHM_Qwen3':
  src=R8/'hm/train.py';path=D/'stage_c/continuous/anchor/hm/targets.json'
  rec=next(u for u in table(path.parent/'planned.csv') if int(u['seed'])==int(e['seed']))
  rho=float(rec['rho']);d='continuous proximal with Raw student reference'
  e.update(runner=rel(D/'code/train_anchor_hm.py'),eligible_scope='post hoc HM reference diagnostic, same paired training runtime')
 elif arm.startswith('KHM'):
  src=R8/'hm/train.py';path=D/'stage_c/continuous/hm_controls/targets.json'
  rho={'KHMRaw':0.,'KHMHalf':.5,'KHMFull':1.}[arm];d='paired runtime control '+arm[3:]
  e.update(runner=rel(D/'code/train_hm_controls.py'),eligible_scope='supplementary HM matched no_cudnn BF16 controls')
 elif arm.startswith(('CTHM','CSHM')):
  src=R8/'hm/train.py';path=D/'stage_c/continuous/hm/targets.json';row=next(r for r in table(D/'checks/continuous_targets.csv') if r['actual']==arm)
  rho=float(row['rho']);d='exploratory unrounded '+row['method']
  e.update(runner=rel(D/'code/train_cont_hm.py'),eligible_scope='continuous-only post hoc procedure, no_cudnn paired HM')
 elif arm.startswith('HMBF'):
  src=R8/'hm/train.py';path=D/'stage_c/e2_hm/targets.json';rho=float(G[k]['r_plain' if arm.endswith('_M3') else 'r_prox'])
  d='continuous Direct' if arm.endswith('_M3') else 'continuous Prox';e['runner']=rel(D/'code/train_hm.py')
  if arm.endswith('_M4'):e['lambda']=1
 elif arm=='HM_Prox':
  src=AX/'hm_continuous/train.py';path=src.with_name('targets.json');rho=float(G[k]['r_prox']);d='AX continuous Prox'
  dtype='BF16 load then FP32 body, FP32 head, FP64 loss';choice='min Dev Brier over 3 epochs';e['lambda']=1
 elif arm in ('Raw10','SAIP10','Hard'):
  src=R/'acl_supplement_e01_e11/hm/train.py';path=src.with_name('targets.json')
  if arm=='Hard':warm=6;cache=ver=N
  else:rho=0 if arm=='Raw10' else 1
 elif arm in ('Raw','SAIP'):
  src=R/'hm_direct_iv3_supplements/train.py';path=src.with_name('targets.json');warm=6;rho=0 if arm=='Raw' else 1
 else:
  src=R/'paper_final_polish/part1_hm_directkd_8row/train.py';path=R/'hm_8row_seed42/teacher_cache/train/targets.json';col=arm[:3];dynamic=arm=='M05a'
  cache=h(path);ver='hm_8row_seed42/teacher_cache, original target file digest'
  d=dict(M02='Noisy-OR',M03='Product-AND',M04='R2Guard',M05a='Veto Raw with dynamic student shift')[arm]
 q=tensor(path,col,'HM')
 if rho!=N and 'Mix' not in arm:match_formula(q,k,rho)
 umbrella(e,k,src,arm,rho,d,cache,ver)
 if arm=='Hard':setmodel(e,'teacher',N);e.update(T=N,temperature=N,route='hard label control')
 common_params(e,cp,399,8,64,warm,choice,dtype)
 assigned(e,path,col,q,dynamic)
 if f=='AX':e.update(target_vector_hash=vhash(q),target_hash_scope='ordered inputs used in FP64 loss')
 if 'Mix' in arm:e['rubric']='logit mix baseline'
 e.update(train_order='|'.join(sm['order']),chosen_step=int(cp.name[-1])*133,run_record=rel(p))
def evade(e,cp,arm):
 f=e['family'];p=cp/'summary.json';a=read(p);k='EVADE_Qwen3';rho=N;desc=arm;eff=None;dynamic=False;ver=cache=None;col=arm
 if f in ('R8EVInternVL3','R8EVQwen25VL'):
  k='EVADE_'+f[4:];src=R8/'family/student.py';path=cp.parent/'targets.json'
  q=tensor(path,col,'EVADE');dynamic=arm=='VetoRaw';rho={'Raw':0,'SAIP':1,'Shrink050':.5}.get(arm,N)
  assert a['steps']==58 and a['r']==64 and a['alpha']==128
  if rho!=N:match_formula(q,k,rho)
 else:
  assert a['updates']==58 and a['rollouts']==0 and a['batch']==128 and a['T']==4
  path=Path(a['cache']);col='logits'
  if f=='EVref' and arm=='R8_EV_Reference':
   src=R8/'evade/train.py';path0=D/'stage_c/continuous/anchor/ev'
   row=next(u for u in table(path0/'planned.csv') if int(u['seed'])==int(e['seed']))
   rho=float(row['rho']);desc='continuous proximal with Raw student reference'
   assert path.resolve()==(path0/(arm+'.json')).resolve()
   e.update(runner=rel(D/'code/train_anchor_ev.py'),eligible_scope='post hoc reference diagnostic, archived endpoint training, matched evaluation')
  elif f=='R8EV':
   src=R8/'evade/train.py'
   if 'LogitMix' in arm:rho=1
   elif '050' in arm:rho=.5
   elif '025' in arm:rho=.25
   elif '075' in arm:rho=.75
  elif arm in ['Raw','SAIP']:
   src=R/'evade_reviewer_supplements/kd.py';rho=0 if arm=='Raw' else 1
  elif arm in ['Frechet','Hard']:
   src=R/'acl_supplement_e01_e11/evade/train.py'
   if arm=='Hard':cache=ver=N
  else:
   src=R/'evade_lora_final_supplements/kd.py';dynamic=arm=='Veto'
  z=tensor(path,'logits','EVADE')
  if f=='EVref':e.update(eval_runner=rel(D/'code/train_anchor_ev.py'))
  if arm=='R8_EV_Reference':
   q=z;eff=read(cp/'verified.json')['effective_f32'];match_formula(q,k,rho)
   assert eff==row['target_f32']==vhash(q,'<f4')
  elif arm in EFFECT:
   v=EFFECT[arm];assert v['file_sha']==h(path) and v['source_vector']==vhash(z)
   eff=v['effective_f32'];q=z if f=='R8EV' else expit(z/(1 if read(path).get('target_logits_are_final_at_temperature',False) else 4))
   assert vhash(q)==v['logical_f64']
   if arm in ('SAIP','Raw') or 'ShrinkSAIP' in arm:match_formula(q,k,rho)
  else:
   assert dynamic;q=z;desc='Veto with dynamic student shift'
  if f=='primaryEVADE' and arm not in ('SAIP','Raw','Hard'):
   ver='per-method rule_cache or supplied pseudo-label file';cache=h(path)
 umbrella(e,k,src,arm,rho,desc,cache,ver)
 common_params(e,cp,58,8,128,6,'fixed final step 58')
 assigned(e,path,col,q,dynamic,eff)
 if arm=='Hard':setmodel(e,'teacher',N);e.update(T=N,temperature=N,route='hard label control')
 if 'Mix' in arm:e['rubric']='logit mix baseline'
 e.update(train_order=a.get('order',M),chosen_step=58,run_record=rel(p))
def iv(e,cp,arm):
 fam=e['family'];k='EVADE_'+fam.replace('T21Ref','').replace('T21','').replace('Audit','')
 summ=cp/'summary.json';sm=read(summ);raw=arm=='RawKD';r=0 if raw else 1
 if fam in ('T21Qwen35','T21RawHM35'):
  k='HM_Qwen35';q0,pairs=compute_hm35();q=q0[0 if raw else 1]
  src=Path('training/hm_cross_model_lora/qrun_ablation.py')
  umbrella(e,k,src,arm,0 if raw else N,'Raw' if raw else 'second prompt sigmoid only, no constraint')
  common_params(e,cp,133,7,64,0,'one epoch, final',schedule='constant')
  e.update(target_input_hash_f64=vhash(q),target_vector_hash=vhash(q,'<f4'),target_source='|'.join(str(path) for path,_ in pairs),target_bundle_sha256=tag_hash(pairs),target_file_sha256=pairs[0][1] if len(pairs)==1 else N,target_column='z_raw' if raw else 'z_saip',target_hash_scope='replayed clipped scalar sigmoid then cast FP32',chosen_step=sm['updates'])
 else:
  src=Path('training/evade_cross_model/ivrun_ablation.py');pair=k.split('_',1)[1]
  if fam.startswith('T21'):
   col=0 if raw else 2;path=R/'evade_cross_model'/pair/'train_targets.json';d='Raw' if raw else 'sigmoid(z[:,3]/4), training tuple index 2, no projection'
  else:
   col=0 if raw else 1;path=D/'stage_c/e7_iv'/pair/'training_labels.json';d='Raw' if raw else 'Full OR24 SAIP, repair of T21'
   rec=next(a for a in table(D/'stage_c/e7_iv/planned.csv') if a['setting']==k and a['method']==e['name'])
   e.update(train_order=rec['train_order'],runner=rel(D/'code/train_iv.py'))
   if raw and e['experiment_status']=='EVAL_ONLY':col=0;path=R/'evade_cross_model'/pair/'train_targets.json';e['runner']=N
  assert col==sm['target_index']
  q=tensor(path,None,'EVADE')[:,col]
  if arm!='SAIP_W50':match_formula(q,k,r)
  umbrella(e,k,src,arm,r if arm!='SAIP_W50' else N,d)
  common_params(e,cp,262,7,28,0,'one epoch, final',schedule='constant')
  assigned(e,path,'tuple index '+str(col),q);e['chosen_step']=262
 e.update(run_record=rel(summ))
 if fam=='T21RawHM35':e.update(runner=rel(D/'code/hm35_eval.py'),eligible_scope='retrospective selected Raw only, no matched Full trained')
 if fam.startswith('T21Ref'):e.update(runner=rel(D/'code/iv_score.py'),eligible_scope='archive Raw inference for protocol validation, different step trace, no matched contrast')
def vision_lineage(e,cp,arm):
 if arm in ('Teacher','Zero','E20'):
  k='HM_Qwen3' if e['dataset']=='HM' else 'EVADE_Qwen3'
  s=SET[k]
  e.update(setting=k,method=arm,route='frozen reference, not a training run',K=N,seed=N,checkpoint_path=N,checkpoint_policy=N,train_index=N,training_id_hash=N,target_vector_hash=N,objective_definition=N,training_steps=N,training_dtype=N,optimizer=N,LoRA_rank=N,LoRA_alpha=N,batch_size=N)
  setmodel(e,'teacher',s.teacher if arm=='Teacher' else N);setmodel(e,'student',s.student if arm!='Teacher' else N)
  return
 if e['family']=='HM35pair':
  f=D/'stage_c/continuous/transfer_hm35'
  row=next(v for v in table(f/'planned.csv') if v['method']==arm and int(v['seed'])==int(e['seed']))
  job=next(v for v in read(f/'selected.json')['jobs'] if v['method']==arm and int(v['seed'])==int(e['seed']))
  assert cp.resolve()==Path(job['source']).resolve() and (cp/'summary.json').exists()
  assert digest(cp/'adapter_model.safetensors')==job['weight_sha256']
  w=np.array([float(v[arm]) for v in table(f/'targets.csv')])
  rho=float(row['rho']);match_formula(w,'HM_Qwen35',rho)
  assert vhash(w,'<f4')==row['target_f32']
  umbrella(e,'HM_Qwen35',Path(row['entry']),arm,rho,'continuous Direct from HM SINGLE' if rho else 'Raw KD')
  common_params(e,cp,133,7,64,0,'one epoch, final',schedule='constant')
  assigned(e,f/'targets.csv',arm,w)
  e.update(runner=rel(D/'code/train_transfer_hm.py') if job['training']=='TRAINED' else rel(D/'code/hm35_eval.py'),eligible_scope='continuous transport assessment only',chosen_step=133,train_order=row['train_order'],run_record=rel(cp/'summary.json'))
 elif e['family'].startswith(('T21','AuditInternVL')):iv(e,cp,arm)
 elif e['dataset']=='HM':hm(e,cp,arm)
 else:evade(e,cp,arm)
@functools.lru_cache(None)
def r9_cache(k):
 if k.startswith('PB'):
  src=R8/'targets_8.csv'
  z=column(src,'R8_Math512_VetoRaw',ids0('PB'))
  return z,[(rel(src),h(src))]
 z,_,ps=vload(k,'train');return z,ps
def r9_lineage(e,cp,arm):
 src=R/'round9_2026_4comp_v2';ds=e['dataset']
 k={'PB':'PB512_512','HM':'HM_Qwen3','EVADE':'EVADE_Qwen3'}[ds]
 entry=src/('kd.py' if ds=='PB' else ds.lower()+'/train.py');fn=src/'losses.py'
 alg=arm.rsplit('_',1)[1];assert alg in ('AMiD','CSD','AED')
 z,ps=r9_cache(k)
 umbrella(e,k,entry,arm,N,'R9 v2 binary logit adaptation of '+alg,tag_hash(ps),'R9 losses.cache raw logit input')
 e.update(loss=alg+' objective '+h(fn),target_input_hash_f64=vhash(z),target_vector_hash=N,target_hash_scope='student-dependent loss. FP64 input logits hashed, no fixed q vector',target_source='|'.join(v[0] for v in ps),target_bundle_sha256=tag_hash(ps),target_file_sha256=ps[0][1] if len(ps)==1 else N,target_column='raw teacher z',loss_source=rel(fn))
 p=(cp if ds=='EVADE' else cp.parent)/'summary.json'
 a=read(p)
 if ds=='EVADE':
  common_params(e,cp,58,8,128,6,'fixed final step 58');e['chosen_step']=58
 elif ds=='HM':
  common_params(e,cp,399,8,64,10,'max Dev AUROC over 3 epochs');e['chosen_step']=int(cp.name[-1])*133
 else:
  common_params(e,cp,248,8,64,10,'min Dev Brier at 62/124/186/248');e['chosen_step']=int(cp.name[4:]);e['H']=512
 e['train_order']='|'.join(a['order']) if type(a['order'])==list else a['order']
 e.update(run_record=rel(p),eligible_scope='historical 4-comparator table, not E6 primary')
 assert a.get('steps',a.get('updates'))==e['training_steps']
def bind(e,cp,arm):
 if e['family']=='R9':return r9_lineage(e,cp,arm)
 if e['family'] in ('Q35dev','Q35rescored'):
  from q35_select import K,cf,s,lock
  reg=next(job for job in read(lock)['jobs'] if job['name']==e['name'])
  assert cp==Path(reg['model'])
  desc={'Raw':'Raw teacher probability','SAIP_W50':'OR24 SAIP with alpha=.5','NoisyOR':'rigid Noisy-OR'}[arm]
  idx={'Raw':0,'SAIP_W50':3,'NoisyOR':1}[arm];src=cf/'train_targets.json'
  umbrella(e,K,s/'q.py',arm,{0:0,3:1,1:N}[idx],desc)
  assigned(e,src,'array_'+str(idx),jsoncol(src,None,ids0('EVADE'),idx))
  common_params(e,cp,345,8,64,5,'maximum Dev AUROC over 3 epochs. Original Test release failed')
  e.update(chosen_step=115*reg['epoch'],train_order='|'.join(reg['training_order']),run_record=reg['training_log'],adapter_sha256=reg['sha'],eligible_scope='Table 17 historical Dev only' if e['family']=='Q35dev' else 'post hoc common evaluation, release failed, representative seeds not assured')
  if e['family']=='Q35rescored':e['runner']=rel(D/'code/score_q35.py')
  return
 return (pb if e['dataset']=='PB' else vision_lineage)(e,cp,arm)

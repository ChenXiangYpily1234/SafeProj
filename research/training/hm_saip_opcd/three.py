"""HM three-seed selection. No blind data imports or reads during Dev."""
import os,sys,json,math,shutil,fcntl
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import numpy as np
from pathlib import Path
from report import sha,read,sheet,note,row,KEYS,load_workbook,bootstrap_scores
from metrics import best_dev_threshold,binary_metrics,macro_f1_at_threshold
R=Path('results/hm_3epoch_3seed_testseen')
B=Path('results/hm_3epoch_seed42')
H=Path('training/hm_saip_opcd')
book=Path('new.xlsx')
seeds=[41,42,43]
names=dict(teacher='8B Teacher',zero='2B Zero-Shot',M01='Vanilla OPCD',M02='Noisy-OR',M03='Product-AND',M04='R²-Guard',M05a='Veto Raw',M06='SAIP Single-P W85')
methods=list(names)[2:]
fields=(*KEYS,'ece_15_equal_width','fixed_threshold_fpr','fp','recall_d','realized_fpr_d','truncation','empty','unique_rate','grid_rate')
labels=['AUROC','AP','F1@.5','F1@t*','R@5%','R@10%','Brier','ECE','FPR@.5','误报数','Recall_d','FPR_d','截断','空证据','唯一率','网格率']
splits=['dev_seen','dev_unseen','novel140']
def save(p,x):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False));os.replace(tmp,p)
def lines(p):return list(map(json.loads,p.open()))
def folder(m,s):
 if m=='teacher' or m=='zero':return Path('results/hm_8row_seed42')/('zero_shot' if m=='zero' else m)
 if s==42:return (Path('results/hm_singlep_3epoch') if m=='M06' else B)/'seed42'/m
 return R/f'seed{s}'/m
def key(m,s):return f'{m}_{s}' if m in methods else m
def jobs():
 for m in names:
  for s in seeds if m in methods else [0]:yield m,s,key(m,s)
def load(p,n,truth,split):
 rows=lines(p);data={r['image_id']:r for r in rows}
 assert len(rows)==len(data)==n
 order=sorted(data)
 y=np.array([int(data[i]['label']) for i in order])
 assert set(y)=={0,1} and truth.setdefault(split,(order,y.tolist()))==(order,y.tolist())
 z=np.array([data[i]['logit_fp32'] for i in order])
 a=np.array([data[i]['prob'] for i in order])
 assert all(x['decision_readout_dtype']=='float32' for x in rows)
 assert np.isfinite(z).all() and np.allclose(a,1/(1+np.exp(-z)),rtol=0,atol=1e-7)
 return y,a,[data[i] for i in order]
def freeze(y,p):
 t=best_dev_threshold(y,p)['threshold']
 neg=np.sort(p[y==0])[::-1]
 u=float(np.nextafter(neg[len(neg)//10],np.inf))
 assert np.mean(neg>=u)<=.1
 return dict(threshold=t,fpr10_threshold=u)
def metric(y,p,t,records=None,teacher=False):
 d=binary_metrics(y,p) if y.any() else dict(brier=float(np.mean(p*p)),ece_15_equal_width=float(p.mean()),fixed_threshold_fpr=float(np.mean(p>=.5)))
 d['fp']=int(sum((p>=.5)&(y==0)))
 if y.any():
  d['macro_f1_at_dev']=macro_f1_at_threshold(y,p,t['threshold'])
  d['recall_d']=float(np.mean(p[y==1]>=t['fpr10_threshold']))
 d['realized_fpr_d']=float(np.mean(p[y==0]>=t['fpr10_threshold']))
 if records:
  z=np.array([r['logit_fp32'] for r in records])
  d.update(unique_rate=len(np.unique(z))/len(z),grid_rate=float(np.mean(abs(z*4-np.rint(z*4))<1e-7)))
  if not teacher:d.update(truncation=float(np.mean([r['is_truncated'] for r in records])),empty=float(np.mean([not r['evidence_text'].strip() for r in records])))
 return d
def aggregate(data):
 return {k:dict(mean=float(np.mean(v)),sd=float(np.std(v,ddof=1)) if len(v)>1 else None) for k in fields if (v:=[d[k] for d in data if k in d])}
def publish(result,test=False,ci=None):
 tab='HM_3Epoch_TestSeen_8行主表' if test else 'HM_3Epoch_3Seed_Dev'
 with (R/'xlsx.lock').open('w') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  orig=sha(book);wb=load_workbook(book)
  if not (R/'before.xlsx').exists():shutil.copy2(book,R/'before.xlsx')
  ws=sheet(wb,tab,[18,26,14,12]+[19]*len(fields)+[16]*4,'E5')
  note(ws,'HM  ·  3 Epochs  ·  Seed 41 / 42 / 43  ·  '+result['status'],title=True)
  note(ws,'按 dev_seen AUROC 选轮，平分取早。t* 与 FPR≤10% 阈值分别在 dev_seen 冻结。Veto 仅用 M05a 原版。')
  note(ws,'训练 GPU-h 仅计同步训练循环。均值 ± 样本标准差。'+('按种子均值与预测均值分别报告。' if test else 'dev_unseen 含 400 张重叠图，novel140 仅负例。'))
  for sp,table in result['summary'].items():
   row(ws,['切分','方法','种子数','轮次',*labels],header=True)
   for m,stats in table.items():
    def fmt(v):return f"{v['mean']:.4f}" if v['sd'] is None else f"{v['mean']:.4f} ± {v['sd']:.4f}"
    row(ws,[sp,names[m],stats['n'],'最佳',*[fmt(stats['metrics'][k]) if k in stats['metrics'] else None for k in fields]],highlight=m=='M06')
  note(ws,'逐模型明细 · Dev 保留全部轮次，星号标注选定轮次',title=True)
  row(ws,['切分','方法','Seed','Epoch',*labels,'t*','t FPR10','训练 GPU-h'],header=True)
  for k,a in result['runs'].items():
   for ep,v in a['epochs'].items():
    for sp,d in v['splits'].items():
     row(ws,[sp,names[a['method']],a['seed'] or '固定',str(ep)+('*' if ep==a['best'] else ''),*[d.get(j) for j in fields],v['threshold'],v['fpr10_threshold'],a['gpu_hours']],highlight=a['method']=='M06')
  if not test:
   note(ws,'精度门控只检查 18 个最终入选权重在两个 Dev 切分的读数。中间轮同分保留且不影响选轮。',title=True)
   row(ws,['模型','轮次','切分','唯一率','网格命中率','影响门控'],header=True)
   for k,ep,sp in result['all_epoch_alerts']:
    a=result['runs'][k]['epochs'][ep]['splits'][sp]
    row(ws,[k,ep,sp,a['unique_rate'],a['grid_rate'],[k,ep,sp] in result['errors']],percent=(4,5))
   note(ws,'训练清单 · 当前快照，按每组完成刷新',title=True)
   row(ws,['Seed','方法','状态','已更新步数'],header=True)
   for s in [42,41,43]:
    for m in methods:
     p=folder(m,s)/'train_log.jsonl'
     n=len(p.read_text().splitlines()) if p.exists() else 0
     row(ws,[s,names[m],'已复用' if s==42 else '已完成' if key(m,s) in result['runs'] else '训练或评测中' if n else '待执行',n])
  else:
   note(ws,'成本 · 训练三种子合计，每方法独立计算一次所需缓存，跨方法共享缓存请勿重复累加',title=True)
   row(ws,['方法','缓存 GPU-h','训练 GPU-h','合计 GPU-h'],header=True)
   for m,c in result['cost'].items():row(ws,[names[m],*c.values()])
   note(ws,'M06 减基线 · 2,000 次分层配对重采样 · 按种子口径和指标对 5 个基线做 Holm 校正',title=True)
   row(ws,['Seed','对照','指标','差值','CI 下界','CI 上界','p','Holm p','显著'],header=True)
   for c in ci:row(ws,list(c.values()),highlight=c['significant'])
  tmp=R/'publish.xlsx';wb.save(tmp)
  assert load_workbook(tmp,read_only=True).sheetnames==wb.sheetnames and sha(book)==orig
  os.replace(tmp,book)
def dev(final):
 assert read(B/'gate.json')['veto']=='M05a'
 runs={};truth={};chosen={};ts={};errors=[]
 for m,s,k in jobs():
  f=folder(m,s);trained=bool(s)
  if trained and not (f/'epoch3/unseen/dev_unseen_metrics.json').exists():
   assert not final and s!=42;continue
  info=read(f/'train_summary.json') if trained else {}
  run=runs[k]=dict(method=m,seed=s,gpu_hours=info.get('gpu_hours',0),epochs={})
  if trained:
   cfg=read(f/'train_config.json');log=lines(f/'train_log.jsonl')
   assert info['success'] and info['actual_optimizer_updates']==len(log)==399
   assert cfg['seed']==s and cfg['method']==m and (cfg['epochs'],cfg['global_batch'],cfg['warmup_updates'],cfg['learning_rate'],cfg['omega'],cfg['decision_temperature'],cfg['lora_rank'],cfg['lora_alpha'],cfg['logits'])==(3,64,6,5e-5,.3,4,64,128,'float32')
   assert cfg['signature']['targets_sha256']==read(folder(m,42)/'train_config.json')['signature']['targets_sha256']
   assert m!='M06' or cfg['alpha']==.85
   assert all(x['updated'] and not x['guard_reason'] and all(math.isfinite(v) for v in x.values() if isinstance(v,float)) for x in log)
   run.update(initial=info['initial_saturation'],final=info['final_saturation'],training_grid_coincidences=sum(round(r['quarter_grid_fraction']*r['rollouts']) for r in log))
  candidates={}
  for ep in ([1,2,3] if trained else [0]):
   d=f/f'epoch{ep}' if trained else f
   if trained:
    assert (d/'adapter_model.safetensors').stat().st_size>0 and (d/'adapter_config.json').exists()
    assert sum(r['prompts'] for r in log if r['epoch']==ep)==8500
   u=d/'unseen' if trained else Path('results/hm_dev_unseen_seeded')/d.name
   spl={};hashes={}
   for sp,base,prefix,n,script in [('dev_seen',d,'dev',500,'evaluate_hm_8gpu_fp32.py'),('dev_unseen',u,'dev_unseen',540,'evaluate_hm_dev_unseen_8gpu_fp32.py')]:
    meta=read(base/(prefix+'_metrics.json'))
    assert meta['fp32_gate_passed'] and meta['evaluator_sha256']==sha(H/script)
    path=base/(prefix+'_predictions.jsonl');hashes[sp]=sha(path)
    y,p,rec=load(path,n,truth,sp)
    if n==500:
     t=freeze(y,p);candidates[ep]=p
    spl[sp]=metric(y,p,t,rec,m=='teacher')
    if spl[sp]['unique_rate']!=1 or spl[sp]['grid_rate']!=0:errors.append([k,ep,sp])
   idx=[i for i,a in enumerate(rec) if a['image_id'] not in set(truth['dev_seen'][0])]
   assert len(idx)==140 and not y[idx].any()
   novel=[rec[i] for i in idx];spl['novel140']=metric(y[idx],p[idx],t,novel,m=='teacher')
   file=R/'novel140'/k/f'epoch{ep}'/'dev_predictions.jsonl'
   file.parent.mkdir(parents=True,exist_ok=True)
   if not file.exists():file.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in novel))
   run['epochs'][ep]=dict(**t,splits=spl,predictions_sha256=hashes)
  best=run['best']=max(run['epochs'],key=lambda e:run['epochs'][e]['splits']['dev_seen']['auroc'])
  chosen[k]=candidates[best]
  ts[k]={j:run['epochs'][best][j] for j in ('threshold','fpr10_threshold')}
  ts[k].update(epoch=best,adapter=str(f/f'epoch{best}') if trained else '-',weights_sha256=sha(f/f'epoch{best}'/'adapter_model.safetensors') if trained and final else None)
 summary={sp:{} for sp in splits}
 for m in names:
  group=[a for a in runs.values() if a['method']==m]
  if group:
   for sp in splits:summary[sp][m]=dict(n=len(group),metrics=aggregate([a['epochs'][a['best']]['splits'][sp] for a in group]))
 selected_errors=[x for x in errors if runs[x[0]]['seed'] and runs[x[0]]['best']==x[1]]
 passed=False
 if final:
  assert len(runs)==20
  for m in methods:ts[m+'_ensemble']=freeze(np.array(truth['dev_seen'][1]),np.mean([chosen[key(m,s)] for s in seeds],axis=0))
  passed=not selected_errors and all(tab['M06']['metrics']['auroc']['mean']>max(tab[m]['metrics']['auroc']['mean'] for m in methods[:-1]) for tab in [summary['dev_seen'],summary['dev_unseen']])
  save(R/'frozen_hm_3seed_dev_thresholds.json',ts)
 result=dict(status=('PASS' if passed else 'NO-GO') if final else 'Dev 进行中',gate_rule='strict mean AUROC lead over every M01-M05 on both splits; 18 selected Dev checkpoints unique=100%, grid=0',all_epoch_alerts=errors,errors=selected_errors,runs=runs,summary=summary)
 save(R/'three_seed_dev_summary.json',result);publish(result)
 if final:
  save(R/'seal.json',{f:sha(R/f) for f in ['three_seed_dev_summary.json','frozen_hm_3seed_dev_thresholds.json']})
  (R/'gate.txt').write_text(result['status']+'\n')
 print(result['status'],len(runs),errors,flush=True)
if __name__=='__main__' and sys.argv[1] in ['progress','gate']:dev(sys.argv[1]=='gate')

def paired(y,pred,ts):
 rng=np.random.default_rng(42)
 counts=np.zeros((2001,len(y)),dtype=np.int32);counts[0]=1
 for c in (0,1):
  ix=np.flatnonzero(y==c)
  np.add.at(counts[1:],(np.arange(2000)[:,None],rng.choice(ix,(2000,len(ix)))),1)
 results=[]
 for s in [*seeds,'ensemble']:
  def dist(m):
   k=key(m,s);p=pred[k];t=ts[k]
   z=bootstrap_scores(y,p,t['threshold'],counts)
   point=metric(y,p,t)
   assert np.allclose(z[0],[point[j] for j in KEYS],atol=1e-12,rtol=0)
   return z
  left=dist('M06')
  for m in methods[:-1]:
   delta=left-dist(m);diff=delta[0];draws=delta[1:]
   lo,hi=np.quantile(draws,[.025,.975],axis=0)
   pv=(1+(abs(draws-diff)>=abs(diff)).sum(axis=0))/2001
   for j,k in enumerate(KEYS):
    results.append(dict(seed=s,baseline=m,metric=k,delta=float(diff[j]),low=float(lo[j]),high=float(hi[j]),p=float(pv[j])))
  for k in KEYS:
   group=sorted([x for x in results if x['metric']==k and x['seed']==s],key=lambda r:r['p'])
   assert len(group)==5
   adj=0.
   for i,x in enumerate(group):
    adj=min(1.,max(adj,(5-i)*x['p']));x.update(holm=adj,significant=adj<.05)
 return results

def blind(mode):
 from three_seal import checked
 d,ts=checked()
 if mode=='plan':
  with (R/'plan').open('w') as f:
   for m,s,k in jobs():print(k,'teacher' if m=='teacher' else 'student',ts[k]['adapter'],file=f)
  return
 truth={};pred={};runs={};agg={};ensemble={};cost={}
 for m,s,k in jobs():
  folder0=R/'blind'/k
  y,p,rec=load(folder0/'test_predictions.jsonl',1000,truth,'test_seen')
  meta=read(folder0/'test_metrics.json')
  assert meta['test_access'] and meta['fp32_gate_passed'] and meta['evaluator_sha256']==sha(H/'evaluate_hm_8gpu_fp32.py')
  pred[k]=p;meas=metric(y,p,ts[k],rec,m=='teacher')
  a=d['runs'][k];e=a['best']
  runs[k]=dict(method=m,seed=s,gpu_hours=a['gpu_hours'],best=e,epochs={e:dict(**ts[k],splits={'test_seen':meas})})
 shared=read(Path('results/hm_8row_seed42/teacher_cache/train/cache_summary.json'))['timing']['gpu_hours_sum']
 extra=sum(read(Path(f'results/hm_singlep_opcd/cache/train/time{i}.json'))['seconds'] for i in range(8))/3600
 for m in names:
  group=[a for a in runs.values() if a['method']==m]
  agg[m]=dict(n=len(group),metrics=aggregate([a['epochs'][a['best']]['splits']['test_seen'] for a in group]))
  train=sum(a['gpu_hours'] for a in group)
  cache=(shared if m in methods[1:] else 0)+(extra if m=='M06' else 0)
  cost[m]=dict(cache=cache,training=train,total=cache+train)
  if m in methods:
   k=key(m,'ensemble')
   pred[k]=np.mean([pred[key(m,s)] for s in seeds],axis=0)
   ensemble[m]=dict(n=3,metrics=aggregate([metric(y,pred[k],ts[k])]))
 ci=paired(y,pred,ts)
 res=dict(status='Test completed',runs=runs,summary={'test_seen':agg,'ensemble':ensemble},cost=cost,shared_cache_once=shared+extra,scope='3 training loops + required shared cache once per method; excludes evaluation and smoke. Ensemble thresholds fitted on mean Dev predictions before unlocking.')
 save(R/'three_seed_test_summary.json',res)
 save(R/'paired_bootstrap_holm.json',dict(comparisons=ci,unit='image_id',replicates=2000,seed=42,delta='M06 minus baseline',holm='five baselines per metric per seed or average prediction',p='two sided centered bootstrap with add-one correction'))
 table=['# HM test_seen · 3 epochs','',r'\begin{tabular}{lrrrrrrr}',r'Method & AUROC & AP & F1@.5 & F1@$t^*$ & R@5 & R@10 & Brier \\']
 for m,a in agg.items():
  def fmt(x):return f"${x['mean']:.4f}"+(rf"\pm{x['sd']:.4f}" if x['sd'] is not None else '')+'$'
  table.append(' & '.join([names[m],*[fmt(a['metrics'][k]) for k in KEYS]])+r' \\')
 (R/'main_table_latex.md').write_text('\n'.join(table+[r'\end{tabular}']))
 publish(res,True,ci)
if __name__=='__main__' and sys.argv[1] in ['plan','report']:blind(sys.argv[1])

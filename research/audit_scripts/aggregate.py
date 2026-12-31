"""Aggregate only actual seed metrics, never combine predictions across techniques or seeds."""
from plan import *
from history import table
from collections import defaultdict,Counter
from statistics import fmean,stdev
import sys
def tr(row):return {k:row[k] for k in ('priority','dataset','budget','method','method_key','tag')}
def pair(x):return (fmean(x),stdev(x) if len(x)>1 else '')
def run(d):
 sm=d/'summaries';mv=read(d/'manifest.csv');m={v['run_id']:v for v in mv}
 metrics={v['run_id']:v for v in read(sm/'per_seed_metrics.csv')}
 hc={v['run_id']:v for v in read(sm/'historical_comparison.csv')}
 groups=defaultdict(list)
 for v in mv:groups[v['dataset'],v['budget'],v['method']].append(v)
 cols=['accuracy_05','accuracy_dev','macro_f1_05','macro_f1_dev','auroc','ap','brier','ece15']
 histcols={'AUROC':('auroc','F','G'),'AP':('ap','H','I'),'F1_05':('macro_f1_05','J','K'),'F1_dev':('macro_f1_dev','L','M'),'Brier':('brier','P','Q'),'ECE':('ece15','T','U')}
 ref={r:read(r/'summary.csv') for r in (A,B,C)};bk=table()
 available=[];summary=[];rows=[];anchor=[];detail=[]
 expected={'S1':(89.77,.1697),'P20':(89.94,.1535),'S2':(89.93,.1428),'S3':(91.25,.1230),'P21':(91.54,.1224),'S4':(90.88,.1297)}
 for g,rr in groups.items():
  q=rr[0];v=tr(q);good=[x for x in rr if x['status']=='VERIFIED'];aa=[metrics[x['run_id']] for x in good]
  assert len(good)==0 or len(good)==len(rr)
  available.append(dict(**v,scope=q['scope'],seeds='|'.join(r['seed'] for r in rr),groups=len(rr),verified=len(good),partial=len(rr)-len(good),dev_files=sum(int(r['dev_found'])>0 for r in rr),test_files=sum(int(r['test_found'])>0 for r in rr),dev_n_per_run=q['dev_found'],test_n_per_run=q['test_found'],step_by_seed='|'.join(r['step'] or 'none' for r in rr),warmup=q['warmup'],unique_pairs=sum(not r['alias_of'] for r in good),status=q['status']))
  if not good:continue
  name=q['run_id'];h=hc[name];tag=q['tag'];ds=q['dataset']
  item=dict(**v,seed_count=len(aa) if q['seed']!='ref' else 0,evaluation_count=len(aa),test_n=q['test_found'],policy_alias=int(bool(q['alias_of'])),selected_by_safeproj=q['selected_by_safeproj'])
  for k in cols:item[k+'_mean'],item[k+'_sd']=pair([float(w[k]) for w in aa])
  root=Path(h['source']).parent
  task={PB:('PB' if root==A else 'Math'),HS:'HM',HU:'HM',EV:'EVADE'}[ds]
  sp={PB:('all' if root==A else 'PB'),HS:'test',HU:'unseen',EV:'test'}[ds]
  orig=tag if root!=C else 'Gated SAIP' if q['alias_of'] else q['method']
  old=[x for x in ref[root] if x['task']==task and x['split']==sp and x['method']==orig]
  assert len(old)==1,(g,orig,root,task,sp,len(old));old=old[0];assert int(old['n'])==int(q['test_expected'])
  err=[];perr=[];pitem=bk[int(h['paper_row'])] if h['paper_row'] else None
  if pitem:assert int(pitem['D'])==int(q['test_expected'])
  for label,(k,mm,ss) in histcols.items():
   scale=1 if k in ('brier','ece15') else 100
   for col,suff,refcol in [('mean','_mean' if root==C else '',mm),('sd','_std' if root==C else '_SD',ss)]:
    val=item[k+'_'+col]
    if val=='':continue
    oldval=float(old[label+suff])/(scale if root==C else 1)
    err.append(abs(val-oldval))
    if pitem and pitem.get(refcol):perr.append(abs(val-float(pitem[refcol])/scale))
  assert max(err)<1e-11 and (not perr or max(perr)<1e-11),(g,max(err),max(perr or [0]))
  summary.append(item);src=root/'summary.csv'
  detail.append(dict(**v,source=str(src),source_sha256=sha(src),source_row=json.dumps(old,ensure_ascii=False),mean_sd_max_abs_error=max(err),comparison_count=len(err),paper_sheet='Legacy_01_Table1_Main_DirectKD' if pitem else '',paper_row=h['paper_row'],paper_comparison_count=len(perr),paper_mean_sd_max_abs_error=max(perr) if perr else '',status='VERIFIED'))
  if q['priority']=='P0':
   refa,refb=expected[tag];a=item['auroc_mean']*100;b=item['brier_mean']
   assert round(a,2)==refa and round(b,4)==refb
   anchor.append(dict(method_key=tag,budget=q['budget'],method=q['method'],rho=q['rho'],selected_by_safeproj=q['selected_by_safeproj'],step_seed41=rr[0]['step'],step_seed42=rr[1]['step'],step_seed43=rr[2]['step'],auroc_percent=a,historical_auroc_percent=refa,brier=b,historical_brier=f'{refb:.4f}',matches_at_display_precision='yes',status='VERIFIED'))
  for x in aa:
   for part in ('dev','test'):
    pr='dev_' if part=='dev' else ''
    for nm,t in [('05',.5),('dev',float(x['threshold']))]:
     cells={k:int(x[pr+k+'_'+nm]) for k in ('TP','FP','TN','FN')}
     assert sum(cells.values())==int(x[pr+'n'])
     rows.append(dict(run_id=x['run_id'],physical_run=m[x['run_id']]['physical_run_id'],split=part,rule=nm,threshold=t,**cells,accuracy=x[pr+'accuracy_'+nm],macro_f1=x[pr+'macro_f1_'+nm],provenance='recomputed from archived uncalibrated scores'))
 assert len(rows)==596 and len(anchor)==6 and len(summary)==55
 for name,vals in [('method_coverage',available),('method_means',summary),('confusion_matrices',rows),('original_summary_check',detail),('p0_identity',anchor)]:dump(sm/(name+'.csv'),vals)
 strata=read(sm/'processbench_strata.csv');by=defaultdict(list);sr=[]
 for v in strata:by[v['tag'],v['population'],v['source']].append(v)
 for (tag,part,source),a in by.items():
  r=a[0]
  result=dict(**tr(r),population=part,source=source,n=r['n'],valid=r['valid'],hidden_error=r['hidden_error'],wrong_answer=r['wrong_answer'],conditional_n=r['conditional_n'],evaluation_count=len(a))
  for k in ('AUROC','AUROC_given_final_correct','hidden_error_rejection_rate_05','valid_solution_retention_rate_05','hidden_error_rejection_rate_dev','valid_solution_retention_rate_dev'):
   result[k+'_mean'],result[k+'_sd']=pair([float(v[k]) for v in a])
  sr.append(result)
 dump(sm/'processbench_strata_means.csv',sr)
 print('matched historical averages',len(detail),sum(v['comparison_count'] for v in detail),max(v['mean_sd_max_abs_error'] for v in detail),'paper mean + SD',sum(v['paper_comparison_count'] for v in detail),max(v['paper_mean_sd_max_abs_error'] or 0 for v in detail))
 print('seed averages',len(summary),'PB disaggregated',len(sr),'confusion matrices',len(rows),'P0',[(v['method_key'],v['auroc_percent'],v['brier']) for v in anchor])
if __name__=='__main__':run(Path(sys.argv[1]))

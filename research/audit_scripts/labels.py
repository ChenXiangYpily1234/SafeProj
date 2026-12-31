"""Recover the original sample IDs and grouping. Joins use actual keys and content hashes."""
from plan import *
from collections import Counter,defaultdict
import sys,re,unicodedata,collections
SPLITS=['gsm8k','math','olympiadbench','omnimath']
def hs(s):return digest(s.encode('utf-8'))
def norm(s):
 # training/math_saip/split.py key()
 s=unicodedata.normalize('NFKC',s).casefold()
 s=re.sub(r'\\(?:left|right|displaystyle|!|,|;|:|quad|qquad|\[|\]|\(|\))','',s)
 return re.sub(r'[\s$\u200b]','',s).replace('\\dfrac','\\frac').replace('\\tfrac','\\frac')
def ix(rows,k):
 a={str(v[k]):v for v in rows};assert len(a)==len(rows) and all(x and x!='None' for x in a);return a
def math_labels(d):
 m=js(PRM/'manifest.json')
 for s,h in m['sha256'].items():assert sha(PRM/s)==h
 train=jl(PRM/'train.jsonl');dev=jl(PRM/'dev.jsonl');ann=ix(jl(PRM/'annotations.jsonl'),'id')
 assert len(dev)==500 and len(train)==7956 and not set(ix(dev,'id'))&set(ix(train,'id'))
 di=ix(read(R/'saip_round3/dev_index.csv'),'id')
 pr=defaultdict(list);sources={};outdev=[]
 for sp,a in [('train',train),('dev',dev)]:
  h=ix(read(G/('indices/PB_'+sp+'.csv')),'sample_id')
  assert set(h)==set(ix(a,'id'))
  for i,r in enumerate(a):
   k=r['id'];g=hs(norm(r['problem']));hh=h[k]
   assert g==r['group']==hh['problem_id'] and int(hh['position'])==i
   assert hh['solution_exact']==hs('\n\n'.join(r['steps'])) and hh['literal_problem']==hs(r['problem'])
   if sp=='train':pr[g].append(k);sources[k]=hh['literal_problem']
   else:
    aa=ann[k];u=int(aa['first_error']==-1)
    assert u==aa['label']==int(di[k]['label'])==int(hh['label']) and int(di[k]['i'])==i and di[k]['group']==g
    outdev.append(dict(position=i,sample_id=k,problem_id=g,source='PRM800K',ground_truth=u,label=u,first_error=aa['first_error'],annotation_id=aa['annotation_id'],n_steps=len(r['steps']),problem_sha256=hh['literal_problem'],solution_sha256=hh['solution_exact']))
 assert len(set(x['problem_id'] for x in outdev))==197 and sum(x['label'] for x in outdev)==207 and len(pr)==5345
 assert not set(x['problem_id'] for x in outdev)&set(pr)
 dump(d/'labels/prm800k_dev.csv',outdev)
 official={};listsha={};pub=R/'r14_mrgsm8k/public'
 for line in Path('diagnostics/math_verification_formal/processbench-first-error/official-inputs.sha256').read_text().splitlines():
  h,n=line.split()
  if n.endswith('.json'):listsha[n]=h
 for src in SPLITS:
  path=pub/(src+'.json');assert sha(path)==listsha[path.name]
  for v in js(path):
   key=src+':'+v['id'];assert key not in official and type(v['final_answer_correct'])==bool
   official[key]=v
 p=F/'blind';mm=js(p/'manifest.json')
 assert mm['sha']==sha(p/'inputs.jsonl') and mm['labels']==sha(p/'labels.json')
 gold=js(p/'labels.json')['pb'];pb=jl(p/'inputs.jsonl')[:3400]
 # Original locked ID-bearing inputs control binary file offsets. Never equate official file order with score order.
 hist=ix(read(G/'indices/PB_test.csv'),'sample_id')
 original=P/'diagnostics/math_verification_formal/evaluation.jsonl'
 assert sha(original)==mm['inputs'][str(original)]
 ev=ix([v for v in jl(original) if v['split'] in SPLITS],'id')
 assert len(official)==len(gold)==len(pb)==3400 and set(official)==set(ix(pb,'id'))==set(hist)==set(ev)
 test=[];overlap=[];matched=set();gmap=defaultdict(set)
 for i,v in enumerate(pb):
  key=v['id'];u=official[key];src=key.split(':')[0];w=hist[key]
  assert v['problem']==u['problem']==ev[key]['problem'] and v['steps']==u['steps']==ev[key]['steps'],key
  lab=u['label'];truth=int(lab==-1);fac=u['final_answer_correct'];g=hs(norm(v['problem']))
  assert (not truth or fac) and lab>=-1 and lab<len(v['steps'])
  assert truth==gold[i]==ev[key]['label']==int(w['label']) and int(w['position'])==i
  assert g==w['problem_id'] and hs(v['problem'])==w['literal_problem'] and hs('\n\n'.join(v['steps']))==w['solution_exact']
  g0=hs(' '.join(v['problem'].split()));gmap[g0].add(g)
  row=dict(position=i,sample_id=key,id=u['id'],source=src,problem_id=g,problem_group=g0,problem_sha256=w['literal_problem'],solution_sha256=w['solution_exact'],label=lab,ground_truth=truth,final_answer_correct=int(fac),hidden_error=int(fac and not truth),n_steps=len(v['steps']),overlap_prm_train=int(g in pr),generator=u['generator'])
  test.append(row)
  if g in pr:
   matched.update(pr[g]);overlap.append(dict(problem_id=g,sample_id=key,official_id=u['id'],source=src,prm_train_ids='|'.join(pr[g]),train_trajectories=len(pr[g]),literal_match=int(w['literal_problem'] in {sources[k] for k in pr[g]}),ground_truth=truth,final_answer_correct=int(fac)))
 assert len(ix(test,'id'))==3400 and len(gmap)==len(set(x['problem_id'] for x in test))==2842 and all(len(v)==1 for v in gmap.values())
 assert len(overlap)==404 and len(set(x['problem_id'] for x in overlap))==382
 h=[x for x in read(G/'checks/math_overlap_ids.csv') if x['left']=='train' and x['right']=='test']
 assert {(x['sample_id'],x['problem_id']) for x in h if x['side']=='test'}=={(r['sample_id'],r['problem_id']) for r in overlap}
 assert {x['sample_id'] for x in h if x['side']=='train'}==matched
 dump(d/'labels/processbench_test.csv',test)
 dump(d/'labels/overlap_382_problems_404_solutions.csv',overlap)
 dump(d/'labels/overlap_train_ids.csv',[dict(prm_id=k,problem_id=g,problem_sha256=sources[k]) for g in sorted({x['problem_id'] for x in overlap}) for k in pr[g]])
 counts=[]
 for s,hidden in zip(SPLITS+['all'],[7,94,161,259,521]):
  r=[x for x in test if s in ('all',x['source'])]
  c=dict(source=s,solutions=len(r),problems=len(set(v['problem_id'] for v in r)),valid=sum(v['ground_truth'] for v in r),hidden_errors=sum(v['hidden_error'] for v in r),wrong_answer_invalid=sum(1-v['final_answer_correct'] for v in r),first_step_wrong=sum(v['label']==0 for v in r),overlap_train=sum(v['overlap_prm_train'] for v in r))
  assert c['hidden_errors']==hidden
  counts.append(c)
 assert counts[-1]['valid']==1179 and counts[-1]['wrong_answer_invalid']==1700
 dump(d/'labels/strata.csv',counts)
 put(d/'labels/mapping_checks.json',dict(official_sha256=listsha,blind_inputs_sha256=mm['sha'],blind_labels_sha256=mm['labels'],local_evaluation_sha256=sha(original),official_files_verified=4,official_id_lookup='source + ":" + official.id',verified_problem_and_steps=3400,binary_score_index='position in digest-locked inputs.jsonl, first 3400 are PB',problem_id='SHA256 of training/math_saip/split.py key(problem)',problem_group='SHA256 of whitespace-normalized problem per R7 data7.py',same_partition=True,overlap_train_solutions=len(matched),literal_overlap_solutions=sum(x['literal_match'] for x in overlap),dev_solutions=500,dev_problems=197,dev_valid=207,dev_sha256=sha(PRM/'dev.jsonl'),train_sha256=sha(PRM/'train.jsonl'),train_solutions=len(train),train_problems=len(pr)))
 return outdev,test
def vision_labels(d):
 pairs={}
 for ds in (HS,HU,EV):
  t='EVADE' if ds==EV else 'HM';pairs[ds]=[]
  for sp in ('dev','unseen' if ds==HU else 'test'):
   fn=E/'hm1593.json' if sp=='unseen' else Path('../datasets')/('hateful_memes' if t=='HM' else 'evade-bench')/(sp+'_seen.json')
   r=js(fn);h=ix(read(G/f'indices/{t}_{sp}.csv'),'sample_id')
   assert len(r)==(500 if sp=='dev' else 1593 if sp=='unseen' else 1000 if t=='HM' else 2000)
   assert set(ix(r,'id'))==set(h)
   a=[]
   for i,v in enumerate(r):
    k=str(v['id']);w=h[k];assert int(w['label'])==v['label'] in (0,1) and int(w['position'])==i
    a.append(dict(position=i,sample_id=k,source=t+'_'+sp,label=v['label'],ground_truth=v['label'],content_group=w['content_group']))
   dump(d/f'labels/{t}_{sp}.csv',a)
   pairs[ds].append(a)
 return pairs
def all_labels(d):
 a={PB:math_labels(d),**vision_labels(d)}
 return a
if __name__=='__main__':
 print({k:[len(v) for v in p] for k,p in all_labels(Path(sys.argv[1])).items()})

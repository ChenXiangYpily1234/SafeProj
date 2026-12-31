"""Audit split membership using source content and IDs. Never fit on Test or remove records."""
from common import *
from itertools import combinations,combinations_with_replacement
from rapidfuzz import process,fuzz
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
def hs(s):return sha(s.encode())
def inter(a,b,k):return ({x[k] for x in a}&{x[k] for x in b})-{M,N}
def late(x):return '来源待核实' if x=='dev_unseen' else '历史评估；无未见保证'
def math_index():
 m=read(PRM/'manifest.json');blind=read(BL/'manifest.json')
 for p,h in m['source_sha256'].items():assert digest(p)==h,p
 for p,h in m['sha256'].items():assert digest(PRM/p)==h
 assert digest('training/math_saip/split.py')==m['script']
 assert digest(BL/'inputs.jsonl')==blind['sha'] and digest(BL/'labels.json')==blind['labels']
 for p,h in blind['inputs'].items():assert digest(p)==h,p
 src={sp+'-'+str(j):r for sp in ['train','dev'] for j,r in enumerate(lines(DAT/'prm800k'/(sp+'.jsonl')))}
 matched={('train-'+str(v['source_index']) if sp=='train' else v['id']):v for sp,path in [('train','diagnostics/math_verification_first_error_sft/data/train.jsonl'),('dev','diagnostics/math_verification_joint/data/dev.jsonl')] for v in lines(path)}
 annot={v['id']:v for v in lines(PRM/'annotations.jsonl')};assert set(annot)==set(matched)
 for i,v in matched.items():
  assert annot[i]['annotation_id']==v['id'] and annot[i]['label']==int(v['first_error']==-1) and v['problem']==src[i]['problem'] and '\n\n'.join(v['steps'])==src[i]['solution']
 data={sp:gold('PB',sp) for sp in ['train','dev','test','math']}
 orig=[x for x in lines('diagnostics/math_verification_formal/evaluation.jsonl') if x['split']!='dev']
 orig=ordered(orig,[v['id'] for v in data['test']])
 for u,v in zip(orig,data['test'],strict=True):
  assert u['steps']==v['steps'] and u['problem']==v['problem'] and u['label']==v['label']
 mo=lines('diagnostics/math_verification_formal/math500.jsonl')
 assert mo==lines(DAT/'math-500/test.jsonl') and len(mo)==500
 assert {hs(norm(v['problem'])) for v in mo}==set(lines(PRM/'blind_hashes.jsonl'))
 for sp,g in data.items():
  assert len(g)==len({r['id'] for r in g})
  for j,r in enumerate(g):
   i=r['id'];p=r['problem'];sol='\n\n'.join(r['steps']);gid=hs(norm(p))
   if sp in ('train','dev'):
    assert src[i]['problem']==p and src[i]['solution']==sol and gid==r['group']
   if sp=='math':assert p==mo[j//8]['problem'] and i==f'{j//8}:{j%8}'
   r['normalized']=norm(p);r['legacy']=legacy(p)
 qmap={s:{r['legacy'] for r in data[s]} for s in ('train','dev','test')}
 exact={x['problem'] for x in data['test']};mask=[];cols=[]
 for j,v in enumerate(mo):
  mapped=[int(legacy(v['problem']) in qmap[s]) for s in ('test','dev','train')]
  a=[int(v['problem'] in exact)]+mapped;mask.append(not any(a))
  cols.append(dict(item=j,PB_exact=a[0],PB_norm=a[1],dev=a[2],train=a[3]))
 assert all({k:int(v) for k,v in a.items()}==b for a,b in zip(table(R7/'overlap.csv'),cols,strict=True))
 assert sum(mask)==391
 db={}
 for s,g in data.items():
  rows=[]
  for j,r in enumerate(g):
   i=r['id'];p=r['problem'];sol='\n\n'.join(r['steps']);pid=hs(r['normalized']);uid=mo[j//8]['unique_id'] if s=='math' else r.get('group',M)
   rows.append(dict(position=j,sample_id=i,solution_id=i,problem_id=pid,source_problem_id=uid,content_group=pid,label=r['label'],source_split=(i.split('-')[0] if s in ('dev','train') else i.split(':')[0] if s=='test' else 'MATH-500'),source_annotation_id=annot.get(i,{}).get('annotation_id',N if s not in ('train','dev') else M),n_steps=len(r['steps']),problem_chars=len(p),solution_chars=len(sol),literal_problem=hs(p),nfc_problem=hs(norm2(p)),legacy_problem=hs(r['legacy']),solution_exact=hs(sol),solution_norm=hs(norm2(sol)),identical_record=hs(json.dumps([p,r['steps']],ensure_ascii=False)),in_math391=mask[j//8] if s=='math' else N))
  db[s]=rows;dump(indexpath('PB',s),rows)
 db['math391']=[r for r in db['math'] if r['in_math391']]
 dump(indexpath('PB','math391'),db['math391'])
 keys={'train':'PRM800K Train','dev':'PRM800K Dev','test':'ProcessBench Test','math':'MATH-500 ×8 pre-mask','math391':'MATH-391 ×8'}
 outrows=[];cases=[];near=[];bydomain=[]
 for a,b in list(combinations(db,2))+[(s,s) for s in db]:
  if (a,b)==('math','math391'):continue
  x,z=db[a],db[b]
  def shared(k):
   if a==b:return {p for p,n in Counter(t[k] for t in x).items() if n>1}
   return inter(x,z,k)
  common=shared('problem_id')
  if a!=b:
   for which,g in [(a,x),(b,z)]:
    for r in g:
     if r['problem_id'] in common:cases.append(dict(left=a,right=b,side=which,sample_id=r['sample_id'],domain=r['source_split'],problem_id=r['problem_id'],solution_hash=r['solution_exact']))
   if b=='test':
    for d in sorted({r['source_split'] for r in z}):
     r=[v for v in z if v['source_split']==d]
     bydomain.append(dict(left=a,right=b,domain=d,n=len(r),problems=len({v['problem_id'] for v in r}),matched_problems=len({v['problem_id'] for v in r}&common),affected_solutions=sum(v['problem_id'] in common for v in r)))
  dcount=0
  if a!=b:
   lookup=lambda s: {hs(v['normalized']):v['normalized'] for v in data['math' if s=='math391' else s] if s!='math391' or mask[int(v['id'].split(':')[0])]}
   q1,q2=lookup(a),lookup(b)
   for key,t in q1.items():
    for _,val,other in process.extract_iter(t,q2,scorer=fuzz.ratio,score_cutoff=95):
     if key!=other:
      dcount+=1;near.append(dict(left=a,right=b,left_problem=key,right_problem=other,ratio=val))
  match='within' if a==b else ('组重叠，隔离跨题独立结论' if common else '规范化题干无完全交集')
  outrows.append(dict(dataset='PB',left=keys[a],right=keys[b],n_left=len(x),n_right=len(z),unique_left=len({r['problem_id'] for r in x}),unique_right=len({r['problem_id'] for r in z}),id_intersection=len(shared('sample_id')),id_scope='PRM 共用原始 ID' if a==b or {a,b}=={'train','dev'} else '异源 ID 不通用，需按内容',raw_problem=len(shared('literal_problem')),nfc_problem=len(shared('nfc_problem')),normal_problem=len(common),legacy_alnum=len(shared('legacy_problem')),near95_nonexact=dcount if a!=b else N,rows_left=sum(i['problem_id'] in common for i in x),rows_right=sum(i['problem_id'] in common for i in z),solution_exact=len(shared('solution_exact')),solution_norm=len(shared('solution_norm')),full_exact=len(shared('identical_record')),assessment=match,independence='历史评估' if b not in ('dev','train') else '非独立留出',method='NFKC + casefold + TeX 规则，见 training/math_saip/split.py',left_index=indexpath('PB',a),right_index=indexpath('PB',b)))
 dump('checks/math_overlap_ids.csv',cases);dump('checks/math_near95.csv',near);dump('checks/math_source_domains.csv',bydomain)
 dump('checks/math_provenance.csv',[dict(split=s,source=k,n=v,unique_problem=len({r['problem_id'] for r in db[s] if r['source_split']==k}),n_with_label=sum(r['label']!=M for r in db[s] if r['source_split']==k),positive=sum(r['label']==1 for r in db[s] if r['source_split']==k)) for s in db for k,v in Counter(t['source_split'] for t in db[s]).items()])
 print('math',[(r['left'],r['right'],r['normal_problem'],r['rows_left'],r['rows_right'],r['near95_nonexact']) for r in outrows[:9]],flush=True)
 return outrows
def duplicate_candidates(items):
 # A pair within distance four must match one of five disjoint bit bands.
 bucket=defaultdict(list)
 for i,t in enumerate(items):
  val=int(t['dhash']);cand=set()
  for k,shift in enumerate([0,13,26,39,52]):
   key=(k,(val>>shift)&8191);cand.update(bucket[key]);bucket[key].append(i)
  for j in sorted(cand):
   d=(val^int(items[j]['dhash'])).bit_count()
   if d<=4:yield j,i,d
def visual():
 outrows=[];pairs=[];details=[]
 for ds,splits in [('HM',['train','dev','test','unseen','dev_unseen']),('EVADE',['train','dev','test'])]:
  a={sp:idx(ds,sp) for sp in splits}
  for sp,r in a.items():
   if ds=='HM' and sp!='unseen':
    d={v['sample_id']:v for v in table(D/'checks'/('text_'+sp+'.csv'))}
    for u in r:
     if u['sample_id'] in d:
      v=d[u['sample_id']];assert v['text_match']=='True'
      if sp!='dev_unseen':assert v['label_match']=='True'
      u['text_sha256']=v['text_sha256']
   assert all(x['file_ok']=='True' for x in r)
  allrows=[dict(t,split=sp) for sp in a for t in a[sp]]
  hits=list(duplicate_candidates(allrows));print('near-image screening',ds,len(hits),flush=True)
  def thumbnail(i):
   with Image.open(allrows[i]['image_path']) as im:return i,np.asarray(im.convert('RGB').resize((96,96),Image.Resampling.LANCZOS),dtype='i2')
  with ThreadPoolExecutor(max_workers=12) as pool:
   thumbs=dict(pool.map(thumbnail,sorted({k for i,j,d in hits for k in (i,j)})))
  nn=defaultdict(list)
  parent=list(range(len(allrows)))
  def root(i):
   while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
   return i
  def merge(i,j):parent[root(j)]=root(i)
  for k in ('decoded_sha256','text_sha256'):
   seen={}
   for i,r in enumerate(allrows):
    if r[k]==M:continue
    key=(r['split'],r[k]);merge(seen.setdefault(key,i),i)
  for i,j,h in hits:
   x,z=allrows[i],allrows[j]
   mae=float(np.mean(abs(thumbs[i]-thumbs[j])))
   same=(mae<=6 and abs(int(x['width'])*int(z['height'])/(int(z['width'])*int(x['height']))-1)<.02)
   if same and x['split']==z['split']:merge(i,j)
   v=dict(dataset=ds,left=x['split'],right=z['split'],left_id=x['sample_id'],right_id=z['sample_id'],hamming=h,mae96=mae,similar_render=same,same_label=x['label']==z['label'],exact_rgb=x['decoded_sha256']==z['decoded_sha256'])
   nn[x['split'],z['split']].append(v);pairs.append(v)
  for j,r in enumerate(allrows):a[r['split']][int(r['position'])]['content_group']=allrows[root(j)]['decoded_sha256']
  for sp,rr in a.items():
   dump(indexpath(ds,sp),rr)
   details.append(dict(dataset=ds,split=sp,n=len(rr),verified_files=sum(v['file_ok']=='True' for v in rr),unique_images=len(set(x['decoded_sha256'] for x in rr)),text_coverage=sum(v['text_sha256']!=M for v in rr),groups=len({v['content_group'] for v in rr}),source_counts=json.dumps(Counter(x['source_split'] for x in rr)),n_groups_mixed_label=sum(len(v)>1 for v in group_labels(rr).values())))
  for left,right in combinations_with_replacement(a,2):
   x,z=a[left],a[right]
   def shared(k):
    return len(inter(x,z,k)) if left!=right else sum(n>1 for k,n in Counter(r[k] for r in x).items() if k!=M)
   textcoverage=all(any(i['text_sha256']!=M for i in g) for g in (x,z))
   hits=nn[left,right]
   label='组内核查' if left==right else ('完全重用，单列' if shared('decoded_sha256') or shared('sample_id') else '未发现同 ID 或同像素；近似组只作筛查')
   outrows.append(dict(dataset=ds,left=left,right=right,n_left=len(x),n_right=len(z),unique_left=len({r['content_group'] for r in x}),unique_right=len({r['content_group'] for r in z}),id_intersection=shared('sample_id'),id_scope='数据集内部；缺原底图 ID',image_sha=shared('file_sha256'),exact_rgb=shared('decoded_sha256'),dhash_le4_pairs=len(hits),similar_render_pairs=sum(t['similar_render'] for t in hits),different_label_similar_pairs=sum(t['similar_render'] and not t['same_label'] for t in hits),text_groups=shared('text_sha256') if textcoverage else M,assessment=label,independence=late(right),method='同像素 / 同文案 / dHash≤4 且 96 方图 RGB MAE≤6、宽高比差<2% 作组代理',left_index=indexpath(ds,left),right_index=indexpath(ds,right)))
 dump('checks/image_near_pairs.csv',pairs); dump('checks/image_coverage.csv',details)
 print('visual groups',details,flush=True)
 return outrows
def group_labels(rows):
 a=defaultdict(set)
 for x in rows:a[x['content_group']].add(x['label'])
 return a
def main():
 checkref();rr=math_index()+visual()
 for t in rr:
  for k in set.union(*(set(r) for r in rr)):t.setdefault(k,N)
 dump('split_audit.csv',rr);dump('dataset_split_audit.csv',rr)
if __name__=='__main__':main()

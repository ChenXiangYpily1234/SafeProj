"""Shared read-only I/O and numerical helpers. All outputs below this audit."""
from pathlib import Path
import os,csv,json,hashlib,math,sys,re,unicodedata,collections,functools,io
from collections import Counter,defaultdict
import numpy as np
from scipy.special import expit
D=Path(__file__).resolve().parents[1]; ROOT=D.parent
os.chdir(ROOT)
assert D.name=='safeproj_gate_audit' and not D.is_symlink()
R=Path('results'); DAT=Path('../datasets'); PRM=R/'math_prm800k_seed42/data'; BL=R/'math_track_c_final_closure/blind'
R3=R/'saip_round3';R5=R/'saip_round5';R6=R/'saip_round6';R7=R/'round7_shrinkage_closure';R8=R/'round8_unified_maintable';R10=R/'round10_review_response';AX=R/'audit_export'
HM=DAT/'hateful_memes'; EV=DAT/'evade-bench'; UN=R/'acl_arr_rebuttal_exp/supplement/hm1593.json'
SEEDS=(41,42,43)
M='MISSING'; N='NA'
def rel(p):return os.path.relpath(p,ROOT)
def out(name):
 p=D/name
 if not p.resolve().is_relative_to(D) or p.is_symlink():raise ValueError(p)
 p.parent.mkdir(exist_ok=True,parents=True)
 return p
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
 with Path(p).open(encoding='utf-8-sig') as f:return json.load(f)
def lines(p):
 with Path(p).open(encoding='utf-8-sig') as f:return [json.loads(x) for x in f if x.strip()]
def table(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(name,rows,cols=None):
 rows=list(rows)
 if cols is None:cols=list(dict.fromkeys(k for r in rows for k in r))
 with out(name).open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,cols,lineterminator='\n',restval=M)
  w.writeheader()
  for r in rows:
   w.writerow({k:(M if v is None or isinstance(v,str) and not v else v) for k,v in r.items()})
def dumpjson(name,obj):
 out(name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item() if hasattr(x,'item') else str(x))+'\n')
def text(name,s):out(name).write_text(s,encoding='utf8')
def ordered(rows,ids,key='id'):
 d={str(x[key]):x for x in rows}
 assert len(d)==len(rows)==len(ids) and set(d)==set(ids),(len(d),len(rows),len(ids),list(set(d)-set(ids))[:2])
 return [d[i] for i in ids]
def vhash(v,dtype='<f8'):return sha(np.asarray(v,dtype=dtype,order='C').tobytes())
def ihash(ids):return sha(('\n'.join(map(str,ids))+'\n').encode())
def gold(ds,sp):
 if ds=='PB':
  if sp in ('train','dev'):
   a=lines(PRM/(sp+'.jsonl')); lab={r['id']:r['label'] for r in lines(PRM/'annotations.jsonl')}
   return [dict(r,label=lab.get(r['id'],M)) for r in a]
  x=lines(BL/'inputs.jsonl'); t=read(BL/'labels.json')
  if sp=='test':return [dict(r,label=y) for r,y in zip(x[:3400],t['pb'],strict=True)]
  if sp=='math':return [dict(r,label=int(y)) for r,y in zip(x[3400:],np.ravel(t['math']),strict=True)]
 if ds=='HM' and sp=='unseen':return read(UN)
 return read((HM if ds=='HM' else EV)/((sp+'_seen' if sp in ('dev','test') else sp)+'.json'))
def indexpath(ds,sp):return 'indices/'+ds+'_'+sp+'.csv'
def idx(ds,sp):return table(D/indexpath(ds,sp))
def readids(ds,sp):return [i['sample_id'] for i in idx(ds,sp)]
def yget(ds,sp):return np.array([int(i['label']) for i in idx(ds,sp)])
def ids_y(g):return [v['id'] for v in g],np.array([v['label'] for v in g])
def groups(ds,sp):
 a=idx(ds,sp)
 return np.array([i['problem_id'] if ds=='PB' else i['content_group'] for i in a])
def norm(s):
 s=unicodedata.normalize('NFKC',s).casefold()
 s=re.sub(r'\\(?:left|right|displaystyle|!|,|;|:|quad|qquad|\[|\]|\(|\))','',s)
 return re.sub(r'[\s$\u200b]','',s).replace('\\dfrac','\\frac').replace('\\tfrac','\\frac')
def norm2(s):return ' '.join(unicodedata.normalize('NFC',s).split())
def legacy(s):return re.sub('[^a-z0-9]','',s.lower())
def meanrisk(p,y):return float(np.mean(np.square(np.asarray(p)-y)))
def sstat(v):return float(np.mean(v)),float(np.std(v,ddof=1)) if len(v)>1 else N
def ci(v):return tuple(map(float,np.quantile(v,[.025,.975])))
def sourcehash(paths):
 pairs=[(rel(f),digest(f)) for f in sorted(set(map(Path,paths)))]
 return sha(''.join(f'{h}  {p}\n' for p,h in pairs).encode()),pairs
def checkref():
 assert digest('main.pdf')==read(D/'protocol_frozen.json')['reference'],'PDF changed since audit registration'
 for line in (D/'registration.sha256').read_text().splitlines():
  h,a=line.split('  '); assert digest(D/a)==h

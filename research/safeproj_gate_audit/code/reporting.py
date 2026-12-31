"""Presentation only. Values, CIs and contrasts are taken from the unrounded CSVs."""
from common import *
@functools.lru_cache(None)
def data(f):return table(D/(f+'.csv'))
def subset(f,**kw):
 return [r for r in data(f) if all(r[k]==str(v) for k,v in kw.items())]
def only(f,**kw):
 rows=subset(f,**kw)
 if len(rows)!=1:raise ValueError((f,kw,len(rows)))
 return rows[0]
def num(v,d=6,sign=False):
 if str(v) in (M,N,'','None','nan'):return '—'
 return format(float(v),('+' if sign else '')+'.'+str(d)+'f')
def dx(v,d=6):return num(v,d,True)
def pct(v,d=2):
 return num(100*float(v),d)+'%' if str(v) not in (M,N,'','None','nan') else '—'
def inter(x,y,d=6):return f'[{num(x,d)}, {num(y,d)}]' if x not in (M,N) else '—'
def md(keys,rows):
 def fmt(row):
  assert len(row)==len(keys),(keys,row)
  return '| '+' | '.join(str(x).replace('|','/').replace('\n',' ') for x in row)+' |'
 return '\n'.join([fmt(keys),fmt(['---']*len(keys))]+[fmt(row) for row in rows])
def prob(z):return num(z,5)
def report(file,body):
 checkref()
 body=body.strip()+'\n'
 for a in re.findall(r'\]\(([^)]+)\)',body):
  if not (D/a).exists():raise FileNotFoundError(a)
 text(file+'.md',body)
 print(file,len(body))
def both(r,k='Student'):return dx(r[k])+' '+inter(r[k+'_lo'],r[k+'_hi'])
alias=dict(HM_seen='HM seen',HM_unseen='HM unseen',HM_seen_rescored='HM seen 同环境复评',EVADE='EVADE',EVADE_InternVL25='EVADE IV2.5',EVADE_InternVL3_14B='EVADE IV3 14B',EVADE_Qwen35_W50='EVADE Qwen3.5 W50',HM_Qwen3='HM',HM_IV='HM IV3',HM_Qwen25VL_test='HM Qwen2.5 seen')
def task(x):
 if x.startswith('R6_Llama_'):return 'Llama '+x[9:].replace('_','/')
 if x.startswith('PB') and x[2:3].isdigit():return 'PB '+x[2:].replace('_MATH391',' MATH-391').replace('_','/')
 return alias.get(x,x)
def pl(sp):return dict(test='ProcessBench',math391='MATH-391',dev='Dev')[sp]
def base():return dict(gate=data('gate_audit'),sig=data('core_paired_significance'))


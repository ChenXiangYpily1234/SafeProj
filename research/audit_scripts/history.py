"""Cross-check by fixed method+seed keys after Dev choices are locked."""
from plan import *
from functools import lru_cache
import numpy as np,zipfile,xml.etree.ElementTree as ET,re
@lru_cache(None)
def rows(p):return read(p)
def historic(r):
 tag=r['tag'];ds=r['dataset'];task='Math' if ds==PB else r['task'];sp='PB' if ds==PB else r['sp'];s=str(r['seed'])
 if tag.startswith('R9_') or r['method']=='Veto Raw' or r['alias_of']:
  src=C/'seeds.csv';k=('Gated SAIP' if r['alias_of'] else r['method'])+'_'+s
  v=next(x for x in rows(src) if x['task']==task and x['split']==sp and x['name']==k)
  scale=100
 elif ds==PB and Path(r['base'])==A:
  src=A/'metrics.csv';v=next(x for x in rows(src) if x['task']=='PB' and x['split']=='all' and x['method']==tag and x['seed']==s);scale=1
 else:
  src=B/'metrics.csv';v=next(x for x in rows(src) if x['task']==task and x['split']==sp and x['name']==r['name']);scale=1
 assert int(v['n'])==r['test_expected']
 return src,v,{t:float(v[k])/(scale if t not in ['brier','ece15'] else 1) for k,t in [('AUROC','auroc'),('AP','ap'),('Brier','brier'),('F1_05','macro_f1_05'),('F1_dev','macro_f1_dev'),('ECE','ece15')]}
def table():
 # Keep physical Excel column addresses, including gaps in rows for unseeded references.
 with zipfile.ZipFile('paper.xlsx') as z:
  ss=[''.join(i.itertext()) for i in ET.fromstring(z.read('xl/sharedStrings.xml'))] if 'xl/sharedStrings.xml' in z.namelist() else []
  assert ET.fromstring(z.read('xl/workbook.xml')).findall('.//{*}sheet')[1].get('name')=='Legacy_01_Table1_Main_DirectKD'
  t={}
  for r in ET.fromstring(z.read('xl/worksheets/sheet2.xml')).iterfind('.//{*}row'):
   n=int(r.get('r'));a={}
   for c in r.iterfind('{*}c'):
    v=c.findtext('{*}v') or ''.join(c.itertext())
    if c.get('t')=='s':v=ss[int(v)]
    a[re.sub('[0-9]','',c.get('r'))]=v
   t[n]=a
  return t
def table_ref(r,t):
 ds=r['dataset'];k=r['method_key'];u=r['method']
 if ds==PB and r['budget']=='128/128':return {}
 task={HS:'HM seen',HU:'HM unseen',EV:'EVADE',PB:'PB 512'}[ds]
 opts=[(n,v) for n,v in t.items() if n>=14 and v.get('A')==task and v.get('C')==k and ((u=='SafeProj')==(v.get('B')=='Gated SAIP'))]
 assert len(opts)==1,(ds,k,opts)
 n,v=opts[0]
 return dict(paper_row=n,paper_method=v['B'],paper_auroc=float(v['F'])/100,paper_brier=float(v['P']))

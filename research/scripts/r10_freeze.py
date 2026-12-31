from pathlib import Path
import csv,json,hashlib,datetime,statistics
r=Path('results/round10_review_response')
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
methods=['Raw','HalfSAIP','FullSAIP','HalfLogitMix','FullLogitMix']
rules=dict(grid=[0,.5,1],boundaries=[.25,.75],rule='Raw if D=0 or z<0.25, Half if z<0.75, otherwise Full. z=mean((y-q0)*(q1-q0))/D',half='probability midpoint',bootstrap=10000,seed=42,student_seeds=[41,42,43],methods=methods,precision='BF16 backbone, FP32 No/Yes dot products, both allow_tf32=False',calibration='Dev500 only, per seed macro F1 threshold and Platt',HM=dict(pair=['Qwen2.5-VL-7B-Instruct','Qwen2.5-VL-3B-Instruct'],alpha=.85,T=4,epochs=3,batch=64,warmup=10,updates=399,release='SAIP gate in [0,0.5] and selected frequency >=0.75',tests=['seen','available1593']),Math=dict(pair=['Qwen3-8B','Qwen3-4B'],H=1024,L=512,T=3,alpha=.75,updates=248,release='0.30<z<0.70 and P_half>=0.75; otherwise record and stop',tests=['PB','MATH391']),order='HM then Math. Save both gates before blind evaluation. Retain failed Dev results.',disclosure='HM archived Dev diagnostics known before registration. No R10 blind test accessed.',audit_sha=sha(r/'gates.csv'))
def lock(name,d):
 f=r/name
 if f.exists():
  assert json.loads(f.read_text())['data']==d
 else:
  with f.open('x') as h:json.dump(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),data=d),h,indent=2)
lock('preregistration.json',rules)
rows=[x for x in csv.DictReader(open(r/'gates.csv')) if x['task']=='HM_Qwen25VL']
assert len(rows)==2
a=next(x for x in rows if x['method']=='SAIP')
ok=float(a['gate']) in [0,.5] and float(a['P_raw' if float(a['gate'])==0 else 'P_half'])>=.75
lock('hm_gate.lock.json',dict(prereg_sha=sha(r/'preregistration.json'),rows=rows,released=ok))
old=Path('results/round8_unified_maintable')
with (r/'jobs.csv').open('w') as h:
 w=csv.writer(h);w.writerow(['task','method','seed','status','proxy_gpu_h_per_job','proxy_n'])
 for task,pat in [('HM','hm/R8_HM_*/full/summary.json'),('Math','formal/KD_*/full/summary.json')]:
  v=[json.loads(f.read_text())['gpu_h'] for f in old.glob(pat)]
  print(task,len(v),statistics.mean(v)*15)
  for m in methods:
   for k in rules['student_seeds']:w.writerow([task,m,k,'awaiting GPUs and teacher cache' if task=='HM' and ok else 'pending Dev gate',statistics.mean(v),len(v)])

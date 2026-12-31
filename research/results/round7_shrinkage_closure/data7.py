from lock import *
import re
from sklearn.metrics import roc_auc_score,average_precision_score
manifest=js(D/'manifest.json')
assert sha(D/'labels.json')==manifest['labels'] and sha(D/'inputs.jsonl')==manifest['sha']
assert sha(O/'external.json')==js(O/'sealed.json')['input']
x=list(map(json.loads,open(D/'inputs.jsonl')))
pb=x[:3400];maths=x[3400:]
assert all(r['id']==f'{i//8}:{i%8}' and r['problem']==maths[i//8*8]['problem'] for i,r in enumerate(maths))
Y=dict(PB=np.array(js(D/'labels.json')['pb']),Math=np.array(js(D/'labels.json')['math']).flatten(),Ext=np.tile([1,0],16),Dev=y)
groups=dict(PB=[re.sub(r'\s+',' ',r['problem']).strip() for r in pb],Math=np.repeat(np.arange(500),8))
norm=lambda q:re.sub('[^a-z0-9]','',q.lower())
seen={norm(r['problem']) for r in pb}
orig={r['problem'] for r in pb}
devtrain=[{norm(v['problem']) for v in map(json.loads,open('results/math_prm800k_seed42/data/'+s+'.jsonl'))} for s in ['dev','train']]
overlap=[dict(item=i,PB_exact=int(r['problem'] in orig),PB_norm=int(norm(r['problem']) in seen),dev=int(norm(r['problem']) in devtrain[0]),train=int(norm(r['problem']) in devtrain[1])) for i,r in enumerate(maths[::8])]
keep=np.array([not any(list(r.values())[1:]) for r in overlap])
assert keep.sum()==391
def credit(z,t):
 z=z.reshape(-1,8);mask=z==z.max(1,keepdims=True)
 return (t.reshape(-1,8)*mask).sum(1)/mask.sum(1)
def val(r,task):return raw(R/task/(r['name']+'.f32'))
def aggregate(rows,keys):
 out=[]
 for k in dict.fromkeys(tuple(r[s] for s in keys) for r in rows):
  a=[r for r in rows if tuple(r[s] for s in keys)==k];d=dict(zip(keys,k))
  assert len(a)==3
  for key in a[0]:
   if key in keys or key=='seed':continue
   vals=[r[key] for r in a]
   if key=='n':d[key]=vals[0];continue
   if vals[0]=='':d[key]='';d[key+'_SD']='';continue
   d[key]=np.mean(vals);d[key+'_SD']=np.std(vals,ddof=1)
  out.append(d)
 return out
def run():
 assert sha(R/'freeze.csv')==(R/'dev.lock').read_text()
 dump('overlap',overlap)
 length=np.array([len(r['steps']) for r in pb]);domains=np.array([r['id'].split(':')[0] for r in pb])
 masks={'all':length>=0,'1–5':length<=5,'6–10':(length>5)&(length<=10),'11+':length>10,**{d:domains==d for d in sorted(set(domains))}}
 qa=[];flags=[];results=[];terms=[];_,_,q=devdata()
 def audit(name,task,z):
  hit=np.flatnonzero(4*z==np.rint(4*z));u=len(np.unique(z))/len(z)
  assert np.isfinite(z).all()
  qa.append(dict(name=name,task=task,n=len(z),unique=u,hits=len(hit),grid=len(hit)/len(z),status='FLAG' if len(hit) or u<.995 else 'PASS'))
  for j in hit:flags.append(dict(name=name,task=task,index=j,z=z[j]))
 for r in read(R/'freeze.csv'):
  m=r['method'];s=int(r['seed']);name=r['name']
  if m in names:
   for k in [62,124,186,248]:audit(name,'dev'+str(k),raw(Path(r['folder']).parent/f'step{k}/dev.f32'))
  for task in Y:
   if task=='Math' and m in extras:continue
   z=val(r,task);t=Y[task];assert len(z)==len(t)
   audit(name,task,z)
   p=expit(z);pi=expit(z+float(r['intercept']));pp=expit(z*float(r['platt_a'])+float(r['platt_b']))
   if task in ['PB','Dev']:
    row=dict(task=task,method=m,seed=s,teacher='',imitation='',cross='',student=risk(t,p),error='')
    if task=='Dev':
     a=q[m];v=[risk(t,a),risk(p,a),2*np.mean((p-a)*(a-t))]
     e=abs(sum(v)-row['student']);assert e<1e-12
     row.update(teacher=v[0],imitation=v[1],cross=v[2],error=e)
    terms.append(row)
   slices=masks if task=='PB' else {'all':np.ones(len(t),bool)}
   if task=='Math':slices['noPB']=np.repeat(keep,8)
   for label,f in slices.items():
    yy=t[f];a=p[f];zz=z[f]
    bonus=credit(zz,yy).mean() if task=='Math' else ''
    if task=='Ext':bonus=((np.sign(zz[::2]-zz[1::2])+1)/2).mean()
    results.append(dict(task=task,split=label,method=m,seed=s,n=len(a),Brier=risk(yy,a),Intercept=risk(yy,pi[f]),Platt=risk(yy,pp[f]),AUROC=roc_auc_score(yy,zz),AP=average_precision_score(yy,zz),F1_05=macro_f1_at_threshold(yy,a,.5),F1_dev=macro_f1_at_threshold(yy,a,float(r['threshold'])),ECE=np.abs(np.bincount(np.minimum(14,(a*15).astype(int)),weights=a-yy)).sum()/len(a),BoN_or_pair=bonus))
 for k,v in [('metrics',results),('summary',aggregate(results,['task','split','method'])),('terms',terms),('decomp',aggregate(terms,['task','method'])),('audit',qa)]:dump(k,v)
 dump('flags',flags or [dict(name='none',task='',index='',z='')])
 print('audited',len(qa),'FLAG',sum(a['status']=='FLAG' for a in qa),len(flags))
if __name__=='__main__':run()

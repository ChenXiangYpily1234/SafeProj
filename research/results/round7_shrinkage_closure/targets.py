from project import *
from sklearn.metrics import roc_auc_score
R=Path(__file__).parent
names=['R7_ShrinkMix_512_512','R7_P2_SAIP_128_512','R7_P2_SAIP_512_128','R7_ShrinkMix_512_128']
def new(d):return {k:(d[a]+d[b])/2 for k,(a,b) in zip(names,[('S3','S10'),('S1','S5'),('S3','S8'),('S3','QM10')])}
def read(f):return list(csv.DictReader(open(f)))
def devdata():
 rows=read('results/saip_round3/dev_index.csv');y=np.array([int(v['label']) for v in rows])
 db={};d={}
 for f in ['pilot','new']:db.update(data(Path('results/saip_round3')/f))
 n=[int(v['steps']) for v in rows]
 z={h:np.array([db[i,0,h]['z'] for i in range(500)]) for h in [128,512]}
 b={h:np.array([[db[i,j+1,h]['z'] if j<m else np.inf for j in range(max(n))] for i,m in enumerate(n)]) for h in z}
 for h,l,k,m in [(128,128,'S2','QM00'),(128,512,'S5','QM01'),(512,128,'S8','QM10'),(512,512,'S4','S10')]:
  d[k]=solver(z[h],b[l])();d[m]=mix(z[h],b[l])
  s='0' if h==128 else '1';p=d['S1' if s=='0' else 'S3']=expit(z[h]/3)
  if h==l:
   r=next(v for v in read(O/'E37_train.csv') if int(v['cap'])==h and float(v['rho'])==.5)
   d['P1'+s]=expit(logit(d[k])+float(r['bias']));d['P2'+s]=(p+d[k])/2;d['P3'+s]=solver(z[h],b[l])(float(r['shift']))
 d.update(new(d));return rows,y,d
if __name__=='__main__':
 a=read(P/'E28_targets.csv');b=read(O/'targets_B.csv')
 assert len(a)==len(b)==7956 and all(u['id']==v['id'] for u,v in zip(a,b))
 d=new({m:np.array([float(r[m]) for r in (b if m=='QM10' else a)]) for m in ['S1','S3','S5','S8','S10','QM10']})
 _,y,q=devdata()
 with open(R/'targets_7.csv','x') as f:
  w=csv.writer(f);w.writerow(['i','id',*names]);w.writerows(zip(range(len(a)),[r['id'] for r in a],*d.values()))
 for k,v in d.items():print(k,*map(float,[v.mean(),v.std(),(v>.99).mean(),(v<.01).mean(),np.mean((q[k]-y)**2),roc_auc_score(y,q[k])]))

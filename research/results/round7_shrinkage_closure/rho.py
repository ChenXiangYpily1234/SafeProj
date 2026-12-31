from targets import *
import os
assert os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path.insert(0,'training')
import saip_risk as core
from sklearn.model_selection import GroupKFold
def dump(name,rows):
 with open(R/(name+'.csv'),'w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def risk(y,q):return np.mean((q-y)**2)
def main():
 d,y,q=devdata();g=[a['group'] for a in d];assert len(set(g))==197
 out=[];folds=[];grid=np.arange(5)/4
 def add(task,tag,source,y,g,p,u):
  a,b=risk(y,p),risk(y,u);den=np.mean((p-u)**2)
  r=np.clip(.5+(a-b)/(2*den),0,1) if den else 0
  assert np.isclose(r,np.clip(((y-p)*(u-p)).mean()/den,0,1)) if den else True
  sq=((p-y)[:,None]+(u-p)[:,None]*grid)**2;pred=np.empty(len(p));ff=[]
  for j,(tr,va) in enumerate(GroupKFold(5).split(y,y,g)):
   i=sq[tr].mean(0).argmin();pred[va]=sq[va,i];ff.append(grid[i])
   folds.append(dict(task=task,cell=tag,source=source,fold=j,n=len(va),rho=grid[i],risk=pred[va].mean(),**{f'grid{v}':w for v,w in zip(grid,sq[va].mean(0))}))
  out.append(dict(task=task,cell=tag,source=source,Raw=a,SAIP=b,delta=a-b,disagreement=den,rho=r,gridOOF=grid[sq.mean(0).argmin()],fold_choices='/'.join(map(str,ff)),foldwiseRisk=pred.mean()))
 for task in ['HM','EVADE']:
  ids,t,gr,x=core.load(task,'Qwen3');pp=core.features(task,x)[0];add(task,'Dev','Teacher',t,gr,pp['Raw'],pp['SAIP'])
 for h,l,k in [(128,128,'S2'),(128,512,'S5'),(512,128,'S8'),(512,512,'S4')]:
  m='S1' if h==128 else 'S3';tag=f'{h}/{l}'
  add('PRM',tag,'Teacher',y,g,q[m],q[k])
  def student(m):
   def best(s):
    vals=[expit(np.fromfile(P/f'formal/KD_{m}_{s}/full/step{j}/dev.f32','f').astype(float)) for j in [62,124,186,248]]
    return min(vals,key=lambda v:risk(y,v))
   return np.concatenate([best(s) for s in [41,42,43]])
  add('PRM',tag,'Student proxy',np.tile(y,3),np.tile(g,3),student(m),student(k))
 dump('rho',out);dump('folds',folds)
if __name__=='__main__':main()

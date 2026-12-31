"""Analytical unit tests kept separate from observations. No mock records in experiment tables."""
from gates import *
from bootstrap import weights,design
from significance import scoredraws,roc_auc_score
from samples import threshold,mf1
def main():
 checkref()
 for i,a,b in [(1,0,0),(2,.5,0),(4,.5,0),(5,.5,.5),(6,1,.5),(7,1,1),(8,1,1)]:
  v=scalar(np.zeros(8),np.ones(8),np.arange(8)<i)
  assert v['gamma']==i/8 and v['A']==v['B']==a and v['C']==b
  if i in (2,5,6,7):assert v['float_critical'] and v['tie']!='none'
 r=scalar(np.array([.2,.8]),np.array([.2,.8]),np.array([0,1]))
 assert r['gamma']==N and r['D_zero'] and (r['A']==r['B']==r['C']==0)
 tiny=scalar(np.zeros(4),np.full(4,2.**-44),np.ones(4))
 assert tiny['D']==2.**-88 and tiny['gamma']==2.**44 and tiny['A']==tiny['C']==1.
 print('analytical checks: tie, degenerate, small D, interior passed')
 z=np.array([1.,0.,2.,1.,2.,2.,-1.]);y=np.array([1,0,0,0,1,1,1])
 weights0=np.stack([np.arange(7)+1,np.ones(7),[1,2,3,4,0,0,0]]).astype('<u2')
 m=scoredraws(weights0,y,z)
 for i,x in enumerate(weights0):
  ix=np.repeat(np.arange(len(y)),x.astype(int));assert abs(roc_auc_score(y[ix],z[ix])-m[i,1])<1e-13
 print('ties AUROC vs expanded sklearn passed')
 for ds,sp in [('PB','dev'),('HM','dev'),('EVADE','dev'),('PB','test'),('HM','test'),('EVADE','test')]:
  yy,units,i,cnt,strata=design(ds,sp)
  v=weights(ds,sp,n=200,expand=False);w=weights(ds,sp,n=200)
  assert np.all(v[:,i]==w)
  for s in strata:assert np.all(v[:,s].sum(1)==len(s))
  assert len(yy)==len(readids(ds,sp))
  print(ds,sp,len(units),len(yy),'group/strata checks passed')
 print('all independent tests passed')
if __name__=='__main__':main()

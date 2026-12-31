"""E3. Use one weight matrix per dataset, design and size for both selectors.
No resampling of fitted models or Test samples. Archive full draw-level summaries.
"""
from gates import *
from bootstrap import B,FRACTIONS,weights,drawinfo,stat_cols
from itertools import product
TIERS=(0.,.5,1.)
def cachefile(k,f,mode='group'):
 return f'draws/{"clusters" if mode=="group" else "labels"}/{k}_{int(f*100)}.npz'
def experiment(k,ds,x0,x1,y,w,f,mode,group):
 a,b=x0,x1
 u=b-a;n=w.sum(1)
 assert len(y)==len(a)==len(b)==w.shape[1] and np.all(y==yget(ds,'dev')) and min(n)>0
 terms=np.c_[(a-y)**2,(b-y)**2,(a+.5*u-y)**2,u*u,(y-a)*u]
 r0,r1,rh,d,m=((w@terms)/n[:,None]).T
 with np.errstate(divide='ignore',invalid='ignore'):
  g=m/d;gg=(r0-r1+d)/(2*d)
  direct=np.clip(g,0.,1.);prox=np.clip((r0-r1)/d,0.,1.)
  other=np.clip(2*g-1,0.,1.)
 ok=d>0;assert ok.any()
 tol=np.maximum(1e-12,8*abs(g-gg))
 near=(np.min(abs(g[:,None]-[.25,.75,.625,.875]),axis=1)<=tol)&ok
 for v in [direct,prox]:v[~ok]=0.
 qd=Q(direct);qp=Q(prox);risks=np.c_[r0,rh,r1]
 grid=1-.5*risks[:,::-1].argmin(1);grid[~ok]=0.
 critical=[]
 redo=np.flatnonzero(near | (qd!=grid) | ((qp!=Q(other))&ok))
 for j in redo:
  ids=np.repeat(np.arange(len(a)),w[j].astype(int));v=scalar(a[ids],b[ids],y[ids])
  for key,vec in [('A',grid),('B',qd),('C',qp),('r_plain',direct),('r_prox',prox),('gamma',g)]:vec[j]=v[key]
  critical.append(dict(setting=k,fraction=f,design=mode,draw=j,gamma=v['gamma_high_precision'],tie=v['tie'],D=v['D']))
 assert np.all(qd==grid)
 base=scalar(a,b,y)
 ig=np.arange(len(w));rd=risks[ig,(qd*2).astype(int)];rp=risks[ig,(qp*2).astype(int)]
 assert np.all((qp<=qd)&(rp-rd>=-1e-14))
 diff=qp!=qd
 switch_d=qd!=base['A'];switch_p=qp!=base['C']
 ident=dict(setting=k,dataset=ds,scope=group,design=mode,**drawinfo(ds,'dev',f,mode))
 row=dict(**ident,status='VERIFIED',full_gamma=base['gamma'],full_direct=base['A'],full_prox=base['C'],plain_margin=base['plain_boundary_gamma'],prox_margin=base['prox_boundary_gamma'],
          original_D=base['D'],rows_min=min(n),rows_mean=n.mean(),rows_max=max(n),D_zero=int(sum(~ok)),D_min_positive=d[ok].min(),gamma_median=np.median(g[ok]),
          **stat_cols('gamma',g[ok]),gamma_sd=np.std(g[ok],ddof=1),gamma_error_max=np.max(abs(g[ok]-gg[ok])),prox_error_max=np.max(abs(prox[ok]-other[ok])),
          critical_count=len(critical),direct_stay=1-switch_d.mean(),prox_stay=1-switch_p.mean(),direct_switch=switch_d.mean(),prox_switch=switch_p.mean(),
          switch_delta_prox_minus_direct= switch_p.mean()-switch_d.mean(),disagreement_rate=diff.mean(),disagreements=diff.sum(),
          target_brier_direct=rd.mean(),target_brier_prox=rp.mean(),**stat_cols('target_brier_delta',rp-rd),raw_target_brier=r0.mean(),
          **stat_cols('continuous_direct',direct),**stat_cols('continuous_prox',prox),distribution=cachefile(k,f,mode),weight_sha256=vhash(w,'<u2'))
 trans=[]
 for i,j in product(TIERS,repeat=2):
  count=int(np.sum((qd==i)&(qp==j)))
  trans.append(dict(**ident,direct=i,prox=j,count=count,proportion=count/B,conditional_on_direct=count/np.sum(qd==i) if np.any(qd==i) else N))
 assert sum(r['count'] for r in trans)==B
 for name,v in [('direct',qd),('prox',qp)]:
  for ix,val in zip(['raw','half','full'],TIERS):row[name+'_'+ix]=np.mean(v==val)
 # quantile intervals describe Dev draws (not Test intervals)
 np.savez_compressed(out(row['distribution']),draw=np.arange(B),rows=n,R0=r0,Rhalf=rh,R1=r1,D=d,gamma=g,rho_direct=direct,rho_prox=prox,Q_direct=qd,Q_prox=qp,R_direct=rd,R_prox=rp)
 return row,trans,critical
def sets():
 for k,s in SET.items():
  a,b,y=dev(k)[:3];yield k,s.ds,a,b,y,'Table15'
 for r in table(D/'disagreement_settings.csv'):
  if r['status']!='VERIFIED' or r['H']==N:continue
  h,l=int(r['H']),int(r['L']);fam=r['family'];k=r['candidate']
  if fam in ('R3_Qwen','R10_H1024') and f'PB{h}_{l}' in SET and (fam=='R10_H1024')==(h==1024):continue
  a,b=mathq(fam,h,l)[:2];y=yget('PB','dev');assert abs(scalar(a,b,y)['gamma']-float(r['gamma']))<1e-11
  yield k,'PB',a,b,y,'E4-selected' if r['selected']=='True' else 'other cached'
def main():
 checkref();summary=[];mat=[];edge=[]
 settings=list(sets())
 for ds,mode in [('PB','group'),('HM','group'),('EVADE','group'),('HM','labels'),('EVADE','labels')]:
  for f in FRACTIONS:
   w=weights(ds,'dev',f,mode)
   for k,ds1,a,b,y,group in settings:
    if ds!=ds1:continue
    rec,trans,critical=experiment(k,ds,a,b,y,w,f,mode,group)
    if f==1:print(k,mode,rec['direct_switch'],rec['prox_switch'],rec['disagreement_rate'],flush=True)
    summary.append(rec);mat.extend(trans);edge.extend(critical)
 dump('dev_stability.csv',[r for r in summary if r['scope']=='Table15' and r['design']=='group'])
 dump('candidate_stability.csv',[r for r in summary if r['scope']!='Table15'])
 dump('checks/vision_label_stability.csv',[r for r in summary if r['design']=='labels'])
 dump('tier_transition_matrix.csv',mat)
 dump('checks/bootstrap_critical.csv',edge,['setting','fraction','design','draw','gamma','tie','D'])
 print('records',len(summary),'cells',len(mat),'critical',len(edge))
if __name__=='__main__':main()

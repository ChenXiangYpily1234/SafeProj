from pathlib import Path
import torch,json,csv,inspect
R=Path(__file__).resolve().parent
methods=['AMiD','CSD','AED']
def cache(ds):
 if ds=='HM':d={v['image_id']:v['z_Y'] for v in map(json.loads,open('results/hm_singlep_opcd/cache/train/scores.jsonl'))}
 elif ds=='EVADE':d={v['id']:v['logits'][0] for f in sorted(Path('results/evade_offline_rule_seed42').glob('no_evidence_?.jsonl')) for v in map(json.loads,open(f))}
 else:d={v['id']:float(v['R8_Math512_VetoRaw']) for v in csv.DictReader(open(R.parent/'round8_unified_maintable/targets_8.csv'))}
 assert len(d)==dict(HM=8500,EVADE=7332,Math512=7956)[ds]
 return d
def objective(method,z,teacher,T):
 assert not teacher.requires_grad
 s=z/T;t=teacher/T
 def lp(x):return torch.stack([x,torch.zeros_like(x)],-1).log_softmax(-1)
 lq,lt=lp(s),lp(t);q,p=lq.exp(),lt.exp()
 if method.endswith('CSD'):return .5*q.detach().prod(-1)*(s-t).square()
 if method.endswith('AED'):
  w=1+(p*lt).sum(-1,keepdim=True)/0.6931471805599453
  return (q*((1-w)*lq-w*lt)).sum(-1)
 assert method.endswith('AMiD')
 a,b=.2,.7
 u=(.1*p.square()+.9*q.square()).sqrt()
 r=u/u.sum(-1,keepdim=True)
 return (((a*p**(a+b)+b*r**(a+b))/(a+b)-p**a*r**b)/(a*b)).sum(-1)
if __name__=='__main__':
 torch.set_num_threads(1)
 out=dict(AMiD=dict(source=['https://arxiv.org/pdf/2510.15982','https://github.com/aailab-kaist/AMiD/blob/main/distillm/losses.py'],alpha=-3,decision='官方无跨任务统一默认 α，本轮预先统一固定 α = -3 作为跨任务适配决策，不在测试集调参。来源 GSM8K Qwen2，论文 p.20',formula='h=(1-alpha)/2=2; u=(0.1*p^h+0.9*q^h)^(1/h); r=u/sum(u); a=.2,b=.7; D_AB=sum_i ((a*p_i^(a+b)+b*r_i^(a+b))/(a+b)-p_i^a*r_i^b)/(a*b)'),CSD=dict(source='https://arxiv.org/pdf/2509.25837 Eq 8 Code 1 SS',formula='0.5*sg[Q(1-Q)]*(s-t)^2'),AED=dict(source=['https://arxiv.org/pdf/2608.14685 Eqs 5,12','https://github.com/ShizhenL1/AED/blob/main/src/AED_kd/full_vocab.py','https://github.com/ShizhenL1/AED/blob/main/scripts/train.sh'],formula='H=-sum p_i ln p_i; w=1-H/ln 2; L=sum q_i[(1-w) ln q_i-w ln p_i]',official_T=1,mode='full, no clamp, no fixed lambda',adaptation='Single fixed decision prefix, binary support. Original generation loop (8 generations) unnecessary for this conditional loss.'),notation='s=z_S/T,t=z_T/T, Q=sigmoid(s), q=(Q,1-Q), p=(sigmoid(t),1-sigmoid(t))',uses_train_labels=False,cache_reader=inspect.getsource(cache),tests={})
 for ds,T in [('HM',4),('EVADE',4),('Math512',3)]:
  vals=list(cache(ds).values())
  for m in methods:
   z=torch.linspace(-2,2,64,requires_grad=True);logs=[]
   for i in range(10):
    teacher=torch.tensor(vals[i*64:i*64+64],dtype=torch.float32)
    l=objective(m,z,teacher,T).mean();g=torch.autograd.grad(l,z)[0]
    Q=(z.detach().double()/T).sigmoid();P=(teacher.double()/T).sigmoid()
    if m=='CSD':ref=Q*(1-Q)*(z.detach().double()-teacher.double())/T
    if m=='AED':
     w=1+(P*P.log()+(1-P)*(1-P).log())/0.6931471805599453
     ref=Q*(1-Q)*((1-w)*z.detach().double()-w*teacher.double())/T
    if m=='AMiD':
     x=(.1*P**2+.9*Q**2).sqrt();y=(.1*(1-P)**2+.9*(1-Q)**2).sqrt();r=x/(x+y)
     f=lambda a,b:(b**.2-a**.2)*b**(-.3)/.2
     ref=(f(P,r)-f(1-P,1-r))*r*(1-r)*.9*(Q/x**2+(1-Q)/y**2)*Q*(1-Q)
    err=(g-ref/(64*T)).abs().max().item()
    assert torch.isfinite(l) and torch.isfinite(g).all() and g.norm()>0 and err<1e-7
    logs.append([l.item(),g.norm().item(),err]);z=(z-g).detach().requires_grad_()
   out['tests'][ds+'_'+m]=dict(T=T,loss_gradnorm_maxerr=logs)
 out['status']='PASS'
 file=R/'formulas_2026_r9v2.json'
 with file.open('x') as f:json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False)
 assert json.loads(file.read_text())==out
 print('PASS',max(v[2] for a in out['tests'].values() for v in a['loss_gradnorm_maxerr']))
def peak(folder,rank):
 with (folder/f'peak_{rank}.json').open('x') as f:json.dump(torch.cuda.max_memory_allocated(),f)

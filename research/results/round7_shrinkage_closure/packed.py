"""Variable-length isolated attention. No changes to the evaluator or sample order."""
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from flash_attn import flash_attn_varlen_func
original=ALL_ATTENTION_FUNCTIONS['sdpa']
def route(module,q,k,v,mask,**kw):
 if not isinstance(mask,tuple):return original(module,q,k,v,mask,**kw)
 assert not kw['dropout'] and not kw['sliding_window']
 offsets,longest=mask
 args=[u[0].transpose(0,1) for u in (q,k,v)]
 o=flash_attn_varlen_func(*args,offsets,offsets,longest,longest,dropout_p=0.,softmax_scale=kw['scaling'],causal=True,deterministic=True)
 return o.unsqueeze(0),None
ALL_ATTENTION_FUNCTIONS['sdpa']=route
def score(ev,m,t,seq):
 sizes=list(map(len,seq))
 ids=torch.tensor([sum(seq,[])],device='cuda')
 offsets=torch.tensor([0]+sizes,device='cuda',dtype=torch.int32).cumsum(0,dtype=torch.int32)
 pos=torch.tensor([[j for n in sizes for j in range(n)]],device='cuda')
 h=m.model(input_ids=ids,attention_mask={'full_attention':(offsets,max(sizes))},position_ids=pos,use_cache=False).last_hidden_state
 return ev.head(m,t,h[0,offsets[1:].long()-1])
@torch.no_grad()
def check(ev,m,t,seq,rank):
 m.eval()
 a=ev.score(m,t,seq);b=score(ev,m,t,seq)
 reverse=score(ev,m,t,seq[::-1]).flip(0)
 diff=(a-b).abs();dp=(a.sigmoid()-b.sigmoid()).abs()
 print('packing_check',rank,'logit_max',float(diff.max()),'prob_mae',float(dp.mean()),'reorder',float((reverse-b).abs().max()),flush=True)
 assert torch.isfinite(b).all() and diff.max()<2 and dp.mean()<.06 and torch.allclose(reverse,b,atol=.0005,rtol=0)

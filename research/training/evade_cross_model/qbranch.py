import torch
@torch.no_grad()
def branches(t,b,rolls):
 init=t.model(**b,use_cache=True)
 dev=b.input_ids.device
 n=len(rolls)
 length=b.input_ids.shape[1]
 seq=[torch.tensor(ids or [0],dtype=torch.long,device=dev) for ids,_,_ in rolls]
 x=torch.nn.utils.rnn.pad_sequence(seq,batch_first=True)
 cache=init.past_key_values
 for l in cache.layers:
  if hasattr(l,'conv_states'):
   for key in ('conv_states','recurrent_states'):
    states=getattr(l,key)
    for j,v in states.items():
     states[j]=v.repeat_interleave(n,0)
     assert states[j].is_contiguous() and states[j].stride(0)>0
  else:l.batch_repeat_interleave(n)
 pos=torch.arange(length,length+x.size(1),device=dev)[None,:].expand(n,-1)+init.rope_deltas.reshape(1,1)
 h=t.model.language_model(input_ids=x,position_ids=pos,past_key_values=cache,use_cache=True).last_hidden_state
 return [torch.cat((init.last_hidden_state[0,-1:],h[i,:len(ids)-1])) for i,(ids,_,_) in enumerate(rolls)]

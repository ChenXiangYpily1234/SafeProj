import torch
import torch.nn.functional as F
import transformers.models.qwen3_5.modeling_qwen3_5 as q
from fla.ops.gated_delta_rule import chunk_gated_delta_rule,fused_recurrent_gated_delta_rule
from fla.modules.causal_conv1d.ops import causal_conv1d
def conv(x,w,b=None,activation=None,**kw):
 return causal_conv1d(x.transpose(1,2).contiguous(),weight=w.contiguous(),bias=b,activation=activation)[0].transpose(1,2)
def wrap(fn):
 def call(x,k,v,g,beta,initial_state,output_final_state,use_qk_l2norm_in_kernel,**kw):
  return fn(x,k,v,g=g,beta=beta,initial_state=initial_state,output_final_state=output_final_state,use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
 return call
q.torch_chunk_gated_delta_rule=wrap(chunk_gated_delta_rule)
q.torch_recurrent_gated_delta_rule=wrap(fused_recurrent_gated_delta_rule)
q.causal_conv1d_fn=conv

from qpack import extend_positions

def hidden(s,prefix,x,mask,feat):
 emb=s.model.get_input_embeddings()(x)
 emb=emb.masked_scatter((x==s.config.image_token_id).unsqueeze(-1),feat.repeat(x.size(0),1))
 pos=extend_positions(prefix,mask)
 return s.model.language_model(inputs_embeds=emb,position_ids=pos,attention_mask=mask,use_cache=False).last_hidden_state

def student(s,b,rolls,teachers,answers,heads,target,choices,denom):
 dev=b.input_ids.device
 with torch.no_grad():
  feat=torch.cat(s.model.get_image_features(b.pixel_values,b.image_grid_thw,return_dict=True).pooler_output)
  # All four branches share the original image and only add text tokens.
  prefix,_=s.model.get_rope_index(input_ids=b.input_ids,image_grid_thw=b.image_grid_thw,
                                 mm_token_type_ids=b.mm_token_type_ids,attention_mask=None)
 def batch(seq):
  x=torch.nn.utils.rnn.pad_sequence(seq,batch_first=True,padding_value=s.config.text_config.pad_token_id or 0)
  lengths=torch.tensor([len(u) for u in seq],device=dev)
  mask=(torch.arange(x.size(1),device=dev)[None,:]<lengths[:,None]).long()
  return hidden(s,prefix,x,mask,feat),lengths
 sizes=[len(a[0]) for a in rolls]
 if sum(sizes):
  h,_=batch([torch.cat((b.input_ids[0],torch.tensor(ids,dtype=torch.long,device=dev))) for ids,_,_ in rolls])
  start=b.input_ids.size(1)-1
  sh=torch.cat([h[i,start:start+n] for i,n in enumerate(sizes)])
  th=torch.cat([v for n,v in zip(sizes,teachers) if n])
  weights=torch.cat([sh.new_full((n,),1/n,dtype=torch.float32) for n in sizes if n])
  dh=[];le=torch.zeros((),device=dev)
  with torch.no_grad():
   for x,y,w in zip(sh.split(32),th.split(32),weights.split(32)):
    a=F.linear(x.float(),heads[0]).log_softmax(-1)
    b1=F.linear(y.float(),heads[1]).log_softmax(-1)
    p=a.exp();diff=a-b1
    loss=(p*diff).sum(-1,keepdim=True)
    le+=(loss[:,0]*w).sum()
    dh.append(((p*(diff-loss)*w[:,None]*(.7/denom))@heads[0]).to(sh.dtype))
  sh.backward(torch.cat(dh))
  del h,sh
 else:le=torch.zeros((),device=dev)
 h,lengths=batch(answers)
 head=s.get_output_embeddings().weight
 z=F.linear(h[torch.arange(len(sizes),device=dev),lengths-1].float(),head[choices].float()).diff().flatten()
 loss=F.binary_cross_entropy_with_logits(z,torch.full_like(z,target),reduction='none')
 (loss*z.new_tensor([.3 if n else 1 for n in sizes])/denom).sum().backward()
 p=z.detach().sigmoid()
 return torch.stack([le,loss.detach().sum(),z.detach().sum(),(p>.99).sum(),(p<.01).sum(),(p*(1-p)<.001).sum()])

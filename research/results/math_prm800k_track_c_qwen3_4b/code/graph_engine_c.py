"""Exact decoder-only CUDA graph replay of the fixed-shape pieces.
Prefill, dynamic KV update, attention, random sampling and token stop tests remain eager.
No changes to the evaluator, losses, optimizer, LoRA dropout, masks or inference protocol.
"""
from types import SimpleNamespace
from pathlib import Path
import json,time,random,functools
import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from transformers.integrations.sdpa_attention import sdpa_attention_forward

class LayerGraphs:
    def __init__(self,layer):
        self.layer=layer;self.attn=layer.self_attn;self.eager=layer.forward
        self.fst=self.snd=None
        assert self.attn.config._attn_implementation=='sdpa'
    def before(self):
        a=self.attn;h=self.layer.input_layernorm(self.h)
        shape=(*h.shape[:-1],-1,a.head_dim)
        q=a.q_norm(a.q_proj(h).view(shape)).transpose(1,2)
        k=a.k_norm(a.k_proj(h).view(shape)).transpose(1,2)
        v=a.v_proj(h).view(shape).transpose(1,2)
        q,k=apply_rotary_pos_emb(q,k,self.c,self.s)
        return q,k,v
    def after(self):
        out=self.h+self.attn.o_proj(self.aout)
        return out+self.layer.mlp(self.layer.post_attention_layernorm(out))
    def capture(self,h,cos,sin):
        assert not self.layer.training and not torch.is_grad_enabled()
        self.h=torch.empty_like(h);self.c=torch.empty_like(cos);self.s=torch.empty_like(sin)
        self.h.copy_(h);self.c.copy_(cos);self.s.copy_(sin)
        self.aout=h.new_zeros((*h.shape[:-1],self.attn.o_proj.in_features))
        for _ in range(2):self.before();self.after()
        # The caller owns a private non-default stream, with no other work in flight.
        g=torch.cuda.CUDAGraph()
        g.capture_begin(capture_error_mode='thread_local')
        self.qkv=self.before()
        g.capture_end();self.fst=g
        g=torch.cuda.CUDAGraph()
        g.capture_begin(capture_error_mode='thread_local')
        self.next_hidden=self.after()
        g.capture_end();self.snd=g
    def forward(self,hidden_states,attention_mask=None,position_ids=None,position_embeddings=None,
                past_key_values=None,use_cache=False,cache_position=None,**kwargs):
        h=hidden_states
        if h.size(1)!=1:
            return self.eager(hidden_states,position_embeddings=position_embeddings,attention_mask=attention_mask,
                position_ids=position_ids,past_key_values=past_key_values,use_cache=use_cache,
                cache_position=cache_position,**kwargs)
        assert not self.layer.training and not torch.is_grad_enabled() and past_key_values is not None
        cos,sin=position_embeddings
        if self.fst is None:self.capture(h,cos,sin)
        assert h.shape==self.h.shape and cos.shape==self.c.shape and h.dtype==self.h.dtype and cos.dtype==self.c.dtype
        self.h.copy_(h);self.c.copy_(cos);self.s.copy_(sin)
        self.fst.replay()
        q,k,v=self.qkv;a=self.attn
        k,v=past_key_values.update(k,v,a.layer_idx,{'sin':sin,'cos':cos,'cache_position':cache_position})
        out,_=sdpa_attention_forward(a,q,k,v,attention_mask,dropout=0.,scaling=a.scaling,**kwargs)
        self.aout.copy_(out.reshape(*h.shape[:-1],-1).contiguous())
        self.snd.replay()
        return self.next_hidden

class ExactDecoder:
    def __init__(self,ev,output,rank,trial=False):
        self.ev=ev;self.output=output;self.rank=rank;self.steps=0;self.layers=None;self.trial=trial
    def __getattr__(self,k):return getattr(self.ev,k)
    def fast(self,m,t,seq):
        if self.layers is None:
            self.layers=[LayerGraphs(layer) for layer in m.model.layers]
            self.m=SimpleNamespace(model=m.model,lm_head=SimpleNamespace(weight=m.lm_head.weight[:len(t)].detach().float()))
            self.ptrs=tuple(p.data_ptr() for p in m.parameters())
            self.stream=torch.cuda.Stream()
        assert not m.training and tuple(p.data_ptr() for p in m.parameters())==self.ptrs
        original=torch.cuda.current_stream()
        self.stream.wait_stream(original)
        with torch.cuda.stream(self.stream):
            for item in self.layers:item.layer.forward=item.forward
            try:
                ans=self.ev.generate(self.m,t,seq,sample=True)
            finally:
                for item in self.layers:del item.layer.forward
        original.wait_stream(self.stream)
        return ans
    @torch.no_grad()
    def generate(self,m,t,seq,sample=False):
        assert not m.training and sample
        self.steps+=1
        if len(seq)!=32:return self.ev.generate(m,t,seq,sample=sample)
        if self.steps not in ((1,2) if self.trial else (1,126,251)):
            return self.fast(m,t,seq)
        # Check each step's final hidden state, the complete token trace and the RNG after sampling.
        def state():return torch.cuda.get_rng_state(),torch.get_rng_state(),random.getstate()
        a,b,c=state()
        observations=[]
        def collect(module,args,out):
            observations.append(out[:,-1,:].detach().clone())
        h=m.model.norm.register_forward_hook(collect)
        torch.cuda.synchronize();t0=time.perf_counter()
        original=self.ev.generate(m,t,seq,sample=True)
        torch.cuda.synchronize();t1=time.perf_counter()
        after=state();trace=torch.stack(observations);observations.clear()
        torch.cuda.set_rng_state(a);torch.set_rng_state(b);random.setstate(c)
        tic=time.perf_counter()
        candidate=self.fast(m,t,seq)
        torch.cuda.synchronize();dur=time.perf_counter()-tic
        h.remove()
        result=state()
        hidden=torch.stack(observations)
        rec=dict(step=self.steps,rank=self.rank,batch=len(seq),decode_steps=len(trace),eager_s=t1-t0,graph_s=dur,
             tokens_equal=original==candidate,states_equal=torch.equal(trace,hidden),
             rng_equal=torch.equal(after[0],result[0]) and torch.equal(after[1],result[1]) and after[2]==result[2])
        with (self.output/f'graph_check.{self.rank}.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
        if not all(rec[k] for k in ['tokens_equal','states_equal','rng_equal']):
            raise RuntimeError('CUDA graph equivalence check failed. Refusing this optimizer update.')
        return candidate

"""Batched prefix reuse for Route C, with a single-query flash-attention decode graph."""
import sys,os,time,json,math
from pathlib import Path
import numpy as np
import torch
from flash_attn import flash_attn_with_kvcache
from transformers import AutoTokenizer,AutoModelForCausalLM
sys.path.insert(0,str(Path('results/math_prm800k_3routes_eval/code').resolve()))
import c_cache as c
R=Path(__file__).parent
assert (R/'teacher.lock').exists() and sys.argv[1:]==['PB512']
torch.backends.cudnn.allow_tf32=False
rank=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
torch.backends.cuda.matmul.allow_tf32=False
torch.manual_seed(722+rank)
llama='llama' in sys.argv
path=(c.read(Path('results/acl_arr_rebuttal_exp/gate/scan.json'))['pair'][0]['path'] if llama
      else c.read(c.OUT/'phase0_audit.json')['models']['pairs'][0][0])
distill="distill" in sys.argv
if distill:path="../models/DeepSeek-R1-Distill-Qwen-1.5B"
t=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left')
if llama:t.pad_token=t.eos_token
def enc(s):return t.encode(s,add_special_tokens=False)
suffix=enc('\n[END]<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nNow give the verdict. Output only one token: Yes or No.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n') if llama else (enc(c.SUFFIX) if distill else c.endpoint(t))
pair=[enc(s)[0] for s in ('Yes','No')]
def prompt(r,j):
    question=c.user(r,j)
    if llama:
        question=question.split(' First briefly check')[0].split(' Write one or two concise')[0]+' Verify briefly. End verification with [END]. Do not issue the verdict until asked.'
    s=t.apply_chat_template([dict(role='system',content=c.SYSTEM),dict(role='user',content=question)],add_generation_prompt=True,enable_thinking=False,tokenize=False)
    if distill:
        assert s.endswith("<think>\n") and len(enc("</think>"))==1
    elif not llama:
        assert s.endswith('<think>\n\n</think>\n\n')
        s=s.removesuffix('<think>\n\n</think>\n\n')+'<think>'
    return enc(s)

def now():
    torch.cuda.synchronize()
    return time.perf_counter()

def forward(m,token,pos,cache,cos,sin):
    h=m.embed_tokens(token)
    C,S=cos[pos.long()][:,None,:],sin[pos.long()][:,None,:]
    def rope(x):
        a,b=x.chunk(2,-1)
        return (x*C+torch.cat((-b,a),-1)*S).unsqueeze(1)
    for layer,(K,V) in zip(m.layers,cache):
        a=layer.self_attn
        x=layer.input_layernorm(h)
        q=a.q_proj(x).view(-1,12 if distill else 32,128)
        k=a.k_proj(x).view(-1,2 if distill else 8,128)
        v=a.v_proj(x).view(-1,1,2 if distill else 8,128)
        if not llama and not distill:q,k=a.q_norm(q),a.k_norm(k)
        y=flash_attn_with_kvcache(rope(q),K,V,rope(k),v,cache_seqlens=pos,causal=True)
        h=h+a.o_proj(y.flatten(1))
        h=h+layer.mlp(layer.post_attention_layernorm(h))
    return m.norm(h)

def execute(model,weight,batch,caps,sample,check):
    B=len(batch)
    seq=[v[-1] for v in batch]
    m=model.model
    L=(max(map(len,seq))+max(caps)+len(suffix)+256)//256*256
    cache=[tuple(torch.empty((B,L,2 if distill else 8,128),device='cuda',dtype=model.dtype) for _ in range(2)) for _ in m.layers]
    token=torch.zeros(B,dtype=torch.long,device='cuda')
    pos=torch.zeros(B,dtype=torch.int32,device='cuda')
    cos,sin=[v[0] for v in m.rotary_emb(m.embed_tokens(token),torch.arange(L,device='cuda')[None])]
    def choose(h):
        full=torch.nn.functional.linear(h.float(),weight[:len(t)])
        if sample:
            # Independent categorical draws at T=.7 via Gumbel-max.
            full.sub_(torch.empty_like(full).exponential_().log_(),alpha=.7)
        return full.argmax(-1)
    for _ in range(2):choose(forward(m,token,pos,cache,cos,sin))
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        hidden=forward(m,token,pos,cache,cos,sin)
    read=torch.cuda.CUDAGraph()
    with torch.cuda.graph(read):
        prediction=choose(hidden)
    init=now()
    lengths=torch.tensor(list(map(len,seq)),device='cuda',dtype=torch.int32)
    first=[]
    for start in range(0,B,8):
        part=seq[start:start+8]
        ids,mask=c.locked.batch(t,part)
        out=c.locked.hidden(model,ids,mask,None,True)
        first.append(choose(out.last_hidden_state[:,-1]))
        for j,(k,v,*_) in enumerate(out.past_key_values):
            for i,p in enumerate(part):
                for dest,src in zip(cache[j],(k,v)):
                    dest[start+i,:len(p)].copy_(src[i,:,-len(p):].transpose(0,1))
        del out
    token.copy_(torch.cat(first));pos.copy_(lengths)
    prefill=now()-init
    gen=torch.empty((max(caps),B),dtype=torch.long,device='cuda')
    elapsed=0.;done_at={};start=now()
    stops=model.config.eos_token_id if llama else [t.eos_token_id,enc('</think>')[0]]
    if isinstance(stops,int):stops=[stops]
    end=torch.tensor(stops,device='cuda')
    live=True
    for cap in caps:
        if live:
            for step in range(len_done if done_at else 0,cap):
                gen[step].copy_(token)
                graph.replay();read.replay()
                pos.add_(1);token.copy_(prediction)
                if step%64==63 and torch.isin(gen[:step+1],end).any(0).all().item():
                    live=False
                    break
            len_done=step+1
        elapsed+=now()-start
        done_at[cap]=(elapsed,len_done)
        start=now()
    drafts=gen[:len_done].T.tolist()
    checks=[]
    for tokens in drafts:
        n=next((j for j,u in enumerate(tokens) if u in stops),len(tokens))
        if llama:
            s=t.decode(tokens[:n],skip_special_tokens=False)
            if '[END]' in s:
                prefix=s.split('[END]',1)[0]
                n=min(n,len(enc(prefix)))
                while n and not prefix.startswith(t.decode(tokens[:n])):n-=1
        checks.append(n)
    result=[]
    # Suffix KV writes may replace later reasoning tokens. Read longest prefix first.
    for cap in reversed(caps):
        size=[min(cap,n) for n in checks]
        pos.copy_(lengths+torch.tensor(size,device='cuda',dtype=torch.int32))
        tick=now()
        for u in suffix:
            token.fill_(u)
            graph.replay()
            pos.add_(1)
        full=torch.nn.functional.linear(hidden.float(),weight)
        logit=torch.nn.functional.linear(hidden.float(),weight[pair])
        z=logit[:,0]-logit[:,1]
        mass=(logit.logsumexp(1)-full.logsumexp(1)).exp()
        answer=now()-tick
        assert torch.isfinite(z).all()
        if check and cap==caps[0]:
            # Compare a direct re-prefill with the same generated token IDs.
            inp=[seq[i]+drafts[i][:size[i]]+suffix for i in range(min(B,4))]
            ids,mask=c.locked.batch(t,inp)
            ref=torch.nn.functional.linear(c.locked.hidden(model,ids,mask).last_hidden_state[:,-1].float(),weight[pair])
            drift=(z[:len(inp)]-ref[:,0]+ref[:,1]).abs()
            print('check',rank,drift.tolist(),flush=True)
            assert drift.max()<3,drift
        for ix,((i,j,rep,p),n,val,ma) in enumerate(zip(batch,size,z.tolist(),mass.tolist())):
            result.append(dict(**({"text":t.decode(drafts[ix][:n])} if stage=="early" else {}),i=i,j=j,rep=rep,cap=cap,z=val,mass=ma,tokens=n,limit=int(n==cap),prompt=len(p),
                prefill_sec=prefill/B,decode_sec=done_at[cap][0]/B,answer_sec=answer/B,batch=B,padded_steps=done_at[cap][1]))
    return result

@torch.inference_mode()
def main():
    global stage
    orig=c.WHOLE
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':rank}).eval()
    weight=model.lm_head.weight.float()
    for stage in sys.argv[1:]:
        kd=stage=='kd'
        data=list(map(json.loads,open('results/math_track_c_final_closure/blind/inputs.jsonl')))[:3400];assert len(data)==3400
        rows=range(len(data))
        c.WHOLE='Does the candidate give a complete and correct solution, including valid reasoning and the correct final answer? First'+orig.split(' First',1)[1] if stage=='rewrite' else orig
        caps=[512]
        if distill:
            rows=sorted({v['i'] for f in Path('results/saip_round2/gpu').glob('*.json') for v in c.read(f)})
            assert len(rows)==121
            caps=[128,256,512,1024]
        sample=False
        out=R/stage;out.mkdir(exist_ok=True)
        for role in ['overall'] if not (kd or distill) else ['overall','steps']:
            jobs=[(i,j,rep,prompt(data[i],j)) for i in rows for j in ([0] if role=='overall' else range(1,len(data[i]['steps'])+1)) for rep in (range(5,15) if stage.startswith('sample_extra') else range(5 if sample else 1))]
            jobs.sort(key=lambda row:len(row[-1]))
            jobs=jobs[rank::8]
            batches=[]
            for job in jobs:
                if not batches or len(batches[-1])>=min(96,300000//(len(job[-1])+max(caps)+256)):batches.append([])
                batches[-1].append(job)
            for b,batch in enumerate(batches):
                dest=out/f'{role}_{rank}_{b}.json'
                if dest.exists():continue
                torch.manual_seed(8192+rank+100*b+1000*int(stage.endswith('new'))+5000*int(stage.startswith('sample_extra')))
                torch.cuda.empty_cache()
                tick=now()
                values=execute(model,weight,batch,caps,sample,b==0 and not sample)
                c.save(dest,values)
                print(stage,role,rank,b,len(batches),len(batch),now()-tick,flush=True)
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()

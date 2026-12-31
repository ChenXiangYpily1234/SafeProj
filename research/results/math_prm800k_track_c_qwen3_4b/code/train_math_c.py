"""Only text LoRA and the frozen B targets. Eval loads the saved adapters through the pinned worker."""
from workflow_c import *
import gc,random,datetime
from collections import deque
import torch,torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from graph_engine_c import ExactDecoder
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import save_file
ev=frozen()
plan=read(OUT/'selection_protocol.json')['plans'][route]
omega=plan['omega']
LR=plan["LR"];WARMUP_UPDATES=10;GRAD_CLIP=1.;G=64;EPOCHS=plan["updates"]/124;REPEATS=4;MICRO=8;TOTAL=plan["updates"]
LORA_TARGETS=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')
LORA_RANK=64;LORA_ALPHA=128;LORA_DROPOUT=.05

# These four functions are unchanged from HM three-epoch protocol 3485b480.
def adapter_model(base):
    targets = [name for name, module in base.named_modules()
               if name.startswith("model.layers.")
               and name.rsplit(".", 1)[-1] in LORA_TARGETS
               and isinstance(module, torch.nn.Linear)]
    if len(targets) != base.config.num_hidden_layers * len(LORA_TARGETS):
        raise RuntimeError("Unexpected count of LoRA target projections")
    config = LoraConfig(task_type="CAUSAL_LM", target_modules=targets, r=LORA_RANK,
                        lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none")
    model = get_peft_model(base, config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if len(params) != 2 * len(targets) or any(
            ".layers." not in k or not (".lora_A." in k or ".lora_B." in k)
            for k in params):
        raise RuntimeError("Only the language LoRA A/B tensors may be trainable")
    return model, list(params.values())

def save_adapter(model, directory, count):
    state = get_peft_model_state_dict(model, save_embedding_layers=False)
    if len(state) != count or any(not k.endswith((".lora_A.weight", ".lora_B.weight"))
                                  or ".layers." not in k for k in state):
        raise RuntimeError("Refusing to save non-LoRA weights")
    if not any(torch.count_nonzero(v).item() for k, v in state.items() if k.endswith(".lora_B.weight")):
        raise RuntimeError("LoRA B tensors are all zero after optimization")
    tensors = {k: v.detach().cpu().contiguous() for k, v in state.items()}
    if any(not torch.isfinite(v).all() for v in tensors.values()):
        raise RuntimeError("Nonfinite adapter weights")
    path = directory / "adapter_model.safetensors"
    tmp = path.with_suffix(".tmp")
    save_file(tensors, tmp, metadata={"format": "pt"})
    with safe_open(tmp, framework="pt", device="cpu") as saved:
        if set(saved.keys()) != set(tensors) or any(
                not torch.equal(saved.get_tensor(k), v) for k, v in tensors.items()):
            raise RuntimeError("LoRA A/B serialization mismatch")
    model.peft_config["default"].inference_mode = True
    model.peft_config["default"].save_pretrained(directory)
    tmp.replace(path)

def reduce_gradients(parameters):
    """Sum gradients already normalized by the real global rollout count.

    Each rank receives eight prompts with four on-policy samples per prompt.
    """
    grads = [p.grad for p in parameters]
    if any(g is None for g in grads):
        raise RuntimeError("Missing gradient for a language LoRA tensor")
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    for p, g in zip(parameters, flat.split([g.numel() for g in grads]), strict=True):
        p.grad = g.view_as(p)
    return float(torch.nn.utils.clip_grad_norm_(parameters, GRAD_CLIP))

def build_scheduler(optimizer, updates):
    """Six updates warm up from 1/6 LR to full LR; update one is nonzero."""
    def scale(step):
        if step < WARMUP_UPDATES:
            return min(1.0, (step+1)/WARMUP_UPDATES)
        decay_steps=max(1,updates-WARMUP_UPDATES-1)
        progress=min(1., max(0., (step-WARMUP_UPDATES)/decay_steps))
        return .5*(1.+math.cos(math.pi*progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)

def barrier():
    torch.cuda.synchronize();dist.barrier()

def rkl(sh,th,sweight,tweight):
    # Exact full-vocabulary KL on the shared diagnostic prefix; neither LM head is trainable.
    with torch.autocast(device_type='cuda',enabled=False):
        sl=F.linear(sh.float(),sweight)
        with torch.no_grad():tl=F.linear(th.float(),tweight)
        assert sl.dtype==tl.dtype==torch.float32
        p=sl.log_softmax(-1)
        return (p.exp()*(p-tl.log_softmax(-1))).sum(-1)

def evidence_positions(hidden,lengths,tail):
    idx=[]
    for n,l in enumerate(lengths):
        start=hidden.shape[1]-tail-l-1
        assert start>=0
        if l:idx.append(hidden[n,start:start+l])
    return torch.cat(idx)

def micro(t,base,teacher,sw,tw,ps,pt,diag,raw,beta):
    assert len(ps)==len(pt)==len(diag)==len(raw)
    lengths=[len(u) for u in diag]
    if sum(lengths):
        with torch.no_grad():
            te=ev.hidden(teacher,*ev.batch(t,[q+x for q,x in zip(pt,diag)])).last_hidden_state
            th=evidence_positions(te,lengths,0).contiguous()
            del te
    # One causal pass: positions before sampled tokens give evidence logits; the final state gives the verdict.
    seq=[verdict_ids(t,q,x) for q,x in zip(ps,diag)]
    st=ev.hidden(base,*ev.batch(t,seq)).last_hidden_state
    z=ev.head(base,t,st[:,-1])
    assert z.dtype==torch.float32 and z.requires_grad
    teacher_logits=torch.tensor(raw,dtype=torch.float64,device=z.device)
    if beta is not None:
        # M05a Raw LogSat: no division by 1+beta, no mixing on evidence.
        teacher_logits=teacher_logits+beta*z.detach().double()
    q=teacher_logits.sigmoid().float()
    # KL(q||p) with detached teacher entropy. The optimizer sees the same gradient as soft-label CE.
    decision_ce=F.binary_cross_entropy_with_logits(z,q,reduction='none')
    decision=decision_ce-(torch.special.entr(q)+torch.special.entr(1-q))
    counts=z.new_tensor(lengths)
    evidence=torch.zeros_like(decision)
    if sum(lengths):
        sh=evidence_positions(st,lengths,4)
        chunks=[rkl(a,b,sw,tw)
                for a,b in zip(sh.split(48),th.split(48),strict=True)]
        own=torch.repeat_interleave(torch.arange(len(lengths),device=z.device),counts.long(),output_size=sum(lengths))
        evidence=evidence.index_add(0,own,torch.cat(chunks))/counts.clamp_min(1)
    loss=(1-omega)*evidence+omega*decision
    with torch.no_grad():
        p=z.sigmoid()
        stats=torch.stack([loss.sum(),evidence.sum(),decision.sum(),z.sum(),p.sum(),q.sum(),
              ((p*(-z).sigmoid())<.001).sum(),(p>.99).sum(),(p<.01).sum(),((4*z).round()==4*z).sum(),
              counts.sum(),(counts==0).sum()]).double()
    return loss.sum(),stats,z.detach()

def eval_epoch(path,epoch,rank):
    # Each rank reads its shard through the unmodified, hash-locked evaluator.
    checkpoint_dir=path/f'epoch{epoch}'
    out=checkpoint_dir/'dev'
    if rank==0:out.mkdir()
    barrier()
    prev=sys.argv;python_rng=random.getstate();cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state()
    t0=time.time()
    try:
        sys.argv=[str(L),'eval',str(out),str(checkpoint_dir)]
        ev.worker()
    finally:
        sys.argv=prev;random.setstate(python_rng)
        torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(gpu_rng)
        gc.collect();torch.cuda.empty_cache()
    barrier()
    duration=time.time()-t0
    if rank==0:
        assert sha(L)==read(SHARED/'boundary_c.json')['locked_sha256']
        save(out/'eval_cost.json',dict(start=t0,end=t0+duration,wall_s=duration,gpu_hours=duration*8/3600,
            script=sha(L),adapter=sha(checkpoint_dir/'adapter_model.safetensors')))
    return duration

def run(seed,method,smoke,folder,rank):
    data,targets,checksum=inputs(seed,method)
    ids=list(range(len(data)));random.Random(seed).shuffle(ids)
    steps=len(ids)//G
    assert steps==124 and EPOCHS*steps==TOTAL
    sign=dict(seed=seed,method=method,script=sha(__file__),common=sha(HERE/'workflow_c.py'),targets=checksum,
              evaluator=sha(L),train=sha(DATA/'train.jsonl'),hp='routes-'+route+'',graph=sha(HERE/'graph_engine_c.py'))
    if not smoke:
        probe=read(folder/'smoke/train_summary.json')
        assert probe['updates']==2 and probe['passed'] and probe['signature']==sign
    folder=folder/'smoke' if smoke else folder/'full'
    decoder=ExactDecoder(ev,folder,rank,trial=smoke)
    nsteps=2 if smoke else TOTAL
    if rank==0:
        save(folder/'train_config.json',dict(signature=sign,seed=seed,method=method,label=ALIAS[method],smoke=smoke,
                epochs=EPOCHS,steps_per_epoch=124,updates=nsteps,global_batch=64,repeats=4,local_backward=MICRO,
                temperature=plan["T"],student_temperature=1,teacher=ev.T.name,student=ev.S.name,teacher_prompt=ev.RULES,student_prompt_source=sha(L),
                suffix=SUFFIX,diagnostic=96 if route=='B' else 64,lora_rank=64,lora_alpha=128,lora_dropout=.05,
                learning_rate=LR,warmup=10,weight_decay=.01,scheduler='cosine',gradient_clip=1.,omega=omega,evidence_weight=1-omega,loss="OPCD",drop_last=True,graph=True,alpha=.75 if method in ("U","L") else None,normalize=method=="L",
                protection='nonfinite | preclip norm >100 for 3 | >95% on one extreme for 5 same-direction steps',
                Veto=VETO if method=='V' else None))
    barrier()
    random.seed(seed);torch.manual_seed(seed)
    t=ev.tokenizer(ev.S);assert endpoint(t)==ev.tokenizer(ev.T).encode(ev.END)
    # Cache both sets of immutable text prompts in host memory for three passes. No ground-truth fields.
    ps=[ev.prompt(t,r,'student') for r in data];pt=[ev.prompt(t,r,'teacher') for r in data]
    assert all(u[-1]==v[-1]==t.encode('Step' if route=='B' else 'The')[0] for u,v in zip(ps,pt))
    teacher=ev.model(ev.T)
    student,params=adapter_model(ev.model(ev.S));base=student.get_base_model()
    assert not any(p.requires_grad for p in teacher.parameters())
    assert not any(p.requires_grad for n,p in base.named_parameters() if 'visual' in n or 'vision' in n)
    assert all(p.dtype==torch.float32 for p in params)
    sw=base.lm_head.weight[:len(t)].detach().float();tw=teacher.lm_head.weight[:len(t)].detach().float()
    assert base.lm_head.bias is None and teacher.lm_head.bias is None
    for p in params:dist.broadcast(p.detach(),src=0)
    torch.manual_seed(seed+rank)
    optim=torch.optim.AdamW(params,lr=LR,weight_decay=.01)
    scheduler=build_scheduler(optim,TOTAL)
    spikes=0;window=deque(maxlen=5);reason=None;completed=0
    eval_time=ckpt_time=step_time=0.
    torch.cuda.reset_peak_memory_stats()
    keys=['loss','evidence_rkl','decision_fkl','mean_student_logit','mean_p','mean_target','saturation','high','low','grid','sampled_tokens','empty']
    all_z=[]
    barrier();start=time.time()
    for step in range(1,nsteps+1):
        tick=time.time()
        epoch,off=divmod(step-1,steps)
        if epoch and off==0:random.Random(seed+epoch).shuffle(ids)
        group=ids[off*G:(off+1)*G]
        assert len(group)==64
        indices=[i for i in group[rank::8] for _ in range(REPEATS)]
        s=[ps[i] for i in indices];tp=[pt[i] for i in indices]
        raw=[targets[i] for i in indices]
        count=len(group)*REPEATS
        beta=1-(step-1)/(TOTAL-1) if method=='V' else None
        student.eval()
        with torch.no_grad():rolls=decoder.generate(base,t,s,sample=True)
        assert len(rolls)==len(indices) and all(len(x)<=(95 if route=="B" else 63) for x,tr in rolls)
        diag=[x for x,tr in rolls]
        student.train();optim.zero_grad(set_to_none=True)
        stats=torch.zeros(len(keys)+2,dtype=torch.float64,device='cuda')
        for begin in range(0,len(indices),MICRO):
            sl=slice(begin,begin+MICRO)
            loss,a,readout=micro(t,base,teacher,sw,tw,s[sl],tp[sl],diag[sl],raw[sl],beta)
            all_z.append(readout)
            (loss/count).backward()
            stats[:-2]+=a;del loss,a
        stats[-2]=sum(int(tr) for _,tr in rolls);stats[-1]=len(indices)
        dist.all_reduce(stats)
        assert int(stats[-1])==count
        log=dict(zip(keys+['truncated'],(stats[:-1]/count).tolist(),strict=True))
        norm=reduce_gradients(params)
        spikes=spikes+1 if norm>100 else 0
        window.append(1 if log['high']>.95 else -1 if log['low']>.95 else 0)
        if not all(math.isfinite(x) for x in [*log.values(),norm]):reason='nonfinite_loss_score_or_gradient'
        elif spikes>=3:reason='preclip_gradient_gt_100_three_steps'
        elif abs(sum(window))==5:reason='unidirectional_collapse_five_steps'
        log.update(gradient_norm=norm,gradient_spike_count=spikes,lr=optim.param_groups[0]['lr'])
        if reason is None:
            optim.step();scheduler.step()
            if smoke:
                with torch.no_grad():
                    mx=torch.stack([p.detach().abs().max() for name,p in student.named_parameters() if p.requires_grad and '.lora_B.' in name]).max().item()
                    if not math.isfinite(mx) or mx<=0:reason='invalid_adapter_update'
            if reason is None:completed+=1
        torch.cuda.synchronize();elapsed=time.time()-tick
        step_time+=elapsed
        if rank==0:
            log={k:v if math.isfinite(v) else None for k,v in log.items()}
            log.update(step=step,epoch=epoch+1,prompts=len(group),rollouts=count,beta=beta,guard_reason=reason,
                       batch_sha256=sig(group),wall_s=elapsed,epoch_time=time.time(),peak_bytes=torch.cuda.max_memory_allocated())
            with (folder/'train_log.jsonl').open('a') as fp:fp.write(line(log))
            if step%5==0 or step<=2 or reason:
                print(method,'smoke' if smoke else 'train',step,nsteps,log['loss'],log['gradient_norm'],log['saturation'],elapsed,reason,flush=True)
        if reason:break
        if (not smoke and step in plan['save']) or (smoke and step==2):
            barrier();c0=time.time()
            directory=folder if smoke else folder/f'epoch{step}'
            if rank==0:
                if not smoke:directory.mkdir()
                cfg=student.peft_config['default'];was=cfg.inference_mode
                try:save_adapter(student,directory,len(params))
                finally:cfg.inference_mode=was
                save(directory/'weights.json',dict(adapter=sha(directory/'adapter_model.safetensors'),config=sha(directory/'adapter_config.json'),
                       method=method,seed=seed,step=step,epoch=epoch+1,signature=sign))
            barrier();ckpt_time+=time.time()-c0
            if not smoke:
                optim.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
                eval_time+=eval_epoch(folder,step,rank)
                barrier()
                if rank==0:print(method,epoch+1,'checkpoint Dev scored',flush=True)
    if all_z:
        unique(folder/f'logits.{rank}.f32',torch.cat(all_z).cpu().numpy().tobytes())
    barrier();end=time.time()
    passed=reason is None and completed==nsteps
    if rank==0:
        summary=dict(method=method,seed=seed,updates=completed,passed=passed,smoke=smoke,guard_reason=reason,
             start=start,end=end,wall_s=end-start,step_loop_s=step_time,training_gpu_hours=step_time*8/3600,
             eval_s=eval_time,checkpoint_s=ckpt_time,loop_including_eval_and_save_gpu_hours=(end-start)*8/3600,
             signature=sign,log_sha256=sha(folder/'train_log.jsonl'))
        save(folder/'train_summary.json',summary);print(summary,flush=True)
    barrier()
    if not passed:raise RuntimeError(reason or 'incomplete run')

def main():
    seed=int(sys.argv[1]);m=sys.argv[2];phase=sys.argv[3];output=Path(sys.argv[4])
    assert phase in ('smoke','full') and os.environ['WORLD_SIZE']=='8'
    assert allowed(seed,m)
    rank=ev.setup()
    assert not torch.backends.cuda.matmul.allow_tf32 and torch.get_float32_matmul_precision()=='highest'
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank),timeout=datetime.timedelta(minutes=20))
    try:run(seed,m,phase=='smoke',output,rank)
    finally:dist.destroy_process_group()
if __name__=='__main__':main()

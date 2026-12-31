"""Eight-rank, batched EVADE LoRA trainer. Uses Dev only for evaluation."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.elastic.multiprocessing.errors import record
from torch.utils.checkpoint import checkpoint
from transformers import get_cosine_schedule_with_warmup

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"training/evade_rd_opcd"))
from rd_scoring import Protocol, base, binary_head, rule_score
from dev_only_eval import locked_data
from rd_train import save_adapter
from sampling import batched_rollouts
from training.evade_pc_opcd_fixed.train import inject, write
from saip_objectives import bernoulli_kl_logits, rank_loss

OUT=ROOT/"results/evade_8gpu_max_rule_seed42"
CAL=ROOT/"results/evade_lora_seed_followups/full_max_rule_seed42/calibration.json"
REFERENCE=ROOT/"results/evade_seed42_epoch1_fixed/opcd/train_config.json"
CONFIGS={"A":(.5,False,False),"B":(.15,False,False),"C":(.5,True,False),"D":(.5,False,True)}
REFERENCE_SEED=42
PROBES={
    "legacy":dict(loss="legacy",omega=.5,temperature=2.,warmup=None),
    "fkl":dict(loss="fkl",omega=.1,temperature=2.,warmup=None),
    "stable":dict(loss="stable",omega=.1,temperature=4.,warmup=6),
}


class StableBinaryRKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, target):
        z,t=logits.double(),target.double()
        p,q=z.sigmoid(),(-z).sigmoid()
        ctx.save_for_backward(p,q,z-t)
        return (p*(F.logsigmoid(z)-F.logsigmoid(t))+
                q*(F.logsigmoid(-z)-F.logsigmoid(-t))).to(logits.dtype)

    @staticmethod
    def backward(ctx, grad):
        p,q,delta=ctx.saved_tensors
        return (grad.double()*p*q*delta).to(grad.dtype),None


def split_probe_backward(evidence, verdict, parameters, global_rollouts):
    """Measure globally averaged, weighted loss gradients before clipping."""
    reduced=[]
    for obj,retain in ((evidence,True),(verdict,False)):
        if obj.requires_grad:
            gradients=torch.autograd.grad(obj,parameters,retain_graph=retain,allow_unused=True)
        else:
            gradients=(None,)*len(parameters)
        flat=torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                        for p,g in zip(parameters,gradients,strict=True)])
        del gradients
        flat.div_(global_rollouts)
        dist.all_reduce(flat)
        reduced.append(flat)
    e,d=reduced
    metrics=dict(grad_norm_e=e.norm().item(),grad_norm_d=d.norm().item(),
                 grad_dot_e_d=torch.dot(e,d).item())
    e.add_(d)
    for parameter,component in zip(parameters,e.split([p.numel() for p in parameters]),strict=True):
        parameter.grad=component.view_as(parameter)
    return metrics


def right_padded(protocol, encode):
    tokenizer=protocol.tokenizer
    original=tokenizer.padding_side
    tokenizer.padding_side="right"
    try:
        return encode()
    finally:
        tokenizer.padding_side=original


def evidence_batch(protocol, images, rolls, teacher):
    lens=[len(x["evidence_ids"]) for x in rolls]
    max_len=max(lens)
    if not max_len:
        return None,None,None,lens
    native=right_padded(protocol,lambda:protocol.evidence_batch(images,teacher))
    ids=native.input_ids
    prompt_len=native.attention_mask.sum(1)
    width=ids.shape[1]+max_len
    padded=F.pad(ids,(0,max_len),value=protocol.tokenizer.pad_token_id)
    mask=torch.arange(max_len,device=ids.device)[None,:]<ids.new_tensor(lens)[:,None]
    rows,pos=mask.nonzero(as_tuple=True)
    if rows.numel():
        tokens=ids.new_tensor([token for row in rolls for token in row["evidence_ids"]])
        padded[rows,prompt_len[rows]+pos]=tokens
    batch=dict(native)
    batch["input_ids"]=padded
    batch["attention_mask"]=(torch.arange(width,device=ids.device)[None,:]<
                              (prompt_len+ids.new_tensor(lens))[:,None]).to(native.attention_mask.dtype)
    if "mm_token_type_ids" in batch:
        batch["mm_token_type_ids"]=F.pad(batch["mm_token_type_ids"],(0,max_len))
    return batch,rows,prompt_len[rows]-1+pos,lens


def token_hidden(backbone,batch,rows,positions):
    if batch is None:
        return None
    hidden=backbone.model(**batch,use_cache=False).last_hidden_state
    return hidden[rows,positions]

def exact_rkl(s,t,s_head,t_head):
    s=s_head(s).float().log_softmax(-1)
    with torch.no_grad():
        t=t_head(t).float().log_softmax(-1)
    return (s.exp()*(s-t)).sum(-1)


def veto_evidence_fkl(s, t, s_head, t_head, beta):
    student = s_head(s).float()
    with torch.no_grad():
        target = (t_head(t).float() + beta * student.detach()).log_softmax(-1)
    return (target.exp() * (target - student.log_softmax(-1))).sum(-1)


def witness_vocab_rkl(s, t, s_head, t_head, target, choices):
    s_log = s_head(s).float().log_softmax(-1)
    with torch.no_grad():
        t_log = t_head(t).float().log_softmax(-1)
        ids = list(choices)
        mass = t_log[:, ids].logsumexp(-1, keepdim=True)
        t_log[:, ids] = mass + torch.stack((F.logsigmoid(-target), F.logsigmoid(target)), -1)
    return (s_log.exp() * (s_log - t_log)).sum(-1)


class TrainStudent(nn.Module):
    def __init__(self, student, choices, check=False, mixed_beta=0., rank_weight=0.):
        super().__init__()
        self.student=student
        self.choices=choices
        self.check=check
        self.mixed_beta=mixed_beta
        self.rank_weight=rank_weight
        self.research_stats={}

    def forward(self, student_inputs, answers, t_hidden, teacher_head, target, omega, decision,
                probe=False, monitor=False, teacher_verdict_hidden=None, rank_valid=None,
                veto_beta=None):
        model=base(self.student)
        s_hidden=token_hidden(model,*student_inputs[:3]) if omega < 1. else None
        answer_hidden=model.model(**answers,use_cache=False).last_hidden_state
        hidden=answer_hidden[torch.arange(answer_hidden.size(0),device=answer_hidden.device),
                             answers.attention_mask.sum(-1)-1]
        logits=binary_head(model.get_output_embeddings(),hidden,self.choices).diff().flatten()
        lens=student_inputs[3]
        if self.check:
            for name,value in (("student evidence hidden",s_hidden),("teacher evidence hidden",t_hidden),
                               ("student verdict",logits),("teacher target",target)):
                if value is not None and not torch.isfinite(value).all():
                    raise RuntimeError(f"Nonfinite {name}")
        counts=logits.new_tensor(lens)
        p=logits.sigmoid()
        if decision=="vanilla":
            verdict=checkpoint(exact_rkl,hidden,teacher_verdict_hidden,
                               model.get_output_embeddings(),teacher_head,use_reentrant=False)
        elif decision=="witness_vocab":
            verdict=checkpoint(witness_vocab_rkl,hidden,teacher_verdict_hidden,
                               model.get_output_embeddings(),teacher_head,target,self.choices,use_reentrant=False)
        elif decision=="fkl":
            if veto_beta is not None:
                target = target.detach() + veto_beta * logits.detach()
            verdict=F.binary_cross_entropy_with_logits(logits,target.sigmoid(),reduction="none")
            if self.rank_weight:
                if rank_valid is None or logits.numel() % 4:
                    raise RuntimeError("RP-KD requires four rollout logits and validity flags per image")
                target=target.detach()
                point_fkl=float(verdict.detach().mean())
                ranking,pairs=rank_loss(logits.reshape(-1,4),target[::4],
                                        rank_valid.reshape(-1,4),tau=1.)
                if pairs:
                    verdict=torch.where(rank_valid,
                                        (1-self.rank_weight)*verdict+self.rank_weight*ranking,
                                        verdict)
                self.research_stats.update(point_fkl=point_fkl,rank_loss=float(ranking.detach()),rank_pairs=pairs,
                                           rank_valid_rollouts=int(rank_valid.sum()))
        elif decision=="stable":
            verdict=StableBinaryRKL.apply(logits,target)
            if self.mixed_beta or self.rank_weight:
                target=target.detach()
                with torch.autocast(device_type=logits.device.type, enabled=False):
                    fkl=bernoulli_kl_logits(target,logits)
                    self.research_stats=dict(point_rkl=float(verdict.detach().mean()),
                                             point_fkl=float(fkl.detach().mean()))
                    if self.mixed_beta:
                        verdict=(1-self.mixed_beta)*verdict+self.mixed_beta*fkl
                    if self.rank_weight:
                        ranking,pairs=rank_loss(logits.reshape(-1,4),target[::4],
                                                rank_valid.reshape(-1,4),tau=1.)
                        if pairs:
                            verdict=torch.where(rank_valid,
                                                (1-self.rank_weight)*verdict+self.rank_weight*ranking,
                                                verdict)
                        self.research_stats.update(rank_loss=float(ranking.detach()),rank_pairs=pairs,
                                                   rank_valid_rollouts=int(rank_valid.sum()))
        else:
            verdict=p*(logits-target)+F.softplus(target)-F.softplus(logits)
        if s_hidden is None:
            evidence=torch.zeros_like(verdict)
        else:
            chunks=[]
            s_head=model.get_output_embeddings()
            for sh,th in zip(s_hidden.split(48),t_hidden.split(48),strict=True):
                if veto_beta is None:
                    chunks.append(checkpoint(exact_rkl,sh,th,s_head,teacher_head,use_reentrant=False))
                else:
                    chunks.append(checkpoint(veto_evidence_fkl,sh,th,s_head,teacher_head,veto_beta,
                                             use_reentrant=False))
            trajectory=torch.repeat_interleave(torch.arange(len(lens),device=counts.device),
                                               counts.long(),output_size=s_hidden.shape[0])
            evidence=torch.zeros_like(verdict).index_add(0,trajectory,torch.cat(chunks))/counts.clamp_min(1)
        if decision=="vanilla":
            loss=(counts*evidence+verdict)/(counts+1)
        elif omega == 0:
            loss=evidence + 0 * verdict
        else:
            loss=torch.where(counts>0,(1-omega)*evidence+omega*verdict,verdict)
        if self.check and not torch.isfinite(loss).all():
            raise RuntimeError("Nonfinite local loss")
        if probe:
            weighted_e=(1-omega)*evidence.sum()
            weighted_d=torch.where(counts>0,omega*verdict,verdict).sum()
            with torch.no_grad():
                vocab=model.get_output_embeddings()(hidden).float()
                mass=(vocab[:,list(self.choices)].logsumexp(-1)-vocab.logsumexp(-1)).exp().sum()
            return weighted_e,weighted_d,evidence.detach().sum(),verdict.detach().sum(),logits.detach(),mass
        stats=torch.stack((loss.detach().sum(),evidence.detach().sum(),verdict.detach().sum(),
                           ((p*(1-p))<1e-3).sum(),counts.gt(0).sum())).detach()
        return (loss.sum(),stats,logits.detach()) if monitor else (loss.sum(),stats)


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=CONFIGS)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--smoke",type=int,default=0)
    p.add_argument("--tag", default="v1")
    p.add_argument("--check", action="store_true")
    p.add_argument("--global-batch",type=int,default=24)
    p.add_argument("--fast-probes",action="store_true")
    p.add_argument("--two-level-probes",action="store_true")
    p.add_argument("--verl-python", metavar="PATH")
    p.add_argument("--offline-rule-cache",type=Path)
    p.add_argument("--output-root",type=Path)
    p.add_argument("--probe",choices=PROBES)
    p.add_argument("--rescue",choices=("fkl","stable"))
    p.add_argument("--vanilla-opcd-output",type=Path)
    p.add_argument("--guard-log-only", action="store_true")
    p.add_argument("--veto", action="store_true", help="Use the EVADE Veto geometric bridge")
    p.add_argument("--aligned-fkl", action="store_true",
                   help="Use the matched offline-target protocol: binary FKL, T=4, omega=0.3, 6-step warmup")
    p.add_argument("--decision-omega", type=float,
                   help="Override omega for --aligned-fkl (0..1); omega=1 skips Evidence-RKL forwards")
    p.add_argument("--saip-variant", choices=("N01","N02","N03","N04","N05","F01","F02","F03"))
    p.add_argument("--ablation", choices=[f"E{i:02d}" for i in range(9,18)])
    return p.parse_args()


@record
def main():
    args=parse()
    rank=int(os.environ["RANK"])
    world=int(os.environ["WORLD_SIZE"])
    local=int(os.environ["LOCAL_RANK"])
    if world!=8:
        raise ValueError("This run requires eight DDP ranks")
    torch.set_num_threads(2)
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    with ExitStack() as resources:
        run(args,rank,world,local,resources)
    dist.destroy_process_group()


def run(args,rank,world,local,resources):
    omega,calibrated,forward_kl=CONFIGS[args.arm]
    decision="fkl" if forward_kl else "legacy"
    probe=PROBES[args.probe] if args.probe else None
    rescue=PROBES[args.rescue] if args.rescue else None
    vanilla=args.vanilla_opcd_output is not None
    mixed_beta={"N01":.05,"N02":.1}.get(args.saip_variant,0.)
    rank_weight=.2 if args.saip_variant in {"N03","N04"} else 0.
    if args.aligned_fkl and (args.arm!="A" or args.rescue!="stable" or args.ablation
                             or args.probe or args.saip_variant or not args.offline_rule_cache
                             or args.global_batch!=128 or args.fast_probes or args.two_level_probes):
        raise ValueError("Aligned FKL requires arm A, stable recipe, an offline cache, batch 128, and no other variant")
    if args.decision_omega is not None and (not args.aligned_fkl or not 0.0 <= args.decision_omega <= 1.0):
        raise ValueError("--decision-omega requires --aligned-fkl and a value in [0,1]")
    if args.saip_variant and (args.arm!="A" or args.rescue!="stable" or args.ablation
                             or not args.offline_rule_cache or args.global_batch!=128):
        raise ValueError("SAIP variants require the matched E07 offline cache and training protocol")
    if vanilla:
        if args.arm!="A" or probe or rescue or args.offline_rule_cache or args.fast_probes or args.two_level_probes:
            raise ValueError("Vanilla OPCD uses full-vocabulary online teacher supervision")
        decision="vanilla"
    if probe and (not args.offline_rule_cache or not 6<=args.smoke<=10 or args.arm!="A"):
        raise ValueError("Probes require offline A and 6–10 smoke steps")
    if rescue and (probe or (not args.offline_rule_cache and args.ablation != "E11")):
        raise ValueError("Use an offline cache and one diagnostic or rescue recipe at a time")
    ref=json.loads(REFERENCE.read_text())
    if ref["seed"]!=REFERENCE_SEED or ref["updates"]!=306 or ref["gradient_accumulation"]!=24:
        raise ValueError("Reference training budget changed")
    global_batch=args.global_batch
    if global_batch<=0 or global_batch%world:
        raise ValueError("Global batch must divide evenly across eight ranks")
    windowsize=global_batch//world
    manifest,splits=locked_data(training=True)
    rows=splits["train"].copy()
    random.Random(args.seed).shuffle(rows)
    updates=math.ceil(len(rows)/global_batch)
    warmup=ref["warmup_steps"] if global_batch==ref["gradient_accumulation"] else math.ceil(.03*updates)
    protocol=Protocol()
    protocol.device=torch.device("cuda",local)
    protocol.tokenizer.padding_side="left"
    if (ref["dataset_sha256"]!=manifest["splits"]["train"]["sha256"]
            or ref["policy_sha256"]!=sha256(protocol.rules.encode()).hexdigest()):
        raise RuntimeError("Train manifest or rules mismatch")
    offline_logits=None
    if args.offline_rule_cache:
        if args.arm not in "AB" or args.fast_probes or args.two_level_probes:
            raise ValueError("Offline rule replay requires A or B and disables all online rule backends")
        raw_cache=args.offline_rule_cache.read_bytes()
        cache=json.loads(raw_cache)
        expected=dict(train_sha256=ref["dataset_sha256"],rule_sha256=ref["policy_sha256"],
                      teacher="Qwen3-VL-8B-Instruct",evidence="")
        if any(cache[key]!=value for key,value in expected.items()):
            raise RuntimeError("Offline score provenance differs from the experiment")
        if cache.get("backend") not in {"bf16_tree_mask_shared_kv_25", "bf16_structured_teacher_prompt"}:
            raise RuntimeError("Unsupported offline target backend")
        offline_logits=cache["logits"]
        if offline_logits.keys()!={row["id"] for row in rows} or not all(map(math.isfinite,offline_logits.values())):
            raise RuntimeError("Offline rule scores must cover each training sample exactly once")
        temperature=float(cache["temperature"])
        if not math.isfinite(temperature) or temperature<=0:
            raise ValueError("Invalid offline target temperature")
        recipe=probe or rescue
        if recipe:
            omega,temperature,decision=recipe["omega"],recipe["temperature"],recipe["loss"]
            if rescue and args.arm=="B":
                omega*=CONFIGS["B"][0]/CONFIGS["A"][0]
            warmup=recipe["warmup"] if recipe["warmup"] is not None else warmup
            if cache.get("target_logits_are_final_at_temperature") and not math.isclose(
                    float(cache["temperature"]),temperature,rel_tol=0,abs_tol=1e-12):
                raise RuntimeError("Cached transformed targets must use the selected rescue temperature")
    if args.ablation:
        if not args.rescue or args.probe:
            raise ValueError("Ablations require the stable rescue recipe")
        omega, temperature, warmup, decision = {
            "E09": (0.,4.,6,"stable"), "E10": (1.,4.,6,"stable"),
            "E11": (.1,4.,6,"stable"), "E12": (.1,4.,6,"witness_vocab"),
            "E13": (.1,4.,6,"fkl"), "E14": (.1,2.,6,"stable"),
            "E15": (.2,4.,6,"stable"), "E16": (.1,4.,0,"stable"),
            "E17": (.1,4.,6,"legacy"),
        }[args.ablation]
    factorial={"F01":(.1,2.),"F02":(.3,4.),"F03":(.3,2.)}
    if args.saip_variant in factorial:
        if cache.get("target_logits_are_final_at_temperature"):
            raise ValueError("FKL factorial requires raw teacher logits")
        omega,temperature=factorial[args.saip_variant]
        decision="fkl"
    if args.saip_variant=="N04":
        if cache.get("target_logits_are_final_at_temperature"):
            raise ValueError("RP-KD + FKL requires raw teacher logits")
        omega,temperature,decision=.3,4.,"fkl"
    if args.aligned_fkl:
        omega,temperature,decision,warmup=(.3 if args.decision_omega is None else args.decision_omega),4.,"fkl",6
    if args.veto and (not args.aligned_fkl or args.decision_omega is not None
                      or offline_logits is None or cache.get("target_kind") != "raw_overall"):
        raise ValueError("Veto requires aligned FKL and the Raw Overall cache")
    output_root=args.output_root or (args.offline_rule_cache.parent if args.offline_rule_cache else OUT)
    output=output_root/(f"smoke_{args.arm}_{args.tag}" if args.smoke else args.arm)
    if vanilla:
        output=args.vanilla_opcd_output
        warmup=6
    output.mkdir(parents=True,exist_ok=True)
    if rank==0:
        write(output/"train_config.json",dict(arm="vanilla_opcd" if vanilla else args.arm,
              seed=args.seed,omega=None if vanilla else omega,calibrated=calibrated,
              decision=decision,gpu_count=world,probe=args.probe,rescue=args.rescue,
              epochs=1,prompts=len(rows),updates=updates,warmup_updates=warmup,
              global_batch=global_batch,physical_prompts_per_gpu=windowsize,
              rollouts=4,learning_rate=ref["lr"],lora_rank=64,lora_alpha=128,lora_dropout=.05,
              fast_probes=args.fast_probes,two_level_probes=args.two_level_probes,
              verl_python=args.verl_python,
              offline_rule_cache_sha256=sha256(raw_cache).hexdigest() if offline_logits is not None else None,
              rule_temperature=temperature if offline_logits is not None else None,
              offline_target=cache.get("target_kind","max_rule") if offline_logits is not None else None,
              target_logits_are_final_at_temperature=bool(cache.get("target_logits_are_final_at_temperature",False))
              if offline_logits is not None else False,
              witness_alpha=cache.get("witness_alpha") if offline_logits is not None else None,
              train_sha256=ref["dataset_sha256"],rule_sha256=ref["policy_sha256"],dev_only=True,guard_log_only=args.guard_log_only,ablation=args.ablation,
              aligned_fkl=args.aligned_fkl,
              veto=args.veto,
              decision_omega_override=args.decision_omega,
              evidence_rkl_enabled=omega < 1.,
              saip_variant=args.saip_variant,mixed_beta=mixed_beta,rank_weight=rank_weight,
              rank_tau=1. if rank_weight else None,rank_scope="local_unique_images" if rank_weight else None,
              student_temperature=1.,decision_scale=1.))
    exact_probe=None
    tree_probe=None
    if args.two_level_probes:
        result=json.loads((OUT/"two_level_equivalence.json").read_text())
        if not result["passed"]:
            raise RuntimeError("Two-level cache did not pass target-score equivalence")
        from two_level import two_level_rules
        tree_probe=two_level_rules
    elif args.fast_probes:
        report=json.loads((OUT/"fast_probe_smoke.json").read_text())
        if not report["bitwise"]:
            raise RuntimeError("Fast probe failed exact reference check")
        from probes import fast_max_rule
        from image_preprocessing_cache import SingleImageCache
        protocol.processor.image_processor=SingleImageCache(protocol.processor.image_processor)
        exact_probe=fast_max_rule
    logits_a,logits_b=1.,0.
    if calibrated:
        c=json.loads(CAL.read_text())
        if c["dev_sha256"]!=manifest["splits"]["dev_seen"]["sha256"]:
            raise RuntimeError("Calibrator/locked Dev mismatch")
        logits_a,logits_b=c["slope"],c["bias"]
    torch.manual_seed(args.seed)
    teacher=protocol.model("8B") if omega < 1. else None
    student,params=inject(protocol.model("2B"))
    if args.check:
        def inspect(name):
            def hook(grad):
                if not torch.isfinite(grad).all():
                    raise RuntimeError(f"Nonfinite local gradient: {name}")
            return hook
        for name,param in params.items():
            param.register_hook(inspect(name))
    diagnostic = bool(probe or (args.ablation and args.ablation >= "E13"))
    student_step=TrainStudent(student,protocol.choices,args.check,mixed_beta,rank_weight)
    if diagnostic:
        for parameter in params.values():
            dist.broadcast(parameter.detach(),src=0)
    else:
        student_step=DistributedDataParallel(student_step,device_ids=[local],
                                             broadcast_buffers=False,static_graph=True)
    torch.manual_seed(args.seed+rank)
    optim=torch.optim.AdamW(list(params.values()),lr=ref["lr"],weight_decay=.01)
    sched=get_cosine_schedule_with_warmup(optim,warmup,updates)
    rollout=None
    if args.verl_python:
        from verl_rollout import VerlRollout
        rollout=VerlRollout(args.verl_python,protocol,rank,ref["evidence_limit"],windowsize,seed=args.seed)
        resources.callback(rollout.close)
        dist.barrier()
    torch.cuda.reset_peak_memory_stats()
    take=rows if not args.smoke else rows[:args.smoke*global_batch]
    t0=time.perf_counter()
    guard_streak=0
    with (output/f"rank{rank}.jsonl").open("x",buffering=1) as stream:
        for offset in range(0,len(take),global_batch):
            chunk=take[offset:offset+global_batch]
            local_rows=chunk[rank::world]
            if not local_rows:
                raise ValueError("Final batch does not reach all ranks")
            images=[protocol.image(r) for r in local_rows]
            student.eval()
            tick=time.perf_counter()
            if rollout is not None:
                items=rollout.sample(student,images)
            else:
                items=batched_rollouts(protocol,student,images,ref["evidence_limit"])
            torch.cuda.synchronize()
            generation_seconds=time.perf_counter()-tick
            student.train()
            trajectories=sum(items,[])
            rank_valid=None
            if rank_weight:
                if len({row["id"] for row in local_rows})!=len(local_rows) or any(len(r)!=4 for r in items):
                    raise RuntimeError("RP-KD requires four rollouts per distinct local image")
                rank_valid=torch.tensor([r["usable_evidence"] for r in trajectories],
                                        device=protocol.device,dtype=torch.bool)
            repeated=[image for image in images for _ in range(4)]
            tick=time.perf_counter()
            teacher_verdict_hidden=None
            with torch.no_grad():
                if omega < 1.:
                    teas=evidence_batch(protocol,repeated,trajectories,True)
                    t_hidden=token_hidden(teacher,*teas[:3])
                else:
                    t_hidden=None
                if vanilla or decision=="witness_vocab":
                    t_texts=[protocol.answer_text(r["evidence"],True) for r in trajectories]
                    t_answers=right_padded(protocol,lambda:protocol.encode(repeated,t_texts))
                    pos=t_answers.attention_mask.sum(-1)-1
                    teacher_verdict_hidden=token_hidden(teacher,t_answers,
                                                         torch.arange(len(trajectories),device=pos.device),pos)
                if vanilla:
                    target=None
                elif args.ablation=="E11":
                    from training.evade_pc_opcd_fixed.pc_objectives import witness_or_logits
                    margins=torch.stack([rule_score(protocol,teacher,im,r["evidence"])
                                         for im,r in zip(repeated,trajectories,strict=True)])
                    target=torch.as_tensor(witness_or_logits(margins.cpu().double().numpy(),.95)[:,0]/4,
                                           device=protocol.device,dtype=torch.float32)
                elif offline_logits is not None:
                    divisor=1.0 if cache.get("target_logits_are_final_at_temperature",False) else temperature
                    target=torch.tensor([offline_logits[row["id"]]/divisor for row in local_rows],
                                        dtype=torch.float32,device=protocol.device).repeat_interleave(4)
                elif tree_probe:
                    target=torch.cat([tree_probe(protocol,teacher,im,[r["evidence"] for r in rs])[:,1:].max(-1).values
                                      for im,rs in zip(images,items,strict=True)])
                elif exact_probe:
                    target=torch.stack([exact_probe(protocol,teacher,im,r["evidence"])[1:].max()
                                        for im,r in zip(repeated,trajectories,strict=True)])
                else:
                    target=torch.stack([rule_score(protocol,teacher,im,r["evidence"])[1:].max()
                                        for im,r in zip(repeated,trajectories,strict=True)])
                if not vanilla:
                    target=target*logits_a+logits_b
            torch.cuda.synchronize()
            teacher_seconds=time.perf_counter()-tick
            tick=time.perf_counter()
            if omega < 1.:
                s_inputs=evidence_batch(protocol,repeated,trajectories,False)
            else:
                evidence_lengths=[len(r["evidence_ids"]) for r in trajectories]
                s_inputs=(None,None,None,evidence_lengths)
            texts=[protocol.answer_text(r["evidence"]) for r in trajectories]
            answers=right_padded(protocol,lambda:protocol.encode(repeated,texts))
            with torch.autocast("cuda",dtype=torch.bfloat16):
                output_step=student_step(s_inputs,answers,t_hidden,
                                         teacher.get_output_embeddings() if teacher is not None else None,
                                         target,omega,decision,probe=diagnostic,monitor=bool(rescue),
                                         teacher_verdict_hidden=teacher_verdict_hidden,rank_valid=rank_valid,
                                         veto_beta=(1. - (offset//global_batch)/57.) if args.veto else None)
            details={}
            if diagnostic:
                e,d,e_sum,d_sum,z,mass=output_step
                stats=torch.stack((e.detach()+d.detach(),e_sum,d_sum,
                                   (z.sigmoid()*(-z).sigmoid()<1e-3).sum(),
                                   z.new_tensor(sum(bool(l) for l in s_inputs[3]))))
                # Each rank owns only its local trajectories; gradients and candidate
                # mass are summed across ranks below, so normalize by the global count.
                global_rollouts = 4 * len(chunk)
                details=split_probe_backward(e,d,tuple(params.values()),global_rollouts)
                # Preserve item pairing across ranks and group by teacher target sign.
                local_scores=torch.stack((z,target),dim=1)
                gathered=[torch.empty_like(local_scores) for _ in range(world)]
                dist.all_gather(gathered,local_scores)
                global_z,global_target=torch.cat(gathered).T
                quantiles=torch.quantile(global_z,global_z.new_tensor([.1,.9])).tolist()
                low,high=global_z[global_target<0],global_z[global_target>=0]
                details.update(mean_student_logit=global_z.mean().item(),logit_p10=quantiles[0],logit_p90=quantiles[1],
                               mean_student_probability=global_z.sigmoid().mean().item(),
                               mean_student_logit_negative_target=low.mean().item() if low.numel() else None,
                               mean_student_logit_positive_target=high.mean().item() if high.numel() else None,
                               global_saturation=(global_z.sigmoid()*(-global_z).sigmoid()<1e-3).float().mean().item(),
                               logit_p50=global_z.median().item())
                guard_streak = guard_streak + 1 if global_z.mean().item() > 8 else 0
                details["rescue_guard_streak"] = guard_streak
                dist.all_reduce(mass)
                details["candidate_mass_mean"]=mass.item()/global_rollouts
            else:
                total,stats=output_step[:2]
                (total*world/(4*len(chunk))).backward()
                if vanilla and args.smoke:
                    smoke_stats=stats.clone()
                    dist.all_reduce(smoke_stats)
                    smoke_loss,smoke_evidence,smoke_verdict,smoke_saturated,smoke_usable=smoke_stats.tolist()
                    n=4*len(chunk)
                    if (not all(math.isfinite(x) and x>=0 for x in
                                (smoke_loss,smoke_evidence,smoke_verdict))
                            or smoke_usable==0 or smoke_saturated==n):
                        raise RuntimeError("Vanilla OPCD smoke found invalid loss, empty evidence, or full saturation")
                    details.update(global_saturation=smoke_saturated/n,global_loss_per_rollout=smoke_loss/n)
                if rescue:
                    z=output_step[2]
                    negative=target<0
                    checks=torch.stack((z.sum(),(z.sigmoid()*(-z).sigmoid()<1e-3).sum(),
                                        torch.where(negative,z,0).sum(),negative.sum()))
                    dist.all_reduce(checks)
                    total_z,saturated,negative_z,neg_n=checks.tolist()
                    n=4*len(chunk)
                    mean_z,saturation=total_z/n,saturated/n
                    guard_streak=guard_streak+1 if mean_z>8 else 0
                    details.update(mean_student_logit=mean_z,global_saturation=saturation,
                                   mean_student_logit_negative_target=negative_z/neg_n if neg_n else None,
                                   mean_student_logit_positive_target=(total_z-negative_z)/(n-neg_n) if n>neg_n else None,
                                   negative_targets=int(neg_n),rescue_guard_streak=guard_streak)
            if mixed_beta or rank_weight:
                details.update(student_step.module.research_stats)
            norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            if not norm.isfinite() or norm.detach().item()<=0:
                raise RuntimeError("LoRA gradient absent")
            learning_rate=optim.param_groups[0]["lr"]
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            student_seconds=time.perf_counter()-tick
            row=dict(update=offset//global_batch+1,prompts=min(offset+global_batch,len(take)),local_prompts=len(local_rows),
                     loss_per_rollout=float(stats[0]/len(trajectories)),evidence_rkl_sum=float(stats[1]),
                     verdict_loss_sum=float(stats[2]),saturated=int(stats[3]),usable=int(stats[4]),
                     natural_eos=sum(r["natural_eos"] for r in trajectories),
                     sentence_stop=sum(r["sentence_stop"] for r in trajectories),
                     length_truncated=sum(r["length_truncated"] for r in trajectories),
                     usable_completed=sum(r["usable_evidence"] and (r["natural_eos"] or r["sentence_stop"])
                                          for r in trajectories),
                     gradient_norm=norm.detach().item(),allocated_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                     online_rule_probes=24*len(trajectories) if args.ablation=="E11" or (offline_logits is None and not vanilla) else 0,
                     generation_seconds=generation_seconds,teacher_seconds=teacher_seconds,
                     student_seconds=student_seconds,elapsed_seconds=time.perf_counter()-t0,
                     learning_rate=learning_rate,**details)
            guard_triggered = bool(rescue and row["update"] >= 5 and guard_streak >= 2)
            row["guard_triggered"] = guard_triggered
            stream.write(json.dumps(row,allow_nan=False)+"\n")
            if rank==0:
                print(json.dumps(row,allow_nan=False),flush=True)
            if guard_triggered and not args.guard_log_only:
                raise RuntimeError("Rescue guard: mean student logit exceeded +8 on consecutive steps")
    if not args.smoke and rank==0:
        save_adapter(student,params,output)
    dist.barrier()


if __name__=="__main__":
    main()

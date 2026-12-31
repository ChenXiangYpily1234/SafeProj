"""Three-seed HM LoRA training. Run via torchrun --nproc-per-node=8.

The two-update smoke and full run start from the same base and use the same
399-update learning-rate schedule. Neither mode evaluates any held-out data.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import random
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import get_cosine_schedule_with_warmup

from protocol import (
    BASE_PROMPT, DATA, EVIDENCE_LIMIT, GLOBAL_BATCH, LEARNING_RATE, LORA_ALPHA,
    LORA_DROPOUT, LORA_RANK, LORA_TARGETS, OUT, SEED, STUDENT, TEACHER,
    TEMPERATURE, WARMUP_UPDATES, WORLD_SIZE, choice_ids, encode_images,
    evidence_prompt, fp32_binary_head, generate_evidence, load_model,
    load_processor, open_image, render, rows, sha256, OUT as PHASE2_OUT,
)

SEED = int(os.environ["HM_RUN_SEED"])
OUT = Path(os.environ["HM_RUN_OUT"]).resolve()

GLOBAL_BATCH = 64
EPOCHS = 3
METHODS = {
    "M01": "Vanilla OPCD",
    "M02": "Noisy-OR",
    "M03": "Product-AND",
    "M04": "R2-Guard HM adaptation",
    "M05a": "Veto Raw LogSat",
    "M06": "Single-P Eq.5 W85",
}
K = 4
OMEGA = 0.3
GRAD_CLIP = 1.0
GRAD_LIMIT = 100.0
SAT_FACTOR = 1e-3
MICROBATCH = 8  # Rollouts per backward, not the global prompt count.


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def adapter_model(base):
    targets = [name for name, module in base.named_modules()
               if name.startswith("model.language_model.")
               and name.rsplit(".", 1)[-1] in LORA_TARGETS
               and isinstance(module, torch.nn.Linear)]
    if len(targets) != base.config.text_config.num_hidden_layers * len(LORA_TARGETS):
        raise RuntimeError("Unexpected count of LoRA target projections")
    config = LoraConfig(task_type="CAUSAL_LM", target_modules=targets, r=LORA_RANK,
                        lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none")
    model = get_peft_model(base, config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if len(params) != 2 * len(targets) or any(
            ".language_model." not in k or not (".lora_A." in k or ".lora_B." in k)
            for k in params):
        raise RuntimeError("Only the language LoRA A/B tensors may be trainable")
    return model, list(params.values())


def save_adapter(model, directory, count):
    state = get_peft_model_state_dict(model, save_embedding_layers=False)
    if len(state) != count or any(not k.endswith((".lora_A.weight", ".lora_B.weight"))
                                  or ".language_model." not in k for k in state):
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


def full_vocab_kl(s_hidden, t_hidden, s_head, t_head, beta, reference=None):
    """Exact FP32 token KL, with fixed prefixes and a detached teacher."""
    zs = s_head(s_hidden)
    with torch.no_grad():
        zt = t_head(t_hidden)
        if zs.dtype != torch.float32 or zt.dtype != torch.float32:
            raise RuntimeError("Both output heads must compute logits in FP32")
        if beta is not None:
            zt = (zt + beta * (zs.detach() if reference is None else s_head(reference))) / (1 + beta)
        log_q = zt.log_softmax(-1)
    log_p = zs.log_softmax(-1)
    return (log_p.exp() * (log_p - log_q)).sum(-1)


def evidence_states(model, proc, device, images, ids, rules):
    prefix = render(proc, evidence_prompt(rules))
    batch = encode_images(proc, [prefix] * len(images), images, device)
    width = batch.input_ids.size(1)
    length = max(map(len, ids))
    if width + length > 8192:
        raise ValueError("Evidence would exceed the locked input limit")
    mask = torch.arange(length, device=device)[None, :] < batch.input_ids.new_tensor(
        [len(seq) for seq in ids])[:, None]
    tokens = batch.input_ids.new_full(mask.shape, proc.tokenizer.pad_token_id)
    tokens[mask] = batch.input_ids.new_tensor([t for seq in ids for t in seq])
    batch["input_ids"] = torch.cat((batch.input_ids, tokens), -1)
    batch["attention_mask"] = torch.cat((batch.attention_mask, mask.to(batch.attention_mask.dtype)), -1)
    if "mm_token_type_ids" in batch:
        batch["mm_token_type_ids"] = F.pad(batch["mm_token_type_ids"], (0, length))
    hidden = model.model(**batch, use_cache=False).last_hidden_state
    # Token i is predicted at the position immediately preceding that token.
    return hidden[:, width - 1:width - 1 + length][mask]


def verdict_states(model, proc, device, images, texts, rules):
    prompts = [render(proc, BASE_PROMPT, evidence=text, rule_context=rules) for text in texts]
    batch = encode_images(proc, prompts, images, device)
    if not batch.attention_mask[:, -1].all():
        raise RuntimeError("Verdict positions must use left padding")
    return model.model(**batch, use_cache=False).last_hidden_state[:, -1]


def micro_loss(student, teacher, proc, choices, device, images, rolls, targets, beta, frozen=None):
    """Return one loss per rollout; M01 uses the online raw-overall target."""
    ids = [seq if text else [] for seq, text, _ in rolls]
    texts = [text for _, text, _ in rolls]
    lens = list(map(len, ids))
    base = student.get_base_model()
    s_head, t_head = base.get_output_embeddings(), teacher.get_output_embeddings()
    with torch.no_grad():
        if max(lens):
            te = evidence_states(teacher, proc, device, images, ids, True)
        if targets is None:
            td = verdict_states(teacher, proc, device, images, texts, True)
    sd = verdict_states(base, proc, device, images, texts, False)
    pair = fp32_binary_head(base, sd, choices)
    if pair.dtype != torch.float32:
        raise RuntimeError("Expected FP32 Yes/No readout")
    z = pair[:, 1] - pair[:, 0]
    if targets is None:
        tpair = fp32_binary_head(teacher, td, choices)
        if tpair.dtype != torch.float32:
            raise RuntimeError("Expected FP32 teacher Yes/No readout")
        teacher_logit = tpair[:, 1] - tpair[:, 0]
        target = (teacher_logit.double() / TEMPERATURE).sigmoid().float()
        decision = F.binary_cross_entropy_with_logits(z, target, reduction="none")
    else:
        # Cached values are final T=4 probabilities, including the raw M05
        # target. Veto adds the current detached student in logit space.
        target = torch.tensor(targets, dtype=torch.float64, device=device)
        if beta is not None:
            if frozen is not None and "z" not in frozen:
                frozen["z"]=z.detach().clone()
            bridge = torch.logit(target) + beta * (z.detach() if frozen is None else frozen["z"]).double()
            target = (bridge / (1 + beta) if NORMALIZED else bridge).sigmoid()
        decision = F.binary_cross_entropy_with_logits(z, target.float(), reduction="none")
    counts = z.new_tensor(lens)
    evidence = torch.zeros_like(decision)
    if max(lens):
        se = evidence_states(base, proc, device, images, ids, False)
        # M05b alone normalizes the evidence bridge. All methods retain Evidence RKL.
        if frozen is not None and NORMALIZED:
            if "se" not in frozen:
                frozen["se"]=se.detach().clone()
            chunks=[full_vocab_kl(sh,th,s_head,t_head,beta,ref)
                    for sh,th,ref in zip(se.split(48),te.split(48),frozen["se"].split(48),strict=True)]
        else:
            chunks = [checkpoint(full_vocab_kl, sh, th, s_head, t_head, beta if NORMALIZED else None, use_reentrant=False)
                      for sh, th in zip(se.split(48), te.split(48), strict=True)]
        owner = torch.repeat_interleave(torch.arange(len(rolls), device=device),
                                       counts.long(), output_size=se.size(0))
        evidence = evidence.index_add(0, owner, torch.cat(chunks)) / counts.clamp_min(1)
    loss = torch.where(counts > 0, (1 - OMEGA) * evidence + OMEGA * decision, decision)
    with torch.no_grad():
        probs=z.sigmoid()
        saturation = (probs * (-z).sigmoid()) < SAT_FACTOR
        stats = torch.stack((loss.sum(), evidence.sum(), decision.sum(), z.sum(),
                             saturation.sum(), counts.eq(0).sum(), counts.sum(),
                             (z * 4 == (z * 4).round()).sum(),
                             (probs > .99).sum(), (probs < .01).sum())).double()
    return loss.sum(), stats


def reduce_gradients(parameters):
    """Sum gradients already normalized by the real global rollout count.

    Explicit reduction permits a different number of local backwards per rank
    for the last 52 prompts without padding, duplication or a second average.
    """
    grads = [p.grad for p in parameters]
    if any(g is None for g in grads):
        raise RuntimeError("Missing gradient for a language LoRA tensor")
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    for p, g in zip(parameters, flat.split([g.numel() for g in grads]), strict=True):
        p.grad = g.view_as(p)
    return float(torch.nn.utils.clip_grad_norm_(parameters, GRAD_CLIP))


def guard_reason(stats, grad_norm):
    if not all(math.isfinite(v) for v in [*stats.values(), grad_norm]):
        return "nonfinite_loss_logit_or_gradient"
    if stats["quarter_grid_fraction"] > 0.01:
        return "logit_quantization"
    return None


def inputs(method, smoke):
    PHASE2_OUT = OUT.parents[1] / ("hm_singlep_opcd" if method=="M06" else "hm_8row_seed42")
    gate = json.loads((PHASE2_OUT / "static_replay.json").read_text())
    if method not in METHODS or gate["gate_passed"] is not True or gate["temperature"] != TEMPERATURE:
        raise RuntimeError("Phase 1 gate closed or target temperature mismatch")
    train = rows("train", labels=False)
    expected = {str(row["id"]) for row in train}
    if len(train) != 8500 or len(expected) != len(train):
        raise RuntimeError("Unexpected or duplicate HM training IDs")
    random.Random(SEED).shuffle(train)
    targets = None
    path = (PHASE2_OUT if method=="M06" else PHASE2_OUT / "teacher_cache/train") / "targets.json"
    if method != "M01":
        if gate["targets_sha256"] != sha256(path):
            raise RuntimeError("Offline training target checksum does not match static replay")
        targets = json.loads(path.read_text())[method[:3]]
        if targets.keys() != expected or any(
                not math.isfinite(v) or not 0 <= v <= 1 for v in targets.values()):
            raise ValueError("Invalid or incomplete training cache")
    signature = dict(seed=SEED, train_sha256=sha256(DATA / "train.json"),
                     trainer_sha256=sha256(Path(__file__)),
                     protocol_sha256=sha256(Path(__file__).with_name("protocol.py")),
                     replay_sha256=sha256(PHASE2_OUT / "static_replay.json"),
                     targets_sha256=sha256(path) if targets is not None else None)
    if not smoke:
        previous = OUT / "smoke" / method
        info = json.loads((previous / "train_summary.json").read_text())
        if not (info["success"] and info["updates"] == 2 and info["method"] == method
                and info["signature"] == signature
                and (previous / "adapter_model.safetensors").is_file()
                and (previous / "adapter_config.json").is_file()):
            raise RuntimeError("Missing or mismatched two-step smoke run")
    return train, targets, signature, gate["locked_alpha"], gate["m06_locked_method"]


def evaluate_probe(student, teacher, proc, choices, device, images, rolls, targets, beta, references):
    student.eval()
    losses = torch.zeros((), dtype=torch.float64, device=device)
    n = len(rolls)
    with torch.no_grad():
        for i in range(0, n, MICROBATCH):
            sl = slice(i, i+MICROBATCH)
            value, _ = micro_loss(student, teacher, proc, choices, device, images[sl],
                                  rolls[sl], None if targets is None else targets[sl], beta, references.setdefault(i,{}))
            losses += value.double()
    dist.all_reduce(losses)
    return float(losses.item() / (n * WORLD_SIZE))


def build_scheduler(optimizer, updates):
    """Six updates warm up from 1/6 LR to full LR; update one is nonzero."""
    def scale(step):
        if step < WARMUP_UPDATES:
            return min(1.0, (step+1)/WARMUP_UPDATES)
        decay_steps=max(1,updates-WARMUP_UPDATES)
        progress=min(1., max(0., (step-WARMUP_UPDATES)/decay_steps))
        return .5*(1.+math.cos(math.pi*progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def run(method, smoke, device):
    rank = dist.get_rank()
    train, cache, signature, alpha, m06_locked = inputs(method, smoke)
    per_epoch = math.ceil(len(train) / GLOBAL_BATCH)
    updates = EPOCHS * per_epoch
    assert updates == 399
    steps = 2 if smoke else updates
    out = (OUT / "smoke" if smoke else OUT) / method
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        if any((out / name).exists() for name in ("train_log.jsonl", "adapter_model.safetensors",
                                                   "train_summary.json", "train_config.json")):
            raise FileExistsError(f"Training artifacts already exist under {out}")
        write_json(out / "train_config.json", dict(
            method=method, name=METHODS[method], smoke=smoke, seed=SEED,
            prompts=len(train), epochs=EPOCHS, updates=steps, scheduler_updates=updates,
            gpu_count=WORLD_SIZE, global_batch=GLOBAL_BATCH, rollouts=K,
            evidence_limit=EVIDENCE_LIMIT, rollout_temperature=1.0, rollout_top_p=1.0,
            optimizer="AdamW", learning_rate=LEARNING_RATE, weight_decay=0.01,
            scheduler="cosine", warmup_updates=WARMUP_UPDATES, gradient_clip=GRAD_CLIP,
            preclip_gradient_limit=GRAD_LIMIT, saturation_factor=SAT_FACTOR,
            protections={"nonfinite":"immediate", "gradient_norm_gt":100.0,
                         "gradient_spike_consecutive_steps":3,
                         "relative_saturation_increment":0.25,
                         "relative_saturation_absolute_cap":0.85,
                         "relative_saturation_action":"log_only","relative_saturation_consecutive_steps":3,
                         "single_direction_probability":">0.99 or <0.01 exceeds 95% for 5 consecutive steps"},
            warmup_schedule="6 updates, first LR=base/6, update 6 reaches base",
            m06_locked_method=m06_locked if method=="M06" else None,
            lora_rank=LORA_RANK, lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT, target_modules=LORA_TARGETS,
            student=str(STUDENT), teacher=str(TEACHER), logits="float32",
            evidence_loss="token_rkl",
            decision_loss="raw_overall_binary_fkl" if method == "M01" else "veto_binary_fkl" if method.startswith("M05") else "binary_fkl",
            normalized_evidence_and_decision=NORMALIZED, omega=OMEGA,
            decision_temperature=TEMPERATURE,
            alpha=alpha if method == "M06" else None, signature=signature))
    dist.barrier()
    torch.manual_seed(SEED)
    proc = load_processor(STUDENT)
    choices = choice_ids(proc)
    teacher = load_model(TEACHER, device).eval().requires_grad_(False)
    student, params = adapter_model(load_model(STUDENT, device))
    base = student.get_base_model()
    for model in (base, teacher):
        if not getattr(model.get_output_embeddings(), "_hm_fp32_forward", False):
            raise RuntimeError("FP32 output head is required for all models")
    for p in params:
        dist.broadcast(p.detach(), src=0)
    torch.manual_seed(SEED + rank)
    torch.use_deterministic_algorithms(True)
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=.01)
    scheduler = build_scheduler(optimizer, updates)
    completed, reason = 0, None
    initial_saturation = None
    counters={"gradient_spike":0,"relative_saturation":0}
    direction_window=deque(maxlen=5)
    fixed_probe=None
    probe_loss_before=None
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    dist.barrier()
    start = time.perf_counter()
    for step in range(1, steps + 1):
        tick = time.perf_counter()
        epoch, offset = divmod(step - 1, per_epoch)
        if epoch and offset == 0:
            random.Random(SEED + epoch).shuffle(train)
        batch = train[offset * GLOBAL_BATCH:(offset+1) * GLOBAL_BATCH]
        local = batch[rank::WORLD_SIZE]
        images = [open_image(row) for row in local]
        student.eval()
        prompts = [render(proc, evidence_prompt(False))] * len(local)
        gen = encode_images(proc, prompts, images, device)
        rolls = generate_evidence(base, proc, gen, sample=True)
        if len(rolls) != len(local) * K:
            raise RuntimeError("Incorrect number of on-policy trajectories")
        del gen
        student.train()
        expanded = [image for image in images for _ in range(K)]
        targets = None if cache is None else [cache[str(row["id"])] for row in local for _ in range(K)]
        beta = 1 - (step - 1) / (updates - 1) if method.startswith("M05") else None
        if smoke and step == 1:
            local_targets=None if targets is None else targets
            references={}
            probe_loss_before=evaluate_probe(student,teacher,proc,choices,device,expanded,rolls,local_targets,beta,references)
            fixed_probe=(images,rolls,local_targets,beta)
            student.train()
        optimizer.zero_grad(set_to_none=True)
        n = len(batch) * K
        sums = torch.zeros(11, dtype=torch.float64, device=device)
        sums[-1] = sum(truncated for _, _, truncated in rolls)
        for i in range(0, len(rolls), MICROBATCH):
            sl = slice(i, i + MICROBATCH)
            loss, stats = micro_loss(student, teacher, proc, choices, device, expanded[sl],
                                     rolls[sl], None if targets is None else targets[sl], beta)
            sums[:-1] += stats
            (loss / n).backward()
        dist.all_reduce(sums)
        norm = reduce_gradients(params)
        fields = ("loss", "evidence_loss", "verdict_loss", "mean_student_logit", "saturation",
                  "empty_evidence", "mean_evidence_tokens", "quarter_grid_fraction",
                  "probability_above_0_99", "probability_below_0_01", "truncation")
        record = dict(zip(fields, (sums / n).tolist(), strict=True))
        if initial_saturation is None:
            initial_saturation=record["saturation"]
        sat_limit=min(initial_saturation+.25,.85)
        counters["gradient_spike"]=counters["gradient_spike"]+1 if norm>GRAD_LIMIT else 0
        counters["relative_saturation"]=counters["relative_saturation"]+1 if record["saturation"]>sat_limit else 0
        direction_window.append(1 if record["probability_above_0_99"]>.95 else -1 if record["probability_below_0_01"]>.95 else 0)
        reason=guard_reason(record,norm)
        if reason is None and counters["gradient_spike"]>=3:
            reason="gradient_norm_above_100_for_3_steps"
        record["relative_saturation_warning"]=counters["relative_saturation"]>=3
        if reason is None and abs(sum(direction_window))==5:
            reason="single_direction_collapse_for_5_steps"
        record.update(initial_saturation=initial_saturation,relative_saturation_limit=sat_limit,
                      gradient_spike_counter=counters["gradient_spike"],
                      relative_saturation_counter=counters["relative_saturation"],
                      direction_window_all_collapsed=bool(abs(sum(direction_window))==5))
        record.update(gradient_norm=norm, learning_rate=optimizer.param_groups[0]["lr"])
        if reason is None:
            optimizer.step()
            scheduler.step()
            completed += 1
            b_values=[p.detach().abs().max() for name,p in student.named_parameters()
                      if p.requires_grad and ".lora_B." in name]
            record["lora_B_nonzero"]=bool(b_values and max(float(v) for v in b_values)>0)
            if smoke and not record["lora_B_nonzero"]:
                reason="lora_parameters_did_not_update"
            record["actual_optimizer_update"]=(reason is None)
        else:
            record["lora_B_nonzero"]=False
            record["actual_optimizer_update"]=False
        torch.cuda.synchronize()
        if rank == 0:
            record = {k: v if math.isfinite(v) else None for k, v in record.items()}
            record.update(step=step, epoch=epoch+1, prompts=len(batch), rollouts=n, veto_beta=beta,
                          updated=not reason, guard_reason=reason,
                          seconds=time.perf_counter() - tick,
                          peak_gpu_bytes_rank0=torch.cuda.max_memory_allocated())
            line = json.dumps(record, allow_nan=False)
            with (out / "train_log.jsonl").open("a") as stream:
                stream.write(line + "\n")
            print(line, flush=True)
        if reason:
            break
        if not smoke and step % per_epoch == 0:
            dist.barrier()
            if rank == 0:
                directory = out / f"epoch{epoch+1}"
                directory.mkdir()
                cfg = student.peft_config["default"]
                prior = cfg.inference_mode
                try:
                    save_adapter(student, directory, len(params))
                finally:
                    cfg.inference_mode = prior
            dist.barrier()
    dist.barrier()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    probe_loss_after=None
    if smoke and reason is None and completed==2 and fixed_probe is not None:
        probe_images,probe_rolls,probe_targets,probe_beta=fixed_probe
        probe_expanded=[image for image in probe_images for _ in range(K)]
        probe_loss_after=evaluate_probe(student,teacher,proc,choices,device,probe_expanded,
                                        probe_rolls,probe_targets,probe_beta,references)
        if not (math.isfinite(probe_loss_before) and math.isfinite(probe_loss_after)
                and probe_loss_after < probe_loss_before):
            reason="smoke_fixed_rollout_loss_did_not_decrease"
    if rank == 0:
        if smoke and reason is None:
            save_adapter(student, out, len(params))
        write_json(out / "train_summary.json", dict(
            method=method, smoke=smoke, updates=completed, attempted_updates=step,
            success=reason is None and completed == steps, guard_triggered=bool(reason),
            reason=reason, final_saturation=record["saturation"], seconds=elapsed,
            gpu_hours=elapsed * WORLD_SIZE / 3600, timing="synchronized_training_loop",
            actual_optimizer_updates=completed, initial_saturation=initial_saturation,
            probe_loss_before=probe_loss_before,probe_loss_after=probe_loss_after,
            probe_loss_decreased=(probe_loss_after is not None and probe_loss_after<probe_loss_before),
            signature=signature))
    dist.barrier()
    return 42 if reason else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--smoke", action="store_true")
    global NORMALIZED
    args = parser.parse_args()
    NORMALIZED = args.method == "M05b"
    if int(os.environ["WORLD_SIZE"]) != WORLD_SIZE:
        raise RuntimeError("HM training requires exactly eight ranks")
    local = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(2)
    torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    random.seed(SEED)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    try:
        return run(args.method, args.smoke, torch.device("cuda", local))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())

"""Single-device and torchrun LoRA distillation with Dev-only checkpoint selection (Appendix B.3)."""

import json
import math
import os
import random
from datetime import timedelta
from types import MappingProxyType

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_auc_score
from torch import distributed as dist

from .controls import DYNAMIC
from .core import kl_trust_weight
from .data import align, chunks, disjoint, read_rows, write_json, write_rows
from .losses import verdict_loss
from .metrics import scores
from .model import Verifier


class Schedule:
    def __init__(self, task, n, batch_size=None, epochs=None, warmup=None, schedule="cosine"):
        self.task = task
        self.schedule = schedule
        if schedule not in ("constant", "cosine"):
            raise ValueError("Unknown learning-rate schedule")
        self.batch_size = (128 if task == "evade" else 64) if batch_size is None else batch_size
        self.epochs = (
            (3 if task == "hm" else 2 if task == "math" else 1) if epochs is None else epochs
        )
        self.warmup = (6 if task == "evade" else 10) if warmup is None else warmup
        if min(n, self.batch_size, self.epochs) < 1 or self.warmup < 0:
            raise ValueError("Invalid training schedule")
        # The math runs use complete effective batches. Vision keeps its last partial batch.
        self.per_epoch = (
            max(1, n // self.batch_size) if task == "math" else math.ceil(n / self.batch_size)
        )
        self.total = self.epochs * self.per_epoch
        if task == "evade":
            self.checkpoints = {self.total}
        else:
            interval = max(1, self.per_epoch // 2) if task == "math" else self.per_epoch
            self.checkpoints = set(range(interval, self.total + 1, interval)) | {self.total}

    def batches(self, rows, seed):
        order = list(rows)
        for epoch in range(self.epochs):
            random.Random(seed + epoch).shuffle(order)
            yield from chunks(order[: self.per_epoch * self.batch_size], self.batch_size)

    def scale(self, step):
        if self.schedule == "constant":
            return 1.0
        if step <= self.warmup:
            return step / self.warmup
        decay = max(1, self.total - self.warmup - int(self.task == "math"))
        return 0.5 * (1 + math.cos(math.pi * (step - self.warmup - 1) / decay))


def adapt(model):
    """Restrict LoRA to the seven projections of each language layer."""
    projections = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    names = [
        name
        for name, layer in model.named_modules()
        if name.startswith(("model.layers.", "model.language_model.layers."))
        and name.split(".")[-1] in projections
        and isinstance(layer, torch.nn.Linear)
    ]
    layers = model.config.get_text_config().num_hidden_layers
    if len(names) != 7 * layers:
        raise ValueError("Expected seven LoRA projections per language layer")
    config = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        bias="none",
        target_modules=names,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def rank_and_size():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def sync_gradients(parameters):
    """Sum globally normalized contributions, including empty final shards."""
    for p in parameters:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)


def predict_dev(student, dev, root, micro):
    rank, world = rank_and_size()
    local = student.predict(dev[rank::world], root, micro)
    if world == 1:
        return local
    gathered = [None] * world
    dist.all_gather_object(gathered, local)
    return align(dev, {r["id"]: r for part in gathered for r in part})


def update(optimizer, parameters, batch, micro_batch, sum_loss, step):
    """Accumulate micro-batch sums into one example-weighted optimizer step."""
    optimizer.zero_grad(set_to_none=True)
    rank, world = rank_and_size()
    for part in chunks(batch[rank::world], micro_batch):
        loss = sum_loss(part) / len(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        loss.backward()
    if world > 1:
        sync_gradients(parameters)
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    if step <= 10 and norm > 20:
        raise FloatingPointError(f"Gradient norm {norm.item()} exceeded 20 at step {step}")
    optimizer.step()


def train(args):
    """Use one process per device, with global batches independent of world size."""
    launch = int(os.environ.get("WORLD_SIZE", 1)) > 1 and not dist.is_initialized()
    if launch:
        cpu = torch.device(args.device).type == "cpu"
        if not cpu:
            local = int(os.environ["LOCAL_RANK"])
            args.device = f"cuda:{local}"
            torch.cuda.set_device(local)
        dist.init_process_group("gloo" if cpu else "nccl", timeout=timedelta(minutes=30))
    try:
        return train_local(args)
    finally:
        if launch:
            dist.destroy_process_group()


def train_local(args):
    rank, world = rank_and_size()
    rows, dev = read_rows(args.train), read_rows(args.dev)
    disjoint(rows, dev)
    bundle = json.loads(args.targets.read_text(encoding="utf-8"))
    if bundle["task"] != args.task:
        raise ValueError("Wrong task for this target file")
    dynamic = bundle["mode"] in DYNAMIC
    if dynamic:
        if args.opcd_teacher:
            raise ValueError("Verdict-only dynamic baselines are defined for Direct-KD")
        if not np.isfinite(align(rows, bundle["teacher_logits"])).all():
            raise ValueError("Invalid teacher logits")
    targets = MappingProxyType(bundle["targets"])
    values = np.asarray(align(rows, targets), dtype=float)
    align(dev, bundle["dev_targets"])
    if not np.all((1e-6 <= values) & (values <= 1 - 1e-6)):
        raise ValueError("Invalid or unclipped targets")
    if {r.get("label") for r in dev} != {0, 1}:
        raise ValueError("Dev must have both binary labels")
    if args.kl_trust and not args.opcd_teacher:
        raise ValueError("--kl-trust applies only to OPCD evidence")
    if args.vanilla_opcd and (not args.opcd_teacher or args.kl_trust or bundle["mode"] != "raw"):
        raise ValueError("Vanilla OPCD needs a raw bundle and an online teacher without KLTrust")
    if args.task == "math" and args.opcd_teacher and bundle.get("purpose") == "direct":
        raise ValueError("Use an independent math OPCD cache")
    warmup = args.warmup
    if args.opcd_teacher and args.task == "hm" and warmup is None:
        warmup = 6
    plan = Schedule(
        args.task,
        len(rows),
        args.batch_size,
        args.epochs,
        0 if args.schedule == "constant" else warmup,
        args.schedule,
    )
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    student = Verifier(args.task, args.model, args.device, internvl=args.internvl)
    if args.opcd_teacher and (args.internvl or student.family == "llama"):
        raise ValueError("OPCD recipes use matched Qwen3 models")
    student.adapter_model = adapt(student.adapter_model)
    parameters = [p for p in student.model.parameters() if p.requires_grad]
    if world > 1:
        with torch.no_grad():
            for param in parameters:
                dist.broadcast(param, src=0)
        torch.manual_seed(args.seed + rank)
    optimizer = torch.optim.AdamW(parameters, lr=5e-5, weight_decay=0.01)

    online = None
    if args.opcd_teacher:
        from .opcd import Online

        online = Online(student, args)
        raw = align(rows, bundle["q0"])
        weights = kl_trust_weight(values, raw) if args.kl_trust else np.ones_like(values)
        trust = {r["id"]: float(w) for r, w in zip(rows, weights, strict=True)}

    def sum_loss(batch):
        if online:
            return sum(
                online.loss(r, args.train.parent, targets[r["id"]], trust[r["id"]]) for r in batch
            )
        logits = student.student(batch, args.train.parent)
        source = bundle["teacher_logits"] if dynamic else targets
        q = logits.new_tensor([source[r["id"]] for r in batch])
        return verdict_loss(
            bundle["mode"], logits, q, bundle["temperature"], step, plan.total
        ).sum()

    best, history = -math.inf, []
    for step, batch in enumerate(plan.batches(rows, args.seed), 1):
        student.model.train()
        optimizer.param_groups[0]["lr"] = 5e-5 * plan.scale(step)
        update(optimizer, parameters, batch, args.micro_batch, sum_loss, step)
        if step not in plan.checkpoints:
            continue
        predictions = predict_dev(student, dev, args.dev.parent, args.micro_batch)
        if rank == 0:
            write_rows(args.out / "checkpoints" / f"{step}.jsonl", predictions)
        y, z, p = scores(predictions)
        auc, brier = float(roc_auc_score(y, z)), float(np.mean((p - y) ** 2))
        history.append(dict(step=step, auroc=auc, brier=brier))
        score = auc if args.task == "hm" else -brier
        if score > best:  # strict improvement retains the earliest tie
            best, best_step, best_dev = score, step, predictions
            if rank == 0:
                student.adapter_model.save_pretrained(
                    args.out / "adapter", safe_serialization=True, save_embedding_layers=False
                )
    if rank == 0:
        write_rows(args.out / "dev.jsonl", best_dev)
    report = dict(
        task=args.task,
        mode=bundle["mode"],
        rho=bundle["rho"],
        seed=args.seed,
        world_size=world,
        updates=plan.total,
        best_step=best_step,
        batch_size=plan.batch_size,
        rollouts=4 if online else 0,
        vanilla_opcd=args.vanilla_opcd,
        evidence_weight=online.weight if online else None,
        max_evidence_tokens=online.limit if online else None,
        kl_trust=args.kl_trust,
        micro_batch=args.micro_batch,
        epochs=plan.epochs,
        warmup=plan.warmup,
        schedule=plan.schedule,
        dev=history,
    )
    if rank == 0:
        write_json(args.out / "summary.json", report)
    if world > 1:
        dist.barrier()
    return report

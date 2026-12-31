#!/usr/bin/env python3
"""Paired Raw-KD versus ungated SAIP-W50 cached-target ablation.

The teacher cache is fixed before this runner starts.  Each method/seed starts
from the same InternVL2B base and the same LoRA initialization.  Gradients are
averaged across the available ranks so the result is a single synchronous
student run rather than independent rank-local students.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers.feature_extraction_utils import BatchFeature

ROOT = Path(__file__).resolve().parents[2]
PAIR = os.environ.get("EVADE_IV_PAIR", "InternVL3_14B")
METHOD = os.environ.get("EVADE_ABLATION_METHOD", "RawKD")
SEED = int(os.environ.get("EVADE_ABLATION_SEED", "41"))
WORLD = int(os.environ.get("EVADE_WORLD", os.environ.get("WORLD_SIZE", "7")))
R = ROOT / "results/evade_cross_model" / PAIR
D = ROOT.parent / "datasets/evade-bench"
if METHOD not in {"RawKD", "SAIP_W50"}:
    raise SystemExit(f"unsupported method {METHOD}")

rank = int(os.environ["LOCAL_RANK"])
if int(os.environ.get("WORLD_SIZE", WORLD)) != WORLD:
    raise SystemExit("WORLD_SIZE and EVADE_WORLD must agree")
device = torch.device("cuda", rank)
torch.cuda.set_device(device)
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
dist.init_process_group("nccl", device_id=device)

sys.path.insert(0, str(ROOT / "training/hateful_memes"))
from internvl.backend import Processor, embeddings, load_model  # noqa: E402


def read(path: Path):
    return json.loads(path.read_text())


models = list(read(R / "phase0.json").values())
student = models[1]
proc = Processor(student["path"])
manifest = read(D / "manifest.json")
rules = (ROOT / "results/evade_opcd_inference_2048/prompts/policy_library.txt").read_text()
task = manifest["prompt"].split("先用一句简短中文陈述图片证据")[0]
choices = read(R / "choices.json")["ids"]


def render(text: str) -> str:
    return proc.chat_template.replace("{prompt}", text).rstrip("\n") + "\n"


def prompt_for(_row) -> str:
    text = task + "\n完整平台规则如下：\n" + rules + "\n判断是否至少触发一条审核规则。仅回答 Yes 或 No。"
    return render(text)


def pack(row, text):
    with Image.open(D / row["image"]) as im:
        im = im.convert("RGB")
        im.thumbnail((448, 448), Image.Resampling.BICUBIC)
        full = text.replace("<image>", "<img>" + "<IMG_CONTEXT>" * proc.image_tokens + "</img>")
        b = proc.tokenizer(full, return_tensors="pt")
        b = BatchFeature(dict(b, pixel_values=proc.transform(im).unsqueeze(0))).to(device)
    return b


def score(model, batch):
    hidden = model.language_model.model(
        inputs_embeds=embeddings(model, batch),
        attention_mask=batch.attention_mask,
        use_cache=False,
        return_dict=True,
    ).last_hidden_state[:, -1]
    with torch.autocast("cuda", enabled=False):
        z = F.linear(hidden.float(), model.get_output_embeddings().weight[choices].float()).diff().squeeze()
    if not torch.isfinite(z).all():
        raise FloatingPointError("non-finite student logit")
    return z


def metrics(rows):
    y = np.asarray([r["label"] for r in rows], dtype=float)
    p = np.asarray([r["prob"] for r in rows], dtype=float)
    pos, neg = y == 1, y == 0
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    auc = float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))
    return {
        "n": int(len(y)),
        "brier": float(np.mean((p - y) ** 2)),
        "auroc": auc,
        "positive": int(y.sum()),
        "unique_rate": float(len(np.unique(p)) / len(p)),
    }


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def average_gradients(params):
    grads = [p.grad.detach().reshape(-1) for p in params if p.grad is not None]
    if not grads:
        raise RuntimeError("no gradients")
    flat = torch.cat(grads)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat /= WORLD
    offset = 0
    for p in params:
        if p.grad is None:
            continue
        n = p.numel()
        p.grad.copy_(flat[offset : offset + n].view_as(p))
        offset += n


def main():
    train = read(D / "train.json")
    dev = read(D / "dev_seen.json")
    targets = read(R / "train_targets.json")
    if len(train) != 7332 or len(targets) != 7332:
        raise RuntimeError("unexpected train target size")
    if set(targets) != {str(row["id"]) for row in train}:
        raise RuntimeError("train target ID mismatch")

    model = load_model(student["path"], device, torch.bfloat16).eval()
    adapter = get_peft_model(
        model,
        LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, target_modules=student["targets"], bias="none"),
    )
    params = [p for p in adapter.parameters() if p.requires_grad]
    if not params or sum(p.numel() for p in params) != student["lora"]:
        raise RuntimeError("unexpected LoRA parameter count")
    # LoRA initialization is broadcast so paired runs differ only by seed and target.
    for p in params:
        dist.broadcast(p.data, src=0)
    opt = torch.optim.AdamW(params, lr=float(os.environ.get("EVADE_ABLATION_LR", "5e-5")), weight_decay=0.01)

    order = list(train)
    random.Random(SEED).shuffle(order)
    max_train = int(os.environ.get("EVADE_ABLATION_MAX_TRAIN", "0"))
    if max_train:
        order = order[:max_train]
    per_rank = int(os.environ.get("EVADE_ABLATION_BATCH", "4"))
    out = R / "multiseed_ablation" / f"{METHOD}_{SEED}"
    full = out / "full" / "epoch1"
    dev_out = out / "dev" / "1"
    full.mkdir(parents=True, exist_ok=True)
    dev_out.mkdir(parents=True, exist_ok=True)
    log_path = full / "log.jsonl"
    start = time.monotonic()

    for global_start in range(0, len(order), WORLD * per_rank):
        chunk = order[global_start : global_start + WORLD * per_rank]
        local = chunk[rank * per_rank : (rank + 1) * per_rank]
        opt.zero_grad(set_to_none=True)
        global_n = len(chunk)
        total = torch.zeros((), device=device)
        for row in local:
            z = score(adapter, pack(row, prompt_for(row)))
            index = 0 if METHOD == "RawKD" else 2
            target = z.new_tensor(float(targets[str(row["id"])][index]))
            loss = F.binary_cross_entropy_with_logits(z, target)
            (loss / global_n).backward()
            total = total + loss.detach()
        # Ranks with no final local row still participate in the all-reduce.
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        average_gradients(params)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        local_stats = torch.stack([total, torch.tensor(float(len(local)), device=device)])
        dist.all_reduce(local_stats, op=dist.ReduceOp.SUM)
        if rank == 0:
            rec = {
                "step": global_start // (WORLD * per_rank) + 1,
                "method": METHOD,
                "seed": SEED,
                "loss_sum": float(local_stats[0]),
                "rows": int(local_stats[1]),
                "grad_norm": float(norm),
                "seconds": time.monotonic() - start,
            }
            with log_path.open("a") as handle:
                handle.write(json.dumps(rec) + "\n")
    dist.barrier()

    if rank == 0:
        adapter.save_pretrained(full, safe_serialization=True, save_embedding_layers=False)
        save_json(
            full / "summary.json",
            {
                "pair": PAIR,
                "method": METHOD,
                "seed": SEED,
                "target_index": 0 if METHOD == "RawKD" else 2,
                "target_definition": "sigmoid(z_raw/4)" if METHOD == "RawKD" else "sigmoid(z_saip_W50/4)",
                "rows": len(order),
                "world_size": WORLD,
                "batch_per_rank": per_rank,
                "seconds": time.monotonic() - start,
            },
        )
    dist.barrier()

    local_predictions = []
    adapter.eval()
    with torch.inference_mode():
        for row in dev[rank::WORLD]:
            z = float(score(adapter, pack(row, prompt_for(row))).cpu())
            local_predictions.append(
                {
                    "image_id": row["id"],
                    "label": int(row["label"]),
                    "logit_fp32": z,
                    "prob": float(1.0 / (1.0 + math.exp(-z))),
                }
            )
    (dev_out / f"{rank}.jsonl").write_text("\n".join(json.dumps(x) for x in local_predictions) + "\n")
    dist.barrier()
    if rank == 0:
        rows = []
        for r in range(WORLD):
            rows.extend(json.loads(x) for x in (dev_out / f"{r}.jsonl").read_text().splitlines() if x)
        rows.sort(key=lambda x: x["image_id"])
        (dev_out / "dev_predictions.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")
        save_json(dev_out / "metrics.json", metrics(rows))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

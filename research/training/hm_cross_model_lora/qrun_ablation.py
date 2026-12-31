#!/usr/bin/env python3
"""One-epoch paired HM/Qwen3.5-2B Raw-KD versus ungated SAIP training.

The teacher logits are read from ``cache_train``.  Both methods use the same
student initialization, row order, optimizer and distributed gradient path.
Only the cached target changes between RawKD and SAIP_W50.
"""
from __future__ import annotations
import json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/hm_cross_model_lora/Qwen35"
DATA = ROOT.parent / "datasets/hateful_memes"
sys.path.insert(0, str(ROOT / "training/hateful_memes"))
from qwen35.backend import load_model

rank = int(os.environ["LOCAL_RANK"])
world = int(os.environ.get("WORLD_SIZE", "7"))
if world != 7:
    raise SystemExit("Qwen35 paired ablation expects WORLD_SIZE=7")
device = torch.device("cuda", rank)
torch.cuda.set_device(device)
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(42)
random.seed(42)
dist.init_process_group("nccl", device_id=device)

method = os.environ.get("HM_QWEN35_ABLATION_METHOD", "RawKD")
seed = int(os.environ.get("HM_QWEN35_ABLATION_SEED", "41"))
max_rows = int(os.environ.get("HM_QWEN35_ABLATION_MAX_TRAIN", "0"))
batch_size = int(os.environ.get("HM_QWEN35_ABLATION_BATCH", "64"))
if method not in {"RawKD", "SAIP_W50"}:
    raise SystemExit(f"unknown method {method}")

phase0 = json.loads((R / "phase0.json").read_text())
student_info = phase0["Qwen3.5-2B"]
student_path = Path(student_info["path"])
processor = AutoProcessor.from_pretrained(
    student_path, local_files_only=True,
    size={"shortest_edge": 1024, "longest_edge": 448**2},
)
processor.tokenizer.padding_side = "left"
choices = [2665, 9175]  # No, Yes, pinned in phase0.json
prompts = json.loads((ROOT / "results/hm_direct_iv3_supplements/iv/time0.json").read_text())["prompts"]
prompt = prompts[0]
rows = json.loads((DATA / "train.json").read_text())
dev = json.loads((DATA / "dev_seen.json").read_text())
targets = {}
for p in sorted((R / "cache_train").glob("[0-6].jsonl")):
    for line in p.read_text().splitlines():
        x = json.loads(line)
        targets[str(x["id"])] = float(x["z_raw"] if method == "RawKD" else x["z_saip"])
if len(targets) != 8500:
    raise RuntimeError(f"expected 8500 cached teacher rows, got {len(targets)}")

def render():
    return processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )

rendered = render()
base_tokens = processor.tokenizer(rendered, add_special_tokens=False).input_ids
for word, tok in zip(("No", "Yes"), choices):
    full = processor.tokenizer(rendered + word, add_special_tokens=False).input_ids
    if full != base_tokens + [tok]:
        raise RuntimeError(f"non-canonical answer token for {word}")

def image(row):
    with Image.open(DATA / row["image"]) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((448, 448), Image.Resampling.BICUBIC)
        return rgb.copy()

def pack(batch):
    return processor(text=[rendered] * len(batch), images=[image(r) for r in batch],
                     padding=True, return_tensors="pt").to(device)

def score(model, batch):
    b = pack(batch)
    out = model.model(**b, use_cache=False, return_dict=True)
    with torch.autocast("cuda", enabled=False):
        # Current Qwen3.5 returns MultimodalCausalLMOutputWithPast. Reading the
        # selected logits keeps the same differentiable binary readout across
        # old and new Transformers model wrappers.
        z = out.logits[:, -1, choices].float().diff(dim=-1).flatten()
    if z.dtype != torch.float32 or not torch.isfinite(z).all():
        raise RuntimeError("invalid student readout")
    return z

def metrics(pred):
    y = np.asarray([x["label"] for x in pred], float)
    p = np.asarray([x["prob"] for x in pred], float)
    pos, neg = y == 1, y == 0
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), float); ranks[order] = np.arange(1, len(p)+1)
    auroc = float((ranks[pos].sum() - pos.sum()*(pos.sum()+1)/2)/(pos.sum()*neg.sum()))
    return {"n": len(pred), "brier": float(np.mean((p-y)**2)), "auroc": auroc,
            "positive": int(y.sum()), "unique_rate": float(len(np.unique(p))/len(p))}

def save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)

def main():
    model = load_model(student_path, device, torch.bfloat16).eval()
    adapter = get_peft_model(model, LoraConfig(
        r=64, lora_alpha=128, lora_dropout=.05,
        target_modules=student_info["targets"], bias="none"))
    params = [p for p in adapter.parameters() if p.requires_grad]
    if sum(p.numel() for p in params) != student_info["lora"]:
        raise RuntimeError("LoRA parameter count differs from phase0")
    for p in params:
        dist.broadcast(p.data, 0)
    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=.01)
    order = list(rows)
    random.Random(seed).shuffle(order)
    if max_rows:
        order = order[:max_rows]
    out = R / "multiseed_ablation" / f"{method}_{seed}"
    full = out / "full" / "epoch1"
    devout = out / "dev" / "1"
    full.mkdir(parents=True, exist_ok=True)
    start = time.monotonic(); updates = 0
    for begin in range(0, len(order), batch_size):
        global_batch = order[begin:begin+batch_size]
        local = global_batch[rank::world]
        if not local:
            continue
        opt.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for row in local:
            z = score(adapter, [row])[0]
            target = float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, targets[str(row["id"])] / 4.0)))))
            loss = F.binary_cross_entropy_with_logits(z, z.new_tensor(target)) / len(local)
            loss.backward()
            loss_sum = loss_sum + loss.detach()
        flat = torch.cat([p.grad.flatten() for p in params])
        dist.all_reduce(flat); flat /= world
        for p, g in zip(params, flat.split([p.numel() for p in params])):
            p.grad = g.view_as(p)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step(); updates += 1
        if rank == 0 and updates % 10 == 0:
            print(json.dumps({"update": updates, "loss": float(loss_sum), "norm": float(norm),
                              "seconds": time.monotonic()-start}), flush=True)
    dist.barrier()
    if rank == 0:
        adapter.save_pretrained(full, safe_serialization=True, save_embedding_layers=False)
        save(full / "summary.json", {"pair":"HM_Qwen35", "method":method, "seed":seed,
             "target_definition":f"sigmoid(z_{'raw' if method=='RawKD' else 'saip'}/4)",
             "rows":len(order), "updates":updates, "world_size":world,
             "batch_size":batch_size, "seconds":time.monotonic()-start})
    dist.barrier()
    local_pred = []
    adapter.eval()
    with torch.inference_mode():
        for row in dev[rank::world]:
            z = float(score(adapter, [row])[0].cpu())
            local_pred.append({"image_id":row["id"], "label":int(row["label"]),
                               "logit_fp32":z, "prob":float(1/(1+math.exp(-z)))})
    devout.mkdir(parents=True, exist_ok=True)
    (devout / f"{rank}.jsonl").write_text("\n".join(json.dumps(x) for x in local_pred) + "\n")
    dist.barrier()
    if rank == 0:
        pred = []
        for r in range(world):
            pred.extend(json.loads(x) for x in (devout/f"{r}.jsonl").read_text().splitlines() if x)
        pred.sort(key=lambda x: str(x["image_id"]))
        (devout / "dev_predictions.jsonl").write_text("\n".join(json.dumps(x) for x in pred) + "\n")
        save(devout / "metrics.json", metrics(pred))
    dist.barrier(); dist.destroy_process_group()

if __name__ == "__main__": main()

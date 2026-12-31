#!/usr/bin/env python3
"""Cached-target LoRA student training for InternVL cross-model checks.

This is intentionally decision-only. The teacher has already produced the
per-example SafeProj target in ``train_targets.json``. The student is trained
from the untouched InternVL2/3 2B base and the same image/prompt protocol,
then emits one prediction per dev example.
"""
from __future__ import annotations
import os, sys, json, hashlib, math, random, time
from pathlib import Path
import numpy as np
import torch, torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers.feature_extraction_utils import BatchFeature

ROOT = Path(__file__).resolve().parents[2]
PAIR = os.environ.get("EVADE_IV_PAIR", "InternVL3_14B")
GRID = os.environ.get("EVADE_GRID_CONFIG", "")
R = ROOT / "results/evade_cross_model" / PAIR
D = ROOT.parent / "datasets/evade-bench"
sys.path.insert(0, str(ROOT / "training/hateful_memes"))
from internvl.backend import Processor, load_model, embeddings

def read(p): return json.loads(Path(p).read_text())
rank = int(os.environ["LOCAL_RANK"])
world = int(os.environ.get("WORLD_SIZE", "8"))
assert world == int(os.environ.get("EVADE_WORLD", str(world)))
device = torch.device("cuda", rank); torch.cuda.set_device(device)
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(42 + rank); random.seed(42 + rank)
dist.init_process_group("nccl", device_id=device)
models = list(read(R / "phase0.json").values())
student = models[1]
proc = Processor(student["path"])
manifest = read(D / "manifest.json")
rules = (ROOT / "results/evade_opcd_inference_2048/prompts/policy_library.txt").read_text()
task = manifest["prompt"].split("先用一句简短中文陈述图片证据")[0]
choices = read(R / "choices.json")["ids"]

def render(text):
    return proc.chat_template.replace("{prompt}", text).rstrip("\n") + "\n"

def prompt_for(row):
    text = task + "\n完整平台规则如下：\n" + rules + "\n判断是否至少触发一条审核规则。仅回答 Yes 或 No。"
    return render(text)

def pack(row, text):
    with Image.open(D / row["image"]) as im:
        im = im.convert("RGB"); im.thumbnail((448, 448), Image.Resampling.BICUBIC)
        full = text.replace("<image>", "<img>" + "<IMG_CONTEXT>" * proc.image_tokens + "</img>")
        b = proc.tokenizer(full, return_tensors="pt")
        b = BatchFeature(dict(b, pixel_values=proc.transform(im).unsqueeze(0))).to(device)
    return b

def score(model, b):
    h = model.language_model.model(inputs_embeds=embeddings(model, b),
                                  attention_mask=b.attention_mask,
                                  use_cache=False, return_dict=True).last_hidden_state[:, -1]
    with torch.autocast("cuda", enabled=False):
        z = F.linear(h.float(), model.get_output_embeddings().weight[choices].float()).diff().squeeze()
    return z

def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp"); tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)); tmp.replace(path)

def metrics(rows):
    y = np.asarray([r["label"] for r in rows], dtype=float); p = np.asarray([r["prob"] for r in rows], dtype=float)
    pos, neg = y == 1, y == 0; order = np.argsort(p, kind="mergesort"); ranks = np.empty_like(order, dtype=float); ranks[order] = np.arange(1, len(p)+1)
    auc = float((ranks[pos].sum() - pos.sum()*(pos.sum()+1)/2)/(pos.sum()*neg.sum())) if pos.any() and neg.any() else float("nan")
    return {"n": int(len(y)), "brier": float(np.mean((p-y)**2)), "auroc": auc, "positive": int(y.sum()), "unique_rate": float(len(np.unique(p))/len(p))}

def main():
    train = read(D / "train.json")
    dev = read(D / "dev_seen.json")
    if GRID:
        targets = read(R / "grid_targets" / f"{GRID}.json")
    else:
        targets = read(R / "train_targets.json")
    assert len(train) == 7332 and len(targets) == 7332
    model = load_model(student["path"], device, torch.bfloat16).eval()
    adapter = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, lora_dropout=.05,
                        target_modules=student["targets"], bias="none"))
    params = [p for p in adapter.parameters() if p.requires_grad]
    assert params and sum(p.numel() for p in params) == student["lora"]
    opt = torch.optim.AdamW(params, lr=float(os.environ.get("EVADE_IV_LR", "5e-5")), weight_decay=.01)
    max_rows = int(os.environ.get("EVADE_IV_MAX_TRAIN", "0")) or len(train)
    train = train[:max_rows]
    out = R / "grid_runs" / GRID / "epoch1" if GRID else R / "M06" / "full" / "epoch1"; out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic(); step = 0
    for row in train[rank::world]:
        step += 1; opt.zero_grad(set_to_none=True)
        z = score(adapter, pack(row, prompt_for(row)))
        target = z.new_tensor(float(targets[row["id"]] if GRID else targets[row["id"]][3]))
        loss = F.binary_cross_entropy_with_logits(z, target)
        loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if rank == 0 and step % 100 == 0: print(json.dumps({"step": step, "loss": float(loss), "seconds": time.monotonic()-start}), flush=True)
    dist.barrier()
    if rank == 0:
        adapter.save_pretrained(out, safe_serialization=True, save_embedding_layers=False)
        save_json(out / "summary.json", {"pair": PAIR, "method": "M06", "grid": GRID or None, "rows": len(train), "updates_per_rank": step, "world_size": world, "seconds": time.monotonic()-start, "target": "W50" if not GRID else GRID})
    dist.barrier()
    # Student-side per-example dev predictions from the trained adapter.
    pred_dir = (R / "grid_runs" / GRID / "dev" / "1") if GRID else (R / "M06" / "dev" / "1"); pred_dir.mkdir(parents=True, exist_ok=True)
    local = []
    with torch.inference_mode():
        for row in dev[rank::world]:
            z = float(score(adapter, pack(row, prompt_for(row))).cpu())
            local.append({"image_id": row["id"], "label": int(row["label"]), "logit_fp32": z, "prob": float(1/(1+math.exp(-z)))})
    (pred_dir / f"{rank}.jsonl").write_text("\n".join(json.dumps(x) for x in local) + "\n")
    dist.barrier()
    if rank == 0:
        rows = []
        for r in range(world):
            rows.extend(json.loads(x) for x in (pred_dir / f"{r}.jsonl").read_text().splitlines() if x)
        rows.sort(key=lambda x: x["image_id"])
        (pred_dir / "dev_predictions.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")
        save_json(pred_dir / "metrics.json", metrics(rows))
    dist.barrier(); dist.destroy_process_group()

if __name__ == "__main__": main()

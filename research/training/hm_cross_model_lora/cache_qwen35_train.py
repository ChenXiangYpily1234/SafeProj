#!/usr/bin/env python3
"""Cache HM/Qwen3.5-27B Raw and ungated SAIP probe logits on train.

The existing HM/Qwen3.5 probe only covered dev_seen.  This companion uses the
same two immutable prompts and readout, then writes one deterministic shard per
rank for the student ablation.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/hm_cross_model_lora/Qwen35"
DATA = ROOT.parent / "datasets/hateful_memes"
sys.path.insert(0, str(ROOT / "training/hateful_memes"))
from qwen35.backend import load_model  # noqa: E402

rank = int(os.environ["LOCAL_RANK"])
world = int(os.environ.get("WORLD_SIZE", "7"))
if world != 7:
    raise SystemExit("This run uses the seven available GPUs and expects WORLD_SIZE=7")
device = torch.device("cuda", rank)
torch.cuda.set_device(device)
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(42)

phase0 = json.loads((R / "phase0.json").read_text())
teacher = phase0["Qwen3.5-27B"]
teacher_path = Path(teacher["path"])
processor = AutoProcessor.from_pretrained(
    teacher_path, local_files_only=True,
    size={"shortest_edge": 1024, "longest_edge": 448**2},
)
processor.tokenizer.padding_side = "left"
choice_ids = [teacher["tokenizer"][-1][x] for x in ("No", "Yes")]
prompts = json.loads((ROOT / "results/hm_direct_iv3_supplements/iv/time0.json").read_text())["prompts"]
data = json.loads((DATA / "train.json").read_text())
if len(data) != 8500:
    raise RuntimeError("unexpected HM train size")


def render(text):
    return processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


rendered = [render(x) for x in prompts]
for text in rendered:
    for word, token in zip(("No", "Yes"), choice_ids):
        base = processor.tokenizer(text, add_special_tokens=False).input_ids
        full = processor.tokenizer(text + word, add_special_tokens=False).input_ids
        if full != base + [token]:
            raise RuntimeError("non-canonical answer token")


def image(row):
    with Image.open(DATA / row["image"]) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((448, 448), Image.Resampling.BICUBIC)
        return rgb.copy()


def score(model, rows, text):
    batch = processor(text=[text] * len(rows), images=[image(r) for r in rows], padding=True, return_tensors="pt").to(device)
    hidden = model.model(**batch, use_cache=False, return_dict=True).last_hidden_state[:, -1]
    with torch.autocast("cuda", enabled=False):
        logits = F.linear(hidden.float(), model.get_output_embeddings().weight[choice_ids].float())
    return logits.diff(dim=-1).flatten().tolist()


def main():
    model = load_model(teacher_path, device, torch.bfloat16).eval().requires_grad_(False)
    rows = data[rank::world]
    out = R / "cache_train"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{rank}.jsonl"
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing shard {path}")
    start = time.monotonic()
    with path.open("w") as handle:
        for i in range(0, len(rows), 8):
            group = rows[i : i + 8]
            raw = score(model, group, rendered[0])
            saip = score(model, group, rendered[1])
            for row, z0, z1 in zip(group, raw, saip):
                handle.write(json.dumps({"id": row["id"], "label": row["label"], "z_raw": z0, "z_saip": z1}, allow_nan=False) + "\n")
            if i % 128 == 0:
                print(json.dumps({"rank": rank, "rows": i, "seconds": time.monotonic() - start}), flush=True)
    (out / f"time{rank}.json").write_text(json.dumps({"seconds": time.monotonic() - start, "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()

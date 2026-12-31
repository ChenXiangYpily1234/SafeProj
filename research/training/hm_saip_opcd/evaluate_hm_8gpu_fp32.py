"""Locked deterministic 8-GPU HM evaluator (dev_seen only).

All Yes/No probabilities use direct FP32 selected-row readout.  The LM head is
also patched to FP32 for greedy evidence generation.  The CLI has no Test
split option by design.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
from peft import PeftModel
from metrics import binary_metrics

from protocol import (BASE_PROMPT, DATA, OUT, OVERALL_PROMPT, STUDENT,
                      evidence_prompt, generate_evidence, EVIDENCE_LIMIT,
                      TEACHER, choice_ids, encode_images, load_model, load_processor,
                      open_image, render, rows, score_next, sha256)


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


@torch.inference_mode()
def evaluate(args):
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    if world != 8:
        raise RuntimeError(f"Locked evaluator requires exactly 8 GPUs; got {world}")
    torch.cuda.set_device(local)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)
    model_path = TEACHER if args.model == "teacher" else STUDENT
    model = load_model(model_path, torch.device("cuda", local)).eval().requires_grad_(False)
    if args.adapter:
        if args.model != "student":
            raise ValueError("Adapters can only be evaluated on the 2B Student")
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False).eval().requires_grad_(False)
    if not getattr(model.get_output_embeddings(), "_hm_fp32_forward", False):
        raise RuntimeError("FP32 output-head hook is missing")
    proc = load_processor(model_path)
    choices = choice_ids(proc)
    dev = rows("dev_seen")
    if args.smoke:
        if args.model != "student" or args.adapter:
            raise ValueError("Zero-shot smoke only")
        rng = random.Random(42)
        dev = [r for label in (0, 1) for r in rng.sample([v for v in dev if v["label"]==label], 25)]
    local_rows = dev[rank::world]
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    shard = folder / f"predictions-rank{rank:02d}.jsonl"
    if shard.exists():
        shard.unlink()
    results = []
    batch_size = 12
    for offset in range(0, len(local_rows), batch_size):
        group = local_rows[offset:offset + batch_size]
        images = [open_image(row) for row in group]
        if args.model == "teacher":
            texts, truncations = [""]*len(group), [False]*len(group)
            score_texts = [render(proc, OVERALL_PROMPT)]*len(group)
        else:
            batch = encode_images(proc, [render(proc, evidence_prompt())]*len(group),
                                  images, torch.device("cuda", local))
            trail = generate_evidence(model, proc, batch)
            texts = [v[1] for v in trail]
            truncations = [v[2] for v in trail]
            score_texts = [render(proc, BASE_PROMPT, evidence=text) for text in texts]
        score_batch = encode_images(proc, score_texts, images, torch.device("cuda", local))
        margins = score_next(model, score_batch, choices).float().cpu().tolist()
        for row, text, truncated, z in zip(group, texts, truncations, margins, strict=True):
            record = {
                "image_id": row["id"], "label": int(row["label"]),
                "prob": sigmoid(float(z)), "logit_fp32": float(z),
                "evidence_text": text, "is_truncated": bool(truncated),
                "empty_evidence": not bool(text.strip()), "decision_readout_dtype": "float32",
            }
            results.append(record)
    with shard.open("w") as stream:
        for record in results:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    dist.init_process_group("nccl")
    dist.barrier()
    if rank == 0:
        by_id = {}
        for r in range(world):
            part = folder / f"predictions-rank{r:02d}.jsonl"
            for line in part.read_text().splitlines():
                record = json.loads(line)
                if record["image_id"] in by_id:
                    raise RuntimeError(f"Duplicate Dev ID: {record['image_id']}")
                by_id[record["image_id"]] = record
        expected = [row["id"] for row in dev]
        if set(by_id) != set(expected):
            raise RuntimeError(f"Missing/extra Dev IDs: missing={len(set(expected)-set(by_id))}, extra={len(set(by_id)-set(expected))}")
        ordered = [by_id[key] for key in expected]
        prediction_path = folder / "dev_predictions.jsonl"
        with prediction_path.open("w") as stream:
            for record in ordered:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        logits = np.asarray([r["logit_fp32"] for r in ordered], dtype=np.float64)
        probs = np.asarray([r["prob"] for r in ordered], dtype=np.float64)
        labels = [r["label"] for r in ordered]
        unique_ratio = float(len(np.unique(logits)) / len(logits))
        quarter_grid = float(np.mean(np.abs(logits * 4 - np.round(logits * 4)) < 1e-7))
        report = {
            "model": args.model, "adapter": str(args.adapter) if args.adapter else None,
            "with_rules": args.model == "teacher", "split": "dev_seen", "smoke": bool(args.smoke),
            "count": len(ordered), "seed": 42, "padding": "left", "batch_size": batch_size,
            "evidence_tokens": EVIDENCE_LIMIT, "use_evidence": args.model == "student",
            "protocol_sha256": sha256(Path(__file__).with_name("protocol.py")), "dev_split_sha256": sha256(DATA / "dev_seen.json"),
            "metrics": binary_metrics(labels, probs), "unique_logits": int(len(np.unique(logits))),
            "unique_logit_ratio": unique_ratio, "quarter_grid_fraction": quarter_grid,
            "evidence_truncation_rate": float(np.mean([r["is_truncated"] for r in ordered])),
            "empty_evidence_rate": float(np.mean([r["empty_evidence"] for r in ordered])),
            "fp32_output_head": True, "fp32_yes_no_readout": True,
            "test_access": False, "evaluator_sha256": sha256(Path(__file__).resolve()),
        }
        if args.model == "teacher":
            report["empty_evidence_rate"] = report["evidence_truncation_rate"] = None
        report["fp32_gate_passed"] = unique_ratio >= 0.90 and quarter_grid < 0.01
        (folder / "dev_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        if not report["fp32_gate_passed"]:
            raise RuntimeError("FP32 uniqueness or grid gate failed")
    dist.barrier()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=("teacher", "student"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Evaluate 25 per class on dev_seen")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()

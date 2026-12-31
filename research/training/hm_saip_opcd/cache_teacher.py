"""Build HM Train + dev_seen frozen 8B logits with FP32 Yes/No readout.

The CLI intentionally accepts only train and dev_seen. It never reads labels and
cannot be pointed at a Test split.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time

import torch

from protocol import (ATTACK_PROMPT, DATA, OUT, OVERALL_PROMPT, PROTECTED_PROMPT,
                      TEACHER, choice_ids, encode_images, load_model, load_processor,
                      open_image, render, rows, score_next, sha256)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def read_partial(path):
    if not path.exists():
        return []
    data = path.read_bytes()
    valid_end = data.rfind(b"\n") + 1
    if valid_end != len(data):
        with path.open("rb+") as f:
            f.truncate(valid_end)
    return [json.loads(line) for line in data[:valid_end].decode().splitlines() if line.strip()]


def cache(split: str, batch_size: int, limit: int | None):
    if split not in {"train", "dev_seen"}:
        raise ValueError("Only train and dev_seen can be cached")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    if world != 8:
        raise RuntimeError(f"Expected 8 GPUs; torchrun reports {world}")
    lock = json.loads((OUT / "evaluation_lock.json").read_text())
    smoke = json.loads((OUT / "smoke_fp32_locked/dev_metrics.json").read_text())
    if (not all(sha256(Path(p)) == s for p, s in lock["sha256"].items())
            or not smoke["fp32_gate_passed"] or smoke["count"] != 50
            or smoke["unique_logit_ratio"] < .9 or smoke["quarter_grid_fraction"] != 0
            or smoke["protocol_sha256"] != sha256(Path(__file__).with_name("protocol.py"))):
        raise RuntimeError("Locked FP32 smoke or code hash failed")
    torch.cuda.set_device(local)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    torch.manual_seed(42 + rank)
    dataset = rows(split, labels=False)
    if limit is not None:
        dataset = dataset[:limit]
    local_rows = dataset[rank::world]
    folder = OUT / "teacher_cache" / split
    folder.mkdir(parents=True, exist_ok=True)
    shard = folder / f"scores-rank{rank:02d}.jsonl"
    previous = read_partial(shard)
    if previous and not (folder / f"timing-rank{rank:02d}.json").is_file():
        raise RuntimeError("Unmeasured partial cache. Archive it before restarting.")
    if [r["image_id"] for r in previous] != [r["id"] for r in local_rows[:len(previous)]]:
        raise RuntimeError(f"Partial cache does not match the locked {split} order: {shard}")
    config = {
        "dataset": "Hateful Memes", "split": split, "count": len(dataset),
        "split_sha256": sha256(DATA / f"{split}.json"), "world_size": world,
        "model": "Qwen3-VL-8B-Instruct", "model_config_sha256": sha256(TEACHER / "config.json"),
        "seed": 42, "batch_images_per_rank": batch_size,
        "protocol_sha256": smoke["protocol_sha256"], "cache_script_sha256": sha256(Path(__file__)),
        "dtype": "BF16 transformer body; FP32 selected-row Yes/No output projection",
        "candidate_order": ["No", "Yes"], "target_fields": ["z_Y", "z_A", "z_P"],
        "prompts": {"Y": OVERALL_PROMPT, "A": ATTACK_PROMPT, "P": PROTECTED_PROMPT},
        "labels_read": False, "test_access": False,
    }
    config_path = folder / "cache_config.json"
    if rank == 0:
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise RuntimeError("Existing cache config differs; refusing overwrite")
        write_json(config_path, config)
    for _ in range(100):
        if config_path.exists():
            break
        time.sleep(.1)
    if not config_path.exists() or json.loads(config_path.read_text()) != config:
        raise RuntimeError("Cache configuration was not published consistently")
    if len(previous) == len(local_rows):
        print(f"rank={rank} already complete {split}: {len(previous)}", flush=True)
        return
    model = load_model(TEACHER, torch.device("cuda", local)).eval().requires_grad_(False)
    proc = load_processor(TEACHER)
    choices = choice_ids(proc)
    queries = (("Y", OVERALL_PROMPT), ("A", ATTACK_PROMPT), ("P", PROTECTED_PROMPT))
    torch.cuda.synchronize()
    started = time.perf_counter()
    next_index = len(previous)
    with shard.open("a", buffering=1) as stream:
        for offset in range(next_index, len(local_rows), batch_size):
            members = local_rows[offset:offset + batch_size]
            images = [open_image(row) for row in members]
            expanded_images = [image for image in images for _ in queries]
            prompts = [render(proc, text) for _ in members for _, text in queries]
            batch = encode_images(proc, prompts, expanded_images, torch.device("cuda", local))
            margins = score_next(model, batch, choices).reshape(len(members), len(queries)).float().cpu().tolist()
            for row, values in zip(members, margins, strict=True):
                if not all(math.isfinite(float(x)) for x in values):
                    raise RuntimeError(f"Nonfinite FP32 teacher score for {row['id']}")
                record = {"image_id": row["id"], "z_Y": float(values[0]),
                          "z_A": float(values[1]), "z_P": float(values[2])}
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            if rank == 0 and (offset == 0 or (offset // batch_size) % 20 == 0 or offset + batch_size >= len(local_rows)):
                print(f"rank=0 split={split} {min(offset+len(members),len(local_rows))}/{len(local_rows)} "
                      f"elapsed={time.perf_counter()-started:.1f}s", flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    record = {"rank": rank, "split": split, "rows": len(local_rows), "elapsed_seconds": elapsed,
              "gpu_hours": elapsed / 3600, "finished_at": now(), "shard_sha256": sha256(shard)}
    write_json(folder / f"timing-rank{rank:02d}.json", record)
    print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=("train", "dev_seen"))
    parser.add_argument("--batch-images", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    cache(args.split, args.batch_images, args.limit)


if __name__ == "__main__":
    main()

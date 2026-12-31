"""Locked eight-rank FP32 EVADE Dev evaluation."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
from peft import PeftModel
from scipy.special import expit

import hashlib
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/evade_8row_test2000_seed42'
DATA=ROOT.parent/'datasets/evade-bench'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def save(p,d):p.write_text(json.dumps(d,allow_nan=False,indent=2))

sys.path.insert(0, str(ROOT / "training/evade_rd_opcd"))
from rd_scoring import Protocol, binary_head, base, answer_hidden
from protocol import AUDIT


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--teacher", action="store_true")
    args = parser.parse_args()
    rank, world, local = (int(os.environ[key]) for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    assert world == 8
    locked = load(OUT / "evaluator_lock.json")
    assert all(digest(Path(path)) == value for path, value in locked["sha256"].items())
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    args.split="dev"
    split="dev_seen"
    manifest = load(DATA / "manifest.json")
    spec = manifest["splits"][split]
    path = DATA / f"{split}.json"
    assert digest(path) == spec["sha256"]
    rows = load(path)
    assert len(rows) == len({r["id"] for r in rows}) == spec["count"]
    if args.smoke: rows=rows[:50]
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / f"{args.split}_predictions.jsonl"
    if result_path.exists():
        raise RuntimeError(f"Already evaluated: {result_path}")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.cuda.set_device(local)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    dist.init_process_group("nccl")
    try:
        protocol = Protocol()
        protocol.device = torch.device("cuda", local)
        assert protocol.tokenizer.padding_side == locked["padding_side"]
        model = protocol.model("8B" if args.teacher else "2B")
        if args.adapter:
            assert not args.teacher
            model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False).eval()
            assert model.active_adapters == ["default"]
        assert not any(p.requires_grad for p in model.parameters())
        limit = load(AUDIT / "frozen_training_config.json")["evidence_limit"]
        subset = rows[rank::world]
        shard = folder / f"{args.split}_rank{rank}.jsonl"
        if not shard.exists():
            tmp = shard.with_suffix(".tmp")
            started = time.perf_counter()
            with tmp.open("w") as stream:
                for offset in range(0, len(subset), locked["batch_size"]):
                    batch = subset[offset:offset+locked["batch_size"]]
                    images = [protocol.image(r) for r in batch]
                    if args.teacher:
                        evidence = [(None, "", False)] * len(batch)
                    else:
                        evidence = protocol.generate(model, protocol.evidence_batch(images), limit=limit)
                    texts = [protocol.answer_text(text, args.teacher) for _, text, _ in evidence]
                    for text in texts:
                        protocol.verify_tokens(text)
                    h=answer_hidden(model,protocol.encode(images,texts))
                    pair=binary_head(base(model).get_output_embeddings(),h,protocol.choices)
                    assert pair.dtype==torch.float32 and torch.isfinite(pair).all()
                    logits=pair.diff(dim=-1).flatten().tolist()
                    for row, (_, text, truncated), z in zip(batch, evidence, logits, strict=True):
                        stream.write(json.dumps(dict(image_id=row["id"], label=row["label"], prob=float(expit(z)),
                                                     logit=z, evidence_text=text, is_truncated=truncated),
                                                ensure_ascii=False, allow_nan=False) + "\n")
            torch.cuda.synchronize()
            save(shard.with_suffix(".timing.json"), {"seconds": time.perf_counter() - started})
            tmp.replace(shard)
        dist.barrier()
        if rank == 0:
            indexed = {}
            seconds = []
            for i in range(world):
                source = folder / f"{args.split}_rank{i}.jsonl"
                records = list(map(json.loads, source.read_text().splitlines()))
                assert [(r["image_id"], r["label"]) for r in records] == [(r["id"], r["label"]) for r in rows[i::world]]
                indexed.update({r["image_id"]: r for r in records})
                seconds.append(load(source.with_suffix(".timing.json"))["seconds"])
            assert len(indexed) == len(rows)
            temp = result_path.with_suffix(".tmp")
            temp.write_text("".join(json.dumps(indexed[r["id"]], ensure_ascii=False, allow_nan=False) + "\n" for r in rows))
            save(folder / f"{args.split}_evaluation.json",
                dict(count=len(rows), split_sha256=spec["sha256"], gpu_count=8, gpu_hours=sum(seconds)/3600,
                     evaluator_sha256=digest(__file__),readout="fp32",choices=list(protocol.choices)))
            temp.replace(result_path)
            z=[x["logit"] for x in indexed.values()]
            if args.smoke:
                assert len(set(z))>=.99*len(z) and not any(v*4==round(v*4) for v in z)
                assert all(x["evidence_text"].strip() for x in indexed.values())
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

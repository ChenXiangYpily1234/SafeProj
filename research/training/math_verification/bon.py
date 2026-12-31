"""Generate one shared MATH-500 pool and independently rank it with each verifier."""
import argparse
import json
import os
from pathlib import Path

import torch

from formal import encode, evaluate, model_and_tokenizer
from stage0 import chunks, read_rows


@torch.inference_mode()
def generate(model, tokenizer, rows, max_tokens):
    for batch in chunks(rows, 2):
        texts = [tokenizer.apply_chat_template([{"role": "user", "content":
                  "Solve the problem step by step and put your final answer in \\boxed{}.\n\n" + r["problem"]}],
                  tokenize=False, add_generation_prompt=True) for r in batch]
        inputs = encode(tokenizer, texts)
        output = model.generate(**inputs, max_new_tokens=max_tokens, num_return_sequences=8,
                                do_sample=True, temperature=.7, top_p=.95, top_k=0)
        candidates = tokenizer.batch_decode(output[:, inputs.input_ids.size(1):], skip_special_tokens=True)
        for j, row in enumerate(batch):
            yield dict(id=row["id"], candidates=candidates[j*8:(j+1)*8])


def main(args):
    rows = [{**row, "id": str(i)} for i, row in enumerate(read_rows(args.data))]
    if args.limit is not None:
        rows = rows[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "grade":
        from math_verify import LatexExtractionConfig, parse, verify
        pool = {r["id"]: r["candidates"] for p in args.pool.glob("pool-*.jsonl") for r in read_rows(p)}
        verifiers = {name: {r["id"]: r["logit"] for p in (args.out / name).glob("scores-*.jsonl") for r in read_rows(p)}
                     for name in args.verifiers}
        assert set(pool) == {r["id"] for r in rows} and all(len(xs) == 8 for xs in pool.values())
        assert all(set(data) == {f"{i}:{j}" for i in pool for j in range(8)} for data in verifiers.values())
        counts = dict(first_sample=0, oracle_at_8=0)
        counts.update({m.replace("-", "_") + "_bon_at_8": 0 for m in verifiers})
        for row in rows:
            i = row["id"]
            gold = parse(r"\boxed{" + row["answer"] + "}", extraction_config=[LatexExtractionConfig()])
            correct = [bool(gold and verify(gold, parse(text, extraction_config=[LatexExtractionConfig(boxed_match_priority=0)])))
                       for text in pool[i]]
            counts["first_sample"] += correct[0]
            counts["oracle_at_8"] += any(correct)
            for method, data in verifiers.items():
                selected = max(range(8), key=lambda j: data[f"{i}:{j}"])
                counts[method.replace("-", "_") + "_bon_at_8"] += correct[selected]
        (args.out / "metrics.json").write_text(json.dumps({k: {"n": len(rows), "correct": v, "accuracy": v/len(rows)}
                                                           for k, v in counts.items()}, indent=2) + "\n")
        return
    rank, world = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    torch.manual_seed(42 + rank)
    model, tokenizer = model_and_tokenizer(args.model)
    shard = rows[rank::world]
    if args.action == "generate":
        records, prefix = generate(model, tokenizer, shard, args.max_tokens), "pool"
    else:
        pool = {r["id"]: r["candidates"] for p in args.pool.glob("pool-*.jsonl") for r in read_rows(p)}
        pairs = [dict(id=f'{r["id"]}:{j}', problem=r["problem"],
                      steps=[s for s in text.split("\n\n") if s.strip()] or ["[empty solution]"])
                 for r in shard for j, text in enumerate(pool[r["id"]])]
        records, prefix = evaluate(model, tokenizer, pairs, batch_size=8), "scores"
    path = args.out / f"{prefix}-{rank:02d}.jsonl"
    temp = path.with_suffix(".tmp")
    with temp.open("w") as out:
        for i, r in enumerate(records, 1):
            out.write(json.dumps(r) + "\n")
            if i % 10 == 0:
                out.flush()
                print(rank, i, flush=True)
    temp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("generate", "score", "grade"))
    for arg in ("data", "out", "pool", "model"):
        p.add_argument(f"--{arg}", type=Path)
    p.add_argument("--verifiers", nargs="+", default=("base-2b", "rc-opd-and"))
    p.add_argument("--limit", type=int)
    p.add_argument("--max-tokens", type=int, default=1024)
    main(p.parse_args())

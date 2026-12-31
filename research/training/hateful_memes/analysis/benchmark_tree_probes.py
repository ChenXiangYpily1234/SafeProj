"""Compare native and shared-prefix EVADE probe scoring with frozen Qwen3-VL."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from common import TEACHER, encode, load_rows, model_for, processor_for, setup
from prepare import write_json
from rule_consistency.decision import choice_logits, choice_token_ids


from rule_consistency.tree_probes import tree_score


@torch.inference_mode()
def main(args):
    rank, world, device = setup(42)
    rows = load_rows(args.data, "dev_seen")[:args.limit][rank::world]
    proc = processor_for(TEACHER)
    model = model_for(TEACHER, device, dtype=getattr(torch, args.dtype)).eval()
    prompts = list(json.loads((args.data / "probes.json").read_text()).values())
    choices = choice_token_ids(proc)
    results = []
    for idx, row in enumerate(rows):
        def native():
            logits, tokens = [], []
            for prompt in prompts:
                batch = encode(proc, args.data, [{**row, "prompt": prompt}], device, ["<answer>\n"])
                logits.append(choice_logits(model, batch, choices)[0])
                tokens.append(batch.input_ids[0].tolist())
            return torch.stack(logits), tokens

        def measured(fn):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            val = fn()
            torch.cuda.synchronize(device)
            return val, perf_counter() - start, torch.cuda.max_memory_allocated(device)

        tree = lambda: tree_score(model, proc, args.data, row, prompts, choices, device)
        # Warm up both paths on the same first image, then alternate measurement order.
        if idx == 0:
            native()
            tree()
        if idx % 2:
            (packed, branches, total, prefix), tree_s, tree_peak = measured(tree)
            (ref, tokens), native_s, native_peak = measured(native)
        else:
            (ref, tokens), native_s, native_peak = measured(native)
            (packed, branches, total, prefix), tree_s, tree_peak = measured(tree)
        assert tokens == branches, row["id"]
        p, q = ref.softmax(-1)[:, 1], packed.softmax(-1)[:, 1]
        results.append(dict(id=row["id"], native_s=native_s, tree_s=tree_s,
                            native_peak_bytes=native_peak, tree_peak_bytes=tree_peak,
                            max_yes_error=float((p-q).abs().max()),
                            max_logit_error=float((ref-packed).abs().max()),
                            rule_decision_flips=int(((p>.5)!=(q>.5)).sum()),
                            max_proxy_error=abs(float(p.max())-float(q.max())),
                            native_tokens=sum(map(len,tokens)), tree_tokens=total, prefix_tokens=prefix))
        write_json(args.out / f"rank-{rank:02d}.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    main(args)

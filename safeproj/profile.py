"""Offline timing and drift checks for Tables 7–8. No measurements are bundled."""

from time import perf_counter

import numpy as np
import torch

from . import prompts
from .data import read_rows, write_json
from .model import Verifier, encode, open_image


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(device, fn):
    synchronize(device)
    start = perf_counter()
    result = fn()
    synchronize(device)
    return result, perf_counter() - start


def branch_inputs(v, row, root, policy):
    if v.task == "math":
        base = (
            prompts.math_user(row, 1)
            .split("Check whether Step")[0]
            .split("Check whether the final Step")[0]
        )
        question = "Is Step 1 mathematically valid given the problem and preceding steps?"
        prefix = v.math_prefix(prompts.MATH_RULES + "\n" + base + question + " Answer Yes or No.")
        return [
            v.text_batch([prefix + encode(v.tokenizer, f" Branch {i:02d}. Answer Yes or No.")])
            for i in range(25)
        ]
    if v.task != "evade":
        raise ValueError("The 25-way profiling tasks are math and EVADE")
    image = open_image(root / row["image"])
    return [v.vision_batch([image], v.probe_messages(j, policy)) for j in range(25)]


def common_prefix(v, batches):
    branches = [b["input_ids"][0].tolist() for b in batches]
    shared = min(map(len, branches)) - 1
    for i, col in enumerate(zip(*branches, strict=False)):
        if len(set(col)) > 1:
            shared = min(shared, i)
            break
    if shared < 1:
        raise ValueError("The queries have no shared prefix")
    positions = []
    for b in batches:
        ids = b["input_ids"]
        if v.task == "math":
            positions.append(torch.arange(ids.shape[1], device=v.device)[None, :])
        else:
            if (ids[:, shared:] == v.base.config.image_token_id).any():
                raise ValueError("Shared prefix must include the complete image")
            p, _ = v.base.model.get_rope_index(
                ids, image_grid_thw=b["image_grid_thw"], attention_mask=b["attention_mask"]
            )
            positions.append(p)
    if not all(torch.equal(x[..., :shared], positions[0][..., :shared]) for x in positions):
        raise ValueError("Positions do not match on the shared prefix")
    return shared, positions


def packed_prefix(v, batches, shared, positions):
    """One native prefill and causally isolated suffixes, retaining native rotary positions."""
    first = batches[0]
    model = v.base.model
    ctx = dict(
        input_ids=first["input_ids"][:, :shared],
        attention_mask=first["attention_mask"][:, :shared],
        position_ids=positions[0][..., :shared],
        use_cache=True,
    )
    for key in ("pixel_values", "image_grid_thw"):
        if key in first:
            ctx[key] = first[key]
    kv = model(**ctx).past_key_values
    suffixes = [b["input_ids"][:, shared:] for b in batches]
    ids = torch.cat(suffixes, dim=1)
    n = ids.size(1)
    width = shared + n
    mask = torch.full((n, (width + 7) // 8 * 8), -torch.inf, dtype=v.base.dtype, device=v.device)[
        :, :width
    ]
    mask[:, :shared] = 0
    indices = []
    start = 0
    for branch in suffixes:
        end = start + branch.size(1)
        mask[start:end, shared + start : shared + end].triu_(diagonal=1)
        indices.append(end - 1)
        start = end
    h = model(
        input_ids=ids,
        attention_mask=mask[None, None],
        position_ids=torch.cat([x[..., shared:] for x in positions], -1),
        cache_position=torch.arange(shared, width, device=v.device),
        past_key_values=kv,
        use_cache=True,
    ).last_hidden_state
    return v.readout(h[0, indices])


def profile_prefix(v, row, root, policy, repair):
    batches = branch_inputs(v, row, root, policy)
    shared, positions = common_prefix(v, batches)

    def independent():
        return torch.cat([v.margin(b) for b in batches])

    serial, t1 = timed(v.device, independent)

    def reuse():
        result = packed_prefix(v, batches, shared, positions)
        if not repair:
            return result, result
        reference = independent()
        return result, torch.where(reference == result, result, reference)

    (cached, final), t2 = timed(v.device, reuse)
    tokens = sum(b["input_ids"].size(1) for b in batches)
    return dict(
        serial_s=t1,
        cached_s=t2,
        prefix_hit=len(batches) * shared / tokens,
        max_logit_drift=(serial - cached).abs().max().item(),
        max_probability_drift=(serial.sigmoid() - cached.sigmoid()).abs().max().item(),
        repaired=int((serial != cached).sum()) if repair else 0,
        final_drift=(serial - final).abs().max().item(),
    )


@torch.inference_mode()
def profile(args):
    rows = read_rows(args.input)
    if args.samples < 1 or args.warmup < 0 or any(x < 1 for x in args.budget):
        raise ValueError("Invalid timing settings")
    v = Verifier(args.task, args.model, args.device, args.adapter, internvl=args.internvl)
    if args.adapter:
        if args.kind != "latency":
            raise ValueError("Only deployment latency accepts adapters")
        v.adapter_model = v.adapter_model.merge_and_unload()
        v.model.eval()
    policy = prompts.evade_policy(args.rules.read_text(encoding="utf-8")) if args.rules else None
    root = args.input.parent
    samples = min(len(rows), args.samples)
    details = []
    for i in range(-args.warmup, samples):
        row = rows[i % len(rows)]
        if i == 0 and v.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(v.device)
        if args.kind == "latency":
            batch = v.student_inputs([row], root)
            _, duration = timed(v.device, lambda b=batch: v.margin(b))
            result = dict(ms=1000 * duration)
        elif args.kind == "cache":
            _, duration = timed(
                v.device, lambda r=row: v.probe(r, root, policy, args.budget, args.verdict_only)
            )
            result = dict(ms=1000 * duration)
        else:
            result = profile_prefix(v, row, root, policy, args.repair)
        if i >= 0:
            details.append(result)
    out = dict(
        kind=args.kind,
        task=args.task,
        device=str(v.device),
        samples=samples,
        warmup=args.warmup,
        peak_gb=torch.cuda.max_memory_allocated(v.device) / 1e9
        if v.device.type == "cuda"
        else None,
    )
    if args.kind == "prefix":
        out.update(branches=25, repair=args.repair)
        for key in details[0]:
            values = [v[key] for v in details]
            if key == "repaired":
                out[key] = int(sum(values))
            elif key.endswith("drift"):
                out[key] = float(max(values))
            else:
                out[key] = float(np.mean(values))
        out["speedup"] = out["serial_s"] / out["cached_s"]
    else:
        ms = [r["ms"] for r in details]
        out.update(
            mean_ms=float(np.mean(ms)),
            p95_ms=float(np.percentile(ms, 95)),
            mean_s=float(np.mean(ms) / 1000),
            merged=bool(args.adapter),
        )
    write_json(args.out, out)
    return out

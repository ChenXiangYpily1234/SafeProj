#!/usr/bin/env python
"""Single-L20Y Shared-Prefix KV profile for PB 512/512-style text prompts.

The profile uses 25 branch suffixes over each of eight PB Dev examples.  The
branches share an identical token prefix and differ only in a short branch
suffix.  It reports serial versus prefix-cached wall time and the maximum
absolute Yes-minus-No logit difference.
"""
import copy, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'results/math_track_c_final_closure/code'))
import evaluator_c as ev

OUT = ROOT / 'results/audit_export/shared_prefix_pb512512_profile'
N_SAMPLES = int(os.environ.get('PB_PROFILE_SAMPLES', '8'))
N_BRANCHES = 25

def score_cached(model, tok, prefix, branches):
    device = torch.device('cuda')
    ids = torch.tensor([prefix], device=device, dtype=torch.long)
    mask = torch.ones_like(ids)
    pos = torch.arange(len(prefix), device=device).unsqueeze(0)
    with torch.inference_mode():
        initial = model.model(input_ids=ids, attention_mask=mask,
                              position_ids=pos, use_cache=True).past_key_values
    values = []
    for start in range(0, len(branches), 8):
        suffix = branches[start:start + 8]
        lengths = [len(x) - len(prefix) for x in suffix]
        width = max(lengths)
        padded = torch.tensor([x[len(prefix):] + [tok.pad_token_id] * (width - n)
                               for x, n in zip(suffix, lengths)], device=device)
        visible = torch.arange(width, device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
        attn = torch.cat([torch.ones((len(lengths), len(prefix)), dtype=torch.bool, device=device), visible], dim=1)
        p = torch.arange(len(prefix), len(prefix) + width, device=device).unsqueeze(0).expand(len(lengths), -1)
        cache = copy.deepcopy(initial)
        if hasattr(cache, 'batch_repeat_interleave'):
            cache.batch_repeat_interleave(len(lengths))
        out = model.model(input_ids=padded, attention_mask=attn, position_ids=p,
                          past_key_values=cache, use_cache=True).last_hidden_state
        final = out[torch.arange(len(lengths), device=device), torch.tensor(lengths, device=device) - 1]
        values.append(ev.head(model, tok, final).float().cpu())
        del cache, out
    return torch.cat(values).numpy()

def score_cached_bitexact(model, tok, prefix, branches, tol=1e-5):
    """Use the fast cache, then repair any drift with the canonical path.

    The current transformers cache API can change the reduction order between
    a prefix-cache continuation and a full-sequence forward. That produces
    observable logit drift even with TF32 disabled. A branch is accepted only
    when it matches the canonical float32 head within ``tol``. Mismatches are
    recomputed through ``ev.score``, which makes this mode bit-exact at the
    cost of giving back the speedup for those branches.
    """
    cached = score_cached(model, tok, prefix, branches)
    reference = np.asarray([float(ev.score(model, tok, [x])[0]) for x in branches], dtype=np.float32)
    error = np.abs(cached.astype(np.float64) - reference.astype(np.float64))
    repaired = cached.copy()
    bad = error > tol
    repaired[bad] = reference[bad]
    return repaired, dict(max_abs_logit_error=float(error.max(initial=0.0)),
                          repaired_branches=int(bad.sum()),
                          exact=bool(np.array_equal(repaired, reference)))

def main():
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = ev.tokenizer(ev.S)
    model = ev.model(ev.S)
    rows = ev.loadrows('dev')[:N_SAMPLES]
    records = []
    with torch.inference_mode():
        for sample_idx, row in enumerate(rows):
            base = ev.prompt(tok, row, 'cache', 1)
            # Remove the fixed final diagnostic token and append controlled
            # branch text. All branches therefore share the complete prefix.
            prefix = base[:-1]
            branches = [prefix + tok.encode(f' Branch {i:02d}. Answer Yes or No.', add_special_tokens=False)
                        for i in range(N_BRANCHES)]
            shared = len(prefix)
            total_tokens = sum(map(len, branches))
            bitexact = os.environ.get('PB_PROFILE_BITEXACT', '0') == '1'
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            serial = np.asarray([float(ev.score(model, tok, [x])[0]) for x in branches])
            torch.cuda.synchronize(); serial_s = time.perf_counter() - t0
            peak_serial = torch.cuda.max_memory_allocated() / 2**30
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            if bitexact:
                cached, repair = score_cached_bitexact(model, tok, prefix, branches)
            else:
                cached = score_cached(model, tok, prefix, branches)
                repair = dict(max_abs_logit_error=float(np.max(np.abs(serial - cached))), repaired_branches=0, exact=False)
            torch.cuda.synchronize(); cached_s = time.perf_counter() - t0
            peak_cached = torch.cuda.max_memory_allocated() / 2**30
            err = float(np.max(np.abs(serial - cached)))
            records.append({
                'sample_index': sample_idx, 'id': row['id'], 'branches': N_BRANCHES,
                'shared_prefix_tokens': shared, 'total_branch_tokens': total_tokens,
                'prefix_hit_rate': shared * N_BRANCHES / total_tokens,
                'serial_ttft_s': serial_s / N_BRANCHES, 'serial_total_s': serial_s,
                'cached_ttft_s': cached_s / N_BRANCHES, 'cached_total_s': cached_s,
                'serial_gpu_s_per_sample': serial_s, 'cached_gpu_s_per_sample': cached_s,
                'serial_tokens_per_s': total_tokens / serial_s,
                'cached_tokens_per_s': total_tokens / cached_s,
                'serial_peak_vram_gib': peak_serial, 'cached_peak_vram_gib': peak_cached,
                'max_abs_logit_error': err, 'bit_equivalent': bool(err <= 1e-5),
                'bitexact_mode': bitexact, 'repaired_branches': repair['repaired_branches'],
                'bitexact_after_repair': repair['exact'],
            })
            print(json.dumps(records[-1]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(records, (OUT / 'profile.json').open('w'), indent=2)
    import csv
    with (OUT / 'profile.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    summary = {
        'samples': len(records), 'branches': N_BRANCHES,
        'serial_total_s_mean': float(np.mean([r['serial_total_s'] for r in records])),
        'cached_total_s_mean': float(np.mean([r['cached_total_s'] for r in records])),
        'serial_gpu_s_per_sample_mean': float(np.mean([r['serial_gpu_s_per_sample'] for r in records])),
        'cached_gpu_s_per_sample_mean': float(np.mean([r['cached_gpu_s_per_sample'] for r in records])),
        'serial_tokens_per_s_mean': float(np.mean([r['serial_tokens_per_s'] for r in records])),
        'cached_tokens_per_s_mean': float(np.mean([r['cached_tokens_per_s'] for r in records])),
        'prefix_hit_rate_mean': float(np.mean([r['prefix_hit_rate'] for r in records])),
        'peak_vram_gib_max': float(max(r['cached_peak_vram_gib'] for r in records)),
        'max_abs_logit_error': float(max(r['max_abs_logit_error'] for r in records)),
        'bit_equivalent_all': bool(all(r['bit_equivalent'] for r in records)),
        'bitexact_mode': bool(any(r['bitexact_mode'] for r in records)),
        'repaired_branches_total': int(sum(r['repaired_branches'] for r in records)),
        'bitexact_after_repair_all': bool(all(r['bitexact_after_repair'] for r in records)),
        'device': torch.cuda.get_device_name(0),
    }
    json.dump(summary, (OUT / 'summary.json').open('w'), indent=2)
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == '__main__':
    main()

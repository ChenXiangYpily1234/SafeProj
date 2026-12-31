"""Append Tree-Mask suffixes to a single cached native multimodal prefix."""
import json
from pathlib import Path
import time

import torch

from pc_objectives import strict_or
from protocol import Protocol, dataset
from tree_probes_fixed import inputs

OUT = Path(__file__).parent


@torch.inference_mode()
def hybrid(protocol, model, image, texts):
    first, branches, positions, shared, _ = inputs(protocol, model, image, texts)
    prefix_ids = first.input_ids[:, :shared]
    initial = model.model(input_ids=prefix_ids, attention_mask=torch.ones_like(prefix_ids),
                          pixel_values=first.pixel_values, image_grid_thw=first.image_grid_thw,
                          position_ids=positions[0][..., :shared], use_cache=True).past_key_values
    assert initial.get_seq_length() == shared
    lengths = [len(branch)-shared for branch in branches]
    query_count = sum(lengths)
    total = shared+query_count
    aligned = (total+7)//8*8
    mask = torch.full((query_count, aligned), float("-inf"), dtype=model.dtype, device=protocol.device)[:, :total]
    mask[:, :shared] = 0
    offsets = []
    cursor = 0
    for length in lengths:
        end = cursor+length
        end_to_end = mask[cursor:end, shared+cursor:shared+end]
        end_to_end.copy_(end_to_end.triu(1))
        offsets.append(end-1)
        cursor = end
    suffix_ids = first.input_ids.new_tensor([[token for branch in branches for token in branch[shared:]]])
    suffix_pos = torch.cat([position[..., shared:] for position in positions], dim=-1)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
        hidden = model.model(input_ids=suffix_ids, attention_mask=mask[None,None],
                             position_ids=suffix_pos, cache_position=torch.arange(shared,total,device=protocol.device),
                             past_key_values=initial, use_cache=True).last_hidden_state[0,offsets]
    assert initial.get_seq_length() == total
    return model.get_output_embeddings()(hidden)[:,protocol.choices].double()


def timed(call):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    value = call().cpu()
    torch.cuda.synchronize()
    return value, dict(seconds=time.perf_counter()-tick,peak_gib=torch.cuda.max_memory_allocated()/2**30)


def comparisons(reference, result):
    left = reference.diff(dim=-1).flatten()
    right = result.diff(dim=-1).flatten()
    errors = (left.sigmoid()-right.sigmoid()).abs()
    return dict(max_probability_error=errors.max().item(),mean_probability_error=errors.mean().item(),
                max_binary_logit_error=(left-right).abs().max().item(),
                max_no_logit_error=(reference[:,0]-result[:,0]).abs().max().item(),
                max_yes_logit_error=(reference[:,1]-result[:,1]).abs().max().item(),
                projected_target_error=abs(float(strict_or(left.numpy(),4)[0][0]-strict_or(right.numpy(),4)[0][0])),
                threshold_flips=int(((left>0)!=(right>0)).sum()))


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    protocol = Protocol()
    model = protocol.model("8B")
    dev = dataset()[1]["dev_seen"]
    fixtures = []
    for i in (412,58,307):
        row=dev[i]
        image=protocol.image(row)
        evidence=protocol.generate(model,protocol.evidence_batch([image],True))[0][1]
        texts=protocol.probe_texts(evidence)
        baseline, timing=timed(lambda: protocol.probe_logits(model,image,evidence).double())
        packed, fast=timed(lambda: hybrid(protocol,model,image,texts))
        fixtures.append((row["id"],image,evidence,texts,baseline,timing))
        print(json.dumps(dict(id=row["id"],dtype="bf16",native=timing,hybrid=fast,**comparisons(baseline,packed))),flush=True)
    model.float()
    report=[]
    for name,image,evidence,texts,previous,old_time in fixtures:
        # Accelerated time/peak excludes the costly diagnostic reference run.
        packed, fast=timed(lambda: hybrid(protocol,model,image,texts))
        baseline, timing=timed(lambda: protocol.probe_logits(model,image,evidence).double())
        record=dict(id=name,fp32_probe_reference=timing,fp32_hybrid=fast,bf16_probe_reference=old_time,
                    same_precision=comparisons(baseline,packed),
                    vs_running_bf16_protocol=comparisons(previous,packed))
        report.append(record)
        (OUT/"hybrid_equivalence.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(record),flush=True)


if __name__ == "__main__":
    main()

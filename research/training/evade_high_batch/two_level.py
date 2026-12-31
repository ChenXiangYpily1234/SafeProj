"""One cached multimodal prefix per image, with independent evidence and rule branches."""
from pathlib import Path
import json
import time

import numpy as np
import torch

from rd_scoring import CACHE, ROOT, Protocol, binary_head
from dev_only_eval import locked_data
from probes import fast_max_rule

OUT=ROOT/"results/evade_8gpu_max_rule_seed42"


def common(rows):
    return next((i for i,values in enumerate(zip(*rows)) if len(set(values))>1),min(map(len,rows))-1)


def suffix_layout(groups, root):
    """Return logical positions, evidence/rule IDs and the scored ending indices."""
    flat, logical, owners, branches, endings=[],[],[],[],[]
    for group,variants in enumerate(groups):
        shared=common(variants)
        if shared<root:
            raise ValueError("Evidence prefix disagrees with image prefix")
        evidence=variants[0][root:shared]
        flat.extend(evidence)
        logical.extend(range(root,shared))
        owners.extend([group]*len(evidence))
        branches.extend([-1]*len(evidence))
        for branch,row in enumerate(variants):
            suffix=row[shared:]
            if not suffix:
                raise ValueError("Every verdict branch must have an answer position")
            flat.extend(suffix)
            logical.extend(range(shared,len(row)))
            owners.extend([group]*len(suffix))
            branches.extend([branch]*len(suffix))
            endings.append(len(flat)-1)
    return flat,logical,owners,branches,endings


@torch.no_grad()
def two_level_rules(protocol,model,image,rollouts):
    question_groups=[protocol.probe_texts(text) for text in rollouts]
    texts=sum(question_groups,[])
    first=protocol.encode([image],texts[:1])
    ids=first.input_ids[0].tolist()
    visual=protocol.processor.image_token_id
    image_token=protocol.processor.image_token
    count=ids.count(visual)
    if not count:
        raise ValueError("Missing image tokens")
    expanded=[s.replace(image_token,image_token*count,1) for s in texts]
    tokens=protocol.tokenizer(expanded,add_special_tokens=False).input_ids
    if tokens[0]!=ids:
        raise ValueError("Visual-token expansion differs")
    appended=protocol.tokenizer([s+w for s in expanded for w in ("No","Yes")],
                                add_special_tokens=False).input_ids
    if any(t!=tokens[i//2]+[protocol.choices[i%2]] for i,t in enumerate(appended)):
        raise ValueError("Noncanonical answer boundary")
    root=common(tokens)
    if root<=len(ids)-ids[::-1].index(visual):
        raise ValueError("Image root must contain all visual positions")
    n=len(question_groups[0])
    grouped=[tokens[i:i+n] for i in range(0,len(tokens),n)]
    flat,logical,owners,branches,endings=suffix_layout(grouped,root)
    backbone=model.model
    native,_=backbone.get_rope_index(first.input_ids,image_grid_thw=first.image_grid_thw,
                                      attention_mask=first.attention_mask)
    first_pos=native[...,:root]
    cache=backbone(input_ids=first.input_ids[:,:root],attention_mask=first.attention_mask[:,:root],
                   pixel_values=first.pixel_values,image_grid_thw=first.image_grid_thw,
                   position_ids=first_pos,use_cache=True).past_key_values
    ref=first.input_ids
    pos=ref.new_tensor(logical)
    group=ref.new_tensor(owners)
    rule=ref.new_tensor(branches)
    visible=(group[:,None]==group[None,:]) & (pos[:,None]>=pos[None,:]) & (
             (rule[None,:]==-1) | (rule[:,None]==rule[None,:]))
    q=len(flat)
    total=root+q
    stride=(total+7)//8*8
    mask=torch.full((q,stride),float("-inf"),dtype=model.dtype,device=ref.device)[:,:total]
    mask[:,:root]=0
    mask[:,root:].masked_fill_(visible,0)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
        states=backbone(input_ids=ref.new_tensor([flat]),attention_mask=mask[None,None],
                       position_ids=first_pos[...,root-1:root]+(pos-root)+1,
                       past_key_values=cache,cache_position=torch.arange(root,total,device=ref.device),
                       use_cache=True).last_hidden_state[0,endings]
    return binary_head(model.get_output_embeddings(),states,protocol.choices).diff().reshape(len(rollouts),n)


def validate():
    torch.set_num_threads(2)
    protocol=Protocol()
    teacher=protocol.model("8B")
    _,splits=locked_data()
    samples={r["id"]:r["evidence"] for r in map(json.loads,(CACHE/"scores.jsonl").open())}
    anchors=(0,12,58,109,220,307,412,499)
    indices=anchors+tuple(i for i in range(0,500,17) if i not in anchors)[:24]
    results=[]
    for i in indices:
        row=splits["dev_seen"][i]
        evidence=samples[row["id"]]
        image=protocol.image(row)
        torch.cuda.synchronize()
        t=time.perf_counter()
        a=torch.stack([fast_max_rule(protocol,teacher,image,x) for x in evidence])
        torch.cuda.synchronize()
        mid=time.perf_counter()
        b=two_level_rules(protocol,teacher,image,evidence)
        torch.cuda.synchronize()
        end=time.perf_counter()
        err=(a.sigmoid()-b.sigmoid()).abs()
        target_a=a[:,1:].max(-1).values.sigmoid()
        target_b=b[:,1:].max(-1).values.sigmoid()
        delta=(target_a-target_b).abs()
        results.append(dict(id=row["id"],reference_seconds=mid-t,two_level_seconds=end-mid,
                            all_max_logit_delta=(a-b).abs().max().item(),rule_max_p_delta=err[:,1:].max().item(),
                            max_target_delta_max=delta.max().item(),max_target_delta_mean=delta.mean().item(),
                            max_target_threshold_flips=int(((target_a>.5)!=(target_b>.5)).sum()),
                            ref_max_target=target_a.tolist(),two_level_max_target=target_b.tolist()))
        if len(results)%8==0:
            print(f"checked {len(results)}/{len(indices)} images",flush=True)
    max_error=max(r["max_target_delta_max"] for r in results)
    mean_error=float(np.mean([r["max_target_delta_mean"] for r in results]))
    speed=sum(r["reference_seconds"] for r in results)/sum(r["two_level_seconds"] for r in results)
    official=dict(images=len(results),rollouts=len(results)*4,rule_branches=len(results)*4*24,
                  max_target_probability_error_max=max_error,max_target_probability_error_mean=mean_error,
                  all_rule_max_probability_error=max(r["rule_max_p_delta"] for r in results),
                  max_target_threshold_flips=sum(r["max_target_threshold_flips"] for r in results),
                  probe_speedup=speed,
                  # Use the prior absolute error limits on the training target.
                  passed=max_error<=.015 and mean_error<=.001 and speed>1,rows=results)
    (OUT/"two_level_equivalence.json").write_text(json.dumps(official,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in official.items() if k!="rows"},flush=True)


if __name__=="__main__":
    validate()

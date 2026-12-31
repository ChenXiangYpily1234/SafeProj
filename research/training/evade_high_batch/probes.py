"""Reuse a proven branch layout while reducing host-side work per packed query."""
import torch

from rd_scoring import binary_head


def probe_token_ids(protocol, expanded, shared_tokenization):
    tokenizer = protocol.tokenizer
    marker = "<|im_start|>"
    marker_id = tokenizer.convert_tokens_to_ids(marker)
    token = tokenizer.added_tokens_decoder.get(marker_id)
    start = expanded[0].rfind(marker + "user\n")
    prefix = expanded[0][:start]
    can_split = (start > 0 and token is not None and token.special and not token.lstrip
                 and not token.rstrip and not token.single_word
                 and all(text.startswith(prefix + marker) for text in expanded))
    if shared_tokenization and can_split:
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        tail = [text[start:] for text in expanded]
    else:
        prefix_ids = []
        tail = expanded
    ids = tokenizer(tail, add_special_tokens=False).input_ids
    answers = tokenizer([text + word for text in tail for word in ("No", "Yes")],
                        add_special_tokens=False).input_ids
    if any(row != ids[i // 2] + [protocol.choices[i % 2]] for i, row in enumerate(answers)):
        raise RuntimeError("Non-canonical Yes/No token")
    return [prefix_ids + row for row in ids]


@torch.no_grad()
def fast_max_rule(protocol,model,image,evidence,*,shared_tokenization=True):
    # Keep the overall branch in the tree so tensor shapes match the validated layout.
    texts=protocol.probe_texts(evidence)
    first=protocol.encode([image],texts[:1])
    image_id=protocol.processor.image_token_id
    image_token=protocol.processor.image_token
    ids=first.input_ids[0].tolist()
    count=ids.count(image_id)
    if not count:
        raise RuntimeError("No image tokens")
    expanded=[t.replace(image_token,image_token*count,1) for t in texts]
    tokens=probe_token_ids(protocol,expanded,shared_tokenization)
    if tokens[0]!=ids:
        raise RuntimeError("Token expansion differs from native prefill")
    last_visual=len(ids)-1-ids[::-1].index(image_id)
    shared=next((i for i,v in enumerate(zip(*tokens)) if len(set(v))>1),min(map(len,tokens))-1)
    if shared<=last_visual+1:
        raise RuntimeError("Shared cache must end after image tokens")
    backbone=model.model
    native,_=backbone.get_rope_index(first.input_ids,image_grid_thw=first.image_grid_thw,
                                      attention_mask=first.attention_mask)
    prefix=backbone(input_ids=first.input_ids[:,:shared],attention_mask=first.attention_mask[:,:shared],
                    pixel_values=first.pixel_values,image_grid_thw=first.image_grid_thw,
                    position_ids=native[...,:shared],use_cache=True).past_key_values
    suffix=[x[shared:] for x in tokens]
    lengths=[len(x) for x in suffix]
    end=[]
    q=0
    for n in lengths:
        q+=n
        end.append(q-1)
    total=shared+q
    stride=(total+7)//8*8
    target=first.input_ids
    suffix_ids=target.new_tensor([[v for branch in suffix for v in branch]])
    positions=target.new_tensor([i for n in lengths for i in range(n)])
    owners=target.new_tensor([i for i,n in enumerate(lengths) for _ in range(n)])
    own=(owners[:,None]==owners[None,:]) & (positions[:,None]>=positions[None,:])
    attention=torch.full((q,stride),float("-inf"),dtype=model.dtype,device=target.device)[:,:total]
    attention[:,:shared]=0
    attention[:,shared:].masked_fill_(own,0)
    # Beyond the image, native M-RoPE increments all three positions together.
    pos=native[...,shared-1:shared]+positions+1
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
        hidden=backbone(input_ids=suffix_ids,attention_mask=attention[None,None],position_ids=pos,
                        cache_position=torch.arange(shared,total,device=target.device),past_key_values=prefix,
                        use_cache=True).last_hidden_state[0,end]
    return binary_head(model.get_output_embeddings(),hidden,protocol.choices).diff().flatten()


def validate():
    import json
    import time
    from dev_only_eval import locked_data
    from rd_scoring import CACHE, OUT, Protocol, rule_score
    torch.set_num_threads(2)
    p=Protocol()
    model=p.model("8B")
    _,splits=locked_data()
    cache={d["id"]:d["evidence"] for d in map(json.loads,(CACHE/"scores.jsonl").open())}
    indices=(0,12,58,109,220,307,412,499)
    comparisons=[]
    for i in indices:
        row=splits["dev_seen"][i]
        image=p.image(row)
        for evidence in cache[row["id"]][:2]:
            torch.cuda.synchronize()
            start=time.perf_counter()
            original=rule_score(p,model,image,evidence)
            torch.cuda.synchronize()
            middle=time.perf_counter()
            fast=fast_max_rule(p,model,image,evidence)
            torch.cuda.synchronize()
            stop=time.perf_counter()
            delta=(original-fast).abs().max().item()
            comparisons.append(dict(id=row["id"],max_logit_difference=delta,
                                    ref_seconds=middle-start,fast_seconds=stop-middle))
    out=OUT.parent/"evade_8gpu_max_rule_seed42"/"fast_probe_smoke.json"
    result=dict(rows=comparisons,bitwise=all(r["max_logit_difference"]==0 for r in comparisons),
                speedup=sum(r["ref_seconds"] for r in comparisons)/sum(r["fast_seconds"] for r in comparisons))
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"bitwise":result["bitwise"],"speedup":result["speedup"]}))


if __name__=="__main__":
    validate()

"""Native per-branch tokens and M-RoPE positions for packed/cached EVADE probes."""
import copy
import torch


def inputs(protocol, model, image, texts):
    first = protocol.encode([image], texts[:1])
    image_token = protocol.processor.image_token
    image_id = protocol.processor.image_token_id
    count = int((first.input_ids == image_id).sum())
    if count <= 0:
        raise ValueError("Missing image tokens")
    branches = protocol.tokenizer([t.replace(image_token, image_token * count, 1) for t in texts],
                                  add_special_tokens=False).input_ids
    if branches[0] != first.input_ids[0].tolist():
        raise ValueError("Manual expansion disagrees with the native processor")
    lengths = tuple(map(len, branches))
    shared = next((i for i, column in enumerate(zip(*branches)) if len(set(column)) > 1), min(lengths) - 1)
    visual_end = int((first.input_ids[0] == image_id).nonzero()[-1])
    if shared <= visual_end or len(set(lengths)) < 1:
        raise ValueError("Shared prefix must cover all visual positions")
    positions = []
    deltas = []
    for branch in branches:
        ids = first.input_ids.new_tensor([branch])
        pos, delta = model.model.get_rope_index(ids, image_grid_thw=first.image_grid_thw,
                                                attention_mask=torch.ones_like(ids))
        positions.append(pos)
        deltas.append(delta.item())
    for position in positions:
        if not torch.equal(position[..., :shared], positions[0][..., :shared]):
            raise ValueError("M-RoPE changes across purportedly shared tokens")
    return first, branches, positions, shared, deltas


def packed(protocol, model, image, texts):
    first, branches, positions, shared, deltas = inputs(protocol,model,image,texts)
    total = shared + sum(len(branch)-shared for branch in branches)
    # Pad only the physical mask stride for mem-efficient SDPA alignment.
    aligned = (total+7)//8*8
    mask = torch.full((total, aligned), float("-inf"), dtype=model.dtype, device=protocol.device)[:, :total]
    mask[:shared,:shared] = mask[:shared,:shared].triu(1)
    ids, pos = [branches[0][:shared]], [positions[0][..., :shared]]
    offsets, cursor = [], shared
    for branch, position in zip(branches,positions,strict=True):
        suffix=branch[shared:]
        end=cursor+len(suffix)
        mask[cursor:end,:shared]=0
        mask[cursor:end,cursor:end]=mask[cursor:end,cursor:end].triu(1)
        ids.append(suffix)
        pos.append(position[..., shared:])
        offsets.append(end-1)
        cursor=end
    packed_ids=first.input_ids.new_tensor([sum(ids,[])])
    backbone=model.model
    embeds=backbone.get_input_embeddings()(packed_ids)
    # Vision retains its native SDPA dispatch. Only the custom text mask
    # requires the efficient SDPA backend.
    features, deepstack=backbone.get_image_features(first.pixel_values,first.image_grid_thw)
    visual=packed_ids == protocol.processor.image_token_id
    embeds=embeds.masked_scatter(visual.unsqueeze(-1),torch.cat(features).to(embeds))
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
        hidden=backbone.language_model(inputs_embeds=embeds,attention_mask=mask[None,None],
            position_ids=torch.cat(pos,dim=-1),visual_pos_masks=visual,deepstack_visual_embeds=deepstack,
            use_cache=False).last_hidden_state[0,offsets]
    return model.get_output_embeddings()(hidden)[:,protocol.choices].float()


def cached(protocol, model, image, texts):
    first, branches, positions, shared, deltas = inputs(protocol,model,image,texts)
    ids=first.input_ids[:, :shared]
    initial=model(input_ids=ids,attention_mask=torch.ones_like(ids),pixel_values=first.pixel_values,
                  image_grid_thw=first.image_grid_thw,position_ids=positions[0][..., :shared],
                  use_cache=True,logits_to_keep=1).past_key_values
    result=[]
    pad=protocol.tokenizer.pad_token_id
    for start in range(0,len(branches),8):
        suffix=branches[start:start+8]
        lengths=[len(branch)-shared for branch in suffix]
        width=max(lengths)
        padded=ids.new_tensor([branch[shared:]+[pad]*(width-length) for branch,length in zip(suffix,lengths,strict=True)])
        visible=(torch.arange(width,device=protocol.device)[None,:] < ids.new_tensor(lengths)[:,None])
        mask=torch.cat((torch.ones((len(lengths),shared),dtype=torch.bool,device=protocol.device),visible),dim=-1)
        pos=torch.cat([torch.nn.functional.pad(position[...,shared:], (0,width-length))
                 for position,length in zip(positions[start:start+8],lengths,strict=True)],dim=1)
        # DynamicCache mutates on append. Each suffix batch owns its copy.
        cache=copy.deepcopy(initial)
        cache.batch_repeat_interleave(len(lengths))
        hidden=model.model(input_ids=padded,attention_mask=mask,position_ids=pos,
                           cache_position=torch.arange(shared,shared+width,device=protocol.device),
                           past_key_values=cache,use_cache=True).last_hidden_state
        final=hidden[torch.arange(len(lengths),device=protocol.device),ids.new_tensor(lengths)-1]
        result.append(model.get_output_embeddings()(final)[:,protocol.choices].float())
        del cache
    return torch.cat(result)

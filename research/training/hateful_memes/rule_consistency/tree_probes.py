"""Pack independent image-conditioned rule branches into one Qwen3-VL forward."""
import torch

from common import encode


def tree_score(model, proc, root, row, prompts, choices, device, *, suffix="<answer>\n"):
    first = encode(proc, root, [{**row, "prompt": prompts[0]}], device, [suffix])
    ids = first.input_ids[0]
    n_image = int((ids == proc.image_token_id).sum())
    texts = []
    for prompt in prompts:
        text = proc.apply_chat_template([{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt}]}],
            tokenize=False, add_generation_prompt=True)
        texts.append(text.replace(proc.image_token, proc.image_token * n_image, 1) + suffix)
    branches = proc.tokenizer(texts, add_special_tokens=False).input_ids
    return tree_readouts(model, proc, first, branches, choices, device)


def tree_readouts(model, proc, first, branches, choices, device):
    """Score tokenized branches that share the first encoded multimodal prefix."""
    ids = first.input_ids[0]
    assert branches[0] == ids.tolist()
    prefix = next((i for i, column in enumerate(zip(*branches))
                   if len(set(column)) != 1), min(map(len, branches)) - 1)
    assert prefix > int((ids == proc.image_token_id).nonzero()[-1].item())
    rope_kwargs = {key: first[key] for key in ("image_grid_thw", "attention_mask", "mm_token_type_ids")
                   if key in first}
    pos, _ = model.model.get_rope_index(first.input_ids, **rope_kwargs)
    suffixes = [branch[prefix:] for branch in branches]
    assert all(suffixes)
    total = prefix + sum(map(len, suffixes))
    mask = torch.full((total, total), float("-inf"), device=device, dtype=model.dtype)
    mask[:prefix, :prefix] = mask[:prefix, :prefix].triu(1)
    offsets, positions, packed = [], [pos[..., :prefix]], [ids[:prefix]]
    offset = prefix
    for suffix in suffixes:
        end = offset + len(suffix)
        mask[offset:end, :prefix] = 0
        mask[offset:end, offset:end] = mask[offset:end, offset:end].triu(1)
        offsets.append(end - 1)
        positions.append(pos[..., :prefix].amax() + 1 + torch.arange(len(suffix), device=device).expand(3, 1, -1))
        packed.append(torch.tensor(suffix, device=device))
        offset = end
    output = model(input_ids=torch.cat(packed)[None], pixel_values=first.pixel_values,
                   image_grid_thw=first.image_grid_thw, position_ids=torch.cat(positions, dim=-1),
                   attention_mask=mask[None, None], logits_to_keep=torch.tensor(offsets, device=device),
                   use_cache=False)
    return output.logits[0, :, choices].float(), branches, total, prefix

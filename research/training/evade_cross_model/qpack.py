"""Reuse a Qwen3.5 image across prompts without reprocessing its pixels."""
from functools import lru_cache
import torch
from transformers.feature_extraction_utils import BatchFeature


class PromptPacker:
    def __init__(self, proc, device, fixed):
        self.proc = proc
        self.device = device
        self.fixed = frozenset(fixed)
        self.cached = lru_cache(maxsize=128)(self.tokens)

    def tokens(self, text, count):
        p = self.proc
        if text.count(p.image_token) != 1 or p.video_token in text:
            raise ValueError("Expected exactly one image and no video")
        expanded = text.replace(p.image_token, p.image_token * count)
        ids = p.tokenizer(expanded, return_tensors="pt").input_ids
        types = (ids == p.image_token_id).long()
        if int(types.sum()) != count:
            raise ValueError("Image token count mismatch")
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                    mm_token_type_ids=types)

    def group(self, images, prompt):
        cpu = self.proc(text=[prompt]*len(images), images=images,
                        padding=True, return_tensors="pt")
        sizes = cpu.image_grid_thw.prod(-1).tolist()
        lengths = cpu.attention_mask.sum(-1).tolist()
        packed = cpu.to(self.device)
        chunks = packed.pixel_values.split(sizes)
        merge = self.proc.image_processor.merge_size**2
        items = []
        for i, (pixels, size, length) in enumerate(zip(chunks, sizes, lengths)):
            if size % merge:
                raise ValueError("Invalid patch grid")
            visual = dict(pixel_values=pixels, image_grid_thw=packed.image_grid_thw[i:i+1])
            start = packed.input_ids.size(1)-length if self.proc.tokenizer.padding_side == "left" else 0
            inputs = {k: packed[k][i:i+1, start:start+length] for k in
                      ("input_ids", "attention_mask", "mm_token_type_ids")}
            items.append((BatchFeature({**inputs, **visual}), size//merge))
        return packed, items

    def repack(self, item, text):
        base, count = item
        fields = (self.cached if text in self.fixed else self.tokens)(text, count)
        return BatchFeature({**fields, "pixel_values": base.pixel_values,
                             "image_grid_thw": base.image_grid_thw}).to(self.device)

    def answers(self, item, texts):
        # One transfer for all rollouts. Keep each unpadded sequence intact.
        ids = [self.tokens(t, item[1])["input_ids"][0] for t in texts]
        return torch.cat(ids).to(self.device).split([len(x) for x in ids])


def extend_positions(prefix, mask):
    """Single image + trailing text. Both evidence and verdict batches are right padded."""
    extra = mask.size(1) - prefix.size(2)
    if extra > 0:
        offsets = torch.arange(1, extra + 1, device=prefix.device)
        positions = torch.cat((prefix, prefix[:, :, -1:] + offsets), dim=2)
    else:
        positions = prefix[:, :, :mask.size(1)]
    return positions.expand(-1, mask.size(0), -1).masked_fill(mask[None] == 0, 0)

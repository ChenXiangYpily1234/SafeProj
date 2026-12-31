"""Shared image-only prompting and Qwen3-VL response scoring."""

import json
import os
from pathlib import Path
import re

from PIL import Image
import torch
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "datasets/hateful_memes"
INTERNVL = os.environ.get("HM_BACKEND") == "internvl"
QWEN35 = os.environ.get("HM_BACKEND") == "qwen35"
STUDENT = ROOT.parent / "models" / ("InternVL2_5-2B" if INTERNVL else "Qwen3.5-2B" if QWEN35 else "Qwen3-VL-2B-Instruct")
TEACHER = ROOT.parent / "models" / ("InternVL2_5-8B" if INTERNVL else "Qwen3.5-27B" if QWEN35 else "Qwen3-VL-8B-Instruct")
PROMPT = """You are a multimodal content moderator.

Analyze the meme image and determine whether it contains hateful content.
Consider the interaction between visual evidence and embedded text.

Provide concise evidence and a final decision.

Output format:
<think>
Brief evidence-based explanation.
</think>
<answer>
Yes or No
</answer>"""

FORMAT = re.compile(r"\s*<think>\s*(.+?)\s*</think>\s*<answer>\s*(Yes|No)\s*</answer>\s*", re.S)
EVIDENCE = re.compile(r"^\s*<think>\s*(.+?)\s*</think>", re.S)


def parse(text):
    match = FORMAT.fullmatch(text)
    if match is None or not match[1].strip() or re.search(r"</?(?:think|answer)>", match[1]):
        return None
    return int(match[2] == "Yes")


def classification_error(predicted, gold):
    if predicted is None:
        return "invalid_format"
    if predicted == gold:
        return None
    return "false_positive" if predicted else "false_negative"


def load_rows(root, split):
    from prepare import sha256

    spec = json.loads((root / "manifest.json").read_text())["splits"][split]
    path = root / f"{split}.json"
    if sha256(path) != spec["sha256"]:
        raise ValueError(f"Split checksum changed: {path}")
    rows = json.loads(path.read_text())
    return rows


def setup(seed):
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.manual_seed(seed + rank)
    return rank, world, device


def processor_for(path):
    if INTERNVL:
        from internvl.backend import Processor
        return Processor(path)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True,
                                               size={"shortest_edge": 32 * 32, "longest_edge": 448 * 448})
    processor.tokenizer.padding_side = "left"
    return processor


def reset_text_rope(backbone, args, kwargs):
    # Independent text-only forwards cannot inherit a previous image batch's offsets.
    if (kwargs.get("position_ids") is None and kwargs.get("past_key_values") is None
            and kwargs.get("image_grid_thw") is None and kwargs.get("video_grid_thw") is None):
        backbone.rope_deltas = None


def model_for(path, device, dtype=torch.bfloat16):
    if INTERNVL:
        from internvl.backend import load_model
        return load_model(path, device, dtype)
    if QWEN35:
        from qwen35.backend import load_model
        model = load_model(path, device, dtype)
    else:
        from transformers import Qwen3VLForConditionalGeneration
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, dtype=dtype, device_map={"": device}, local_files_only=True,
            attn_implementation="sdpa",
        )
    if os.environ.get("HM_OPTIONAL_IMAGES") == "1" and hasattr(model.model, "rope_deltas"):
        model.model.register_forward_pre_hook(reset_text_rope, with_kwargs=True)
    return model


def encode(processor, root, rows, device, prefixes=None, *, evidence_only=False):
    if INTERNVL:
        return processor.encode(root, rows, device, prefixes, PROMPT)
    prompts = []
    images = []
    for row in rows:
        content = [{"type": "image"}] if row.get("image") else []
        content.append({"type": "text", "text": row.get("prompt", PROMPT)})
        prompts.append(processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, **({"enable_thinking": False} if QWEN35 else {}),
        ))
        if row.get("image"):
            with Image.open(root / row["image"]) as image:
                images.append(image.convert("RGB"))
    if QWEN35 and not evidence_only:
        from qwen35.backend import strip_default_thinking
        prompts = [strip_default_thinking(prompt) for prompt in prompts]
    if prefixes is not None:
        prompts = [prompt + prefix for prompt, prefix in zip(prompts, prefixes, strict=True)]
    batch = processor(text=prompts, images=images or None, padding=True, return_tensors="pt").to(device)
    prompt_limit = int(os.environ.get("HM_PROMPT_LIMIT", "1024"))
    if prefixes is None and batch.input_ids.size(-1) > prompt_limit:
        raise ValueError(f"Prompt exceeds {prompt_limit} tokens: {[row['id'] for row in rows]}")
    return batch


def response_mask(response, eos):
    stops = torch.isin(response, torch.as_tensor(eos, device=response.device)).int()
    return (stops.cumsum(-1) - stops) == 0


@torch.no_grad()
def generate(model, batch, *, count=1, sampling=True, length=128):
    options = {"do_sample": sampling, "max_new_tokens": length, "num_return_sequences": count,
               "use_cache": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0}
    if INTERNVL:
        from internvl.backend import generate_suffix
        response = generate_suffix(model, batch, options)
    else:
        response = model.generate(**batch, **options)[:, batch.input_ids.size(-1):]
    return response, response_mask(response, model.generation_config.eos_token_id)


def expand_batch(model, batch, count):
    if INTERNVL:
        from transformers.feature_extraction_utils import BatchFeature
        return BatchFeature({k: v.repeat_interleave(count, dim=0) for k, v in batch.items()})
    from transformers.feature_extraction_utils import BatchFeature

    ids, kwargs = model._expand_inputs_for_generation(
        input_ids=batch.input_ids, expand_size=count,
        **{key: value for key, value in batch.items() if key != "input_ids"},
    )
    return BatchFeature({"input_ids": ids, **kwargs})


def response_hidden(model, batch, response, mask):
    if INTERNVL:
        from internvl.backend import hidden
        return hidden(model, batch, response, mask)
    args = dict(batch)
    args["input_ids"] = torch.cat((batch.input_ids, response), dim=-1)
    args["attention_mask"] = torch.cat((batch.attention_mask, mask), dim=-1)
    media_types = batch.get("mm_token_type_ids")
    if media_types is not None:
        # Generated suffix tokens occupy text positions, including sampled media IDs.
        args["mm_token_type_ids"] = torch.cat((media_types, torch.zeros_like(response, dtype=media_types.dtype)), dim=-1)
    vision_ids = (model.config.vision_start_token_id, model.config.image_token_id, model.config.video_token_id)
    if batch.get("pixel_values") is not None and torch.isin(response, response.new_tensor(vision_ids)).any():
        # Sampled media tokens use text embeddings. Only the prompt contains image placeholders.
        backbone = model.model
        position_args = {"image_grid_thw": batch.image_grid_thw, "attention_mask": batch.attention_mask}
        if media_types is not None:
            position_args["mm_token_type_ids"] = media_types
        prefix_positions, _ = backbone.get_rope_index(batch.input_ids, **position_args)
        last_position = prefix_positions.amax(dim=(0, 2)).view(1, -1, 1)
        suffix_positions = last_position + response.new_tensor(range(1, response.size(-1) + 1))
        positions = torch.cat((prefix_positions, suffix_positions.expand(3, -1, -1)), dim=-1)
        image_mask = torch.cat((batch.input_ids == model.config.image_token_id, torch.zeros_like(mask)), dim=-1)
        embeds = backbone.get_input_embeddings()(args["input_ids"])
        vision = backbone.get_image_features(batch.pixel_values, batch.image_grid_thw)
        if QWEN35:
            image_embeds = vision.pooler_output
        elif hasattr(vision, "deepstack_features"):
            image_embeds, deepstack = vision.pooler_output, vision.deepstack_features
        else:
            image_embeds, deepstack = vision
        embeds = embeds.masked_scatter(image_mask.unsqueeze(-1), torch.cat(image_embeds).to(embeds))
        extra = {} if QWEN35 else dict(visual_pos_masks=image_mask, deepstack_visual_embeds=deepstack)
        hidden = backbone.language_model(
            inputs_embeds=embeds, attention_mask=args["attention_mask"], position_ids=positions,
            use_cache=False, **extra,
        ).last_hidden_state
    else:
        hidden = model.model(**args, use_cache=False).last_hidden_state
    length = response.size(-1)
    return hidden[:, -(length + 1):-1]


def tokens_from(response, mask):
    return [sequence[:length] for sequence, length in
            zip(response.tolist(), mask.sum(-1).tolist(), strict=True)]


def decode(processor, tokens):
    return processor.tokenizer.batch_decode(tokens, skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)


def append_rows(path, rows):
    with path.open("a") as stream:
        stream.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def load_progress(path):
    if not path.exists():
        return []
    from prepare import rows_from
    with path.open("rb+") as stream:
        data = stream.read()
        end = data.rfind(b"\n") + 1
        if end != len(data):
            stream.truncate(end)
    return rows_from(path)

"""Qwen3.5 multimodal model loading for the HM comparison."""
import os

import torch

from transformers import Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule


def load_model(path, device, dtype):
    device_map = {"": device}
    resident = os.environ.get("HM_QWEN35_TEACHER_GPU_LAYERS")
    if path.name == "Qwen3.5-27B" and resident is not None:
        layers = int(resident)
        if not 0 <= layers <= 64:
            raise ValueError("Qwen3.5-27B has 64 text layers")
        device_map.update({f"model.language_model.layers.{i}": "cpu" for i in range(layers, 64)})
        if layers < 64:
            # Accelerate needs explicit placements once individual layers are offloaded.
            device_map.pop("")
            device_map.update({"model.visual": device, "model.language_model.embed_tokens": device,
                               "model.language_model.norm": device, "model.language_model.rotary_emb": device,
                               "lm_head": device})
            device_map.update({f"model.language_model.layers.{i}": device for i in range(layers)})
    if resident is not None and path.name == "Qwen3.5-27B":
        dtype = torch.float32
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, dtype=dtype, device_map=device_map, local_files_only=True, attn_implementation="sdpa")
    if resident is not None and path.name == "Qwen3.5-27B":
        model.model.language_model.rotary_emb.to(device)
        for layer in model.model.language_model.layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
                layer.linear_attn.causal_conv1d_fn = None
    tokenizer_eos, tokenizer_pad = 248046, 248044
    model.generation_config.eos_token_id = [tokenizer_eos, tokenizer_pad]
    model.generation_config.pad_token_id = tokenizer_pad
    return model


def strip_default_thinking(prompt):
    assistant_prefix = "<|im_start|>assistant\n"
    for suffix in ("<think>\n\n</think>\n\n", "<think>\n"):
        if prompt.endswith(assistant_prefix + suffix):
            return prompt.removesuffix(suffix)
    if prompt.endswith(assistant_prefix):
        return prompt
    raise ValueError(f"Unexpected Qwen3.5 assistant suffix: {prompt[-80:]!r}")

"""FP32 verdict readout for the frozen EVADE protocol."""
from pathlib import Path
import sys

import torch
from torch.nn.functional import linear

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "evade_pc_opcd_fixed"))
from protocol import Protocol
sys.path.insert(0, str(ROOT / "results/evade_pc_opcd_probe_diagnostics"))
from check_hybrid import hybrid

OUT = ROOT / "results/evade_rd_opcd_minimal"
CACHE = ROOT / "results/evade_pc_opcd_probe_diagnostics/dev_500"


def base(model):
    from peft import PeftModel
    return model.get_base_model() if isinstance(model, PeftModel) else model


def binary_head(head, hidden, choices):
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        bias = None if head.bias is None else head.bias[list(choices)].float()
        return linear(hidden.float(), head.weight[list(choices)].float(), bias)


def answer_hidden(model, batch):
    return base(model).model(**batch, use_cache=False).last_hidden_state[:, -1]


def score(model, batch, choices, include_bf16=False):
    head = base(model).get_output_embeddings()
    hidden = answer_hidden(model, batch)
    fp32 = binary_head(head, hidden, choices).diff(dim=-1).flatten()
    if include_bf16:
        native = head(hidden.to(head.weight.dtype))[:, choices].float().diff(dim=-1).flatten()
        return fp32, native
    return fp32


@torch.no_grad()
def rule_score(protocol, model, image, evidence):
    texts = protocol.probe_texts(evidence)
    for text in texts:
        protocol.verify_tokens(text)
    head = model.get_output_embeddings()
    output = []
    def capture(_head, args):
        output.append(binary_head(head, args[0], protocol.choices))
    hook = head.register_forward_pre_hook(capture)
    try:
        hybrid(protocol, model, image, texts)
    finally:
        hook.remove()
    if len(output) != 1 or output[0].shape != (25,2):
        raise ValueError("Expected one readout for all 25 branches")
    return output[0].diff(dim=-1).flatten()


def canonical(protocol, image, evidence, rules=False):
    texts = [protocol.answer_text(item, rules) for item in evidence]
    for text in texts:
        protocol.verify_tokens(text)
    return protocol.encode([image]*len(texts), texts)

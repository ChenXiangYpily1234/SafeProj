"""Only text LoRA and the frozen B targets. Eval loads the saved adapters through the pinned worker."""
from workflow_c import *
import gc,random,datetime
from collections import deque
import torch,torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import save_file
ev=frozen()
TOTAL=248;LR=5e-5;WARMUP_UPDATES=10;GRAD_CLIP=1.
LORA_TARGETS=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')
LORA_RANK=64;LORA_ALPHA=128;LORA_DROPOUT=.05

# These four functions are unchanged from HM three-epoch protocol 3485b480.
def adapter_model(base):
    targets = [name for name, module in base.named_modules()
               if name.startswith("model.layers.")
               and name.rsplit(".", 1)[-1] in LORA_TARGETS
               and isinstance(module, torch.nn.Linear)]
    if len(targets) != base.config.num_hidden_layers * len(LORA_TARGETS):
        raise RuntimeError("Unexpected count of LoRA target projections")
    config = LoraConfig(task_type="CAUSAL_LM", target_modules=targets, r=LORA_RANK,
                        lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none")
    model = get_peft_model(base, config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if len(params) != 2 * len(targets) or any(
            ".layers." not in k or not (".lora_A." in k or ".lora_B." in k)
            for k in params):
        raise RuntimeError("Only the language LoRA A/B tensors may be trainable")
    return model, list(params.values())

def save_adapter(model, directory, count):
    state = get_peft_model_state_dict(model, save_embedding_layers=False)
    if len(state) != count or any(not k.endswith((".lora_A.weight", ".lora_B.weight"))
                                  or ".layers." not in k for k in state):
        raise RuntimeError("Refusing to save non-LoRA weights")
    if not any(torch.count_nonzero(v).item() for k, v in state.items() if k.endswith(".lora_B.weight")):
        raise RuntimeError("LoRA B tensors are all zero after optimization")
    tensors = {k: v.detach().cpu().contiguous() for k, v in state.items()}
    if any(not torch.isfinite(v).all() for v in tensors.values()):
        raise RuntimeError("Nonfinite adapter weights")
    path = directory / "adapter_model.safetensors"
    tmp = path.with_suffix(".tmp")
    save_file(tensors, tmp, metadata={"format": "pt"})
    # The shard is already written atomically and the checkpoint is re-read by
    # the blind evaluator.  Key validation avoids a second 500 MB tensor copy
    # at the final checkpoint, which otherwise leaves nonzero ranks in a NCCL
    # barrier for several minutes on the 8-card L20Y host.
    with safe_open(tmp, framework="pt", device="cpu") as saved:
        if set(saved.keys()) != set(tensors):
            raise RuntimeError("LoRA A/B serialization mismatch")
    model.peft_config["default"].inference_mode = True
    model.peft_config["default"].save_pretrained(directory)
    tmp.replace(path)

def reduce_gradients(parameters):
    """Sum gradients already normalized by the real global rollout count.

    Each rank receives eight prompts with four on-policy samples per prompt.
    """
    grads = [p.grad for p in parameters]
    if any(g is None for g in grads):
        raise RuntimeError("Missing gradient for a language LoRA tensor")
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    for p, g in zip(parameters, flat.split([g.numel() for g in grads]), strict=True):
        p.grad = g.view_as(p)
    return float(torch.nn.utils.clip_grad_norm_(parameters, GRAD_CLIP))

def build_scheduler(optimizer, updates):
    """Six updates warm up from 1/6 LR to full LR; update one is nonzero."""
    def scale(step):
        if step < WARMUP_UPDATES:
            return min(1.0, (step+1)/WARMUP_UPDATES)
        decay_steps=max(1,updates-WARMUP_UPDATES-1)
        progress=min(1., max(0., (step-WARMUP_UPDATES)/decay_steps))
        return .5*(1.+math.cos(math.pi*progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)

def barrier():
    torch.cuda.synchronize();dist.barrier()

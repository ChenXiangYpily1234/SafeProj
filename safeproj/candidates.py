"""Generate a shared eight-candidate MATH pool independently of the verifier."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import chunks, write_rows
from .prepare import records


def generate(args):
    if args.shards < 1 or not 0 <= args.rank < args.shards or args.max_tokens < 1:
        raise ValueError("Invalid shard index or token budget")
    rows = list(enumerate(records(args.math500)))[args.rank :: args.shards]
    if not rows:
        raise ValueError("Empty candidate shard")
    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        device_map={"": device},
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    )
    model.eval()
    torch.manual_seed(args.seed + args.rank)

    @torch.inference_mode()
    def sample(batch):
        prompts = [
            tok.apply_chat_template(
                [
                    dict(
                        role="user",
                        content="Solve the problem step by step and put your final answer in \\boxed{}.\n\n"
                        + r["problem"],
                    )
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for _, r in batch
        ]
        inputs = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(
            device
        )
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_tokens,
            num_return_sequences=8,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            top_k=0,
            pad_token_id=tok.pad_token_id,
        )
        texts = tok.batch_decode(output[:, inputs.input_ids.size(1) :], skip_special_tokens=True)
        return [
            dict(id=str(uid), candidates=texts[8 * j : 8 * j + 8])
            for j, (uid, _) in enumerate(batch)
        ]

    write_rows(args.out, (r for batch in chunks(rows, 2) for r in sample(batch)))
    return dict(problems=len(rows), candidates=8 * len(rows))

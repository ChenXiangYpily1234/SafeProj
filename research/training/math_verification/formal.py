"""Independent evidence-first scoring and raw teacher target caching."""
import argparse
import json
import os
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

from stage0 import ANSWER, EVIDENCE, WHOLE, chunks, prompt, read_rows, sections


def model_and_tokenizer(path):
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": torch.cuda.current_device()},
        attn_implementation="sdpa", local_files_only=True,
    ).eval()
    return model, tokenizer


def encode(tokenizer, texts):
    return tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")


def diagnosis_prompt(tokenizer, body):
    return prompt(tokenizer, body, WHOLE, EVIDENCE, diagnosis=True)


def decision_prompt(tokenizer, body, evidence):
    return diagnosis_prompt(tokenizer, body) + evidence + "\n</think>" + ANSWER


def choice_ids(tokenizer):
    choices = [tokenizer.encode(s, add_special_tokens=False) for s in ("No", "Yes")]
    if any(len(x) != 1 for x in choices):
        raise ValueError("Expected single-token Yes and No")
    return [x[0] for x in choices]


@torch.inference_mode()
def evaluate_batch(model, tokenizer, batch):
    choices = choice_ids(tokenizer)
    bodies = [sections(entry)[-1] for entry in batch]
    inputs = encode(tokenizer, [diagnosis_prompt(tokenizer, body) for body in bodies])
    ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
    texts = tokenizer.batch_decode(ids[:, inputs.input_ids.size(1):], skip_special_tokens=True)
    evidence = [re.split(r"</?think>|</?answer>|\n", text.strip())[0].strip() for text in texts]
    prompts = [decision_prompt(tokenizer, body, e) for body, e in zip(bodies, evidence, strict=True)]
    logits = model(**encode(tokenizer, prompts), logits_to_keep=1, use_cache=False).logits[:, -1, choices].float()
    return [dict(id=entry["id"], evidence=e, logit=z)
            for entry, e, z in zip(batch, evidence, (logits[:, 1]-logits[:, 0]).tolist(), strict=True)]


def evaluate(model, tokenizer, rows, batch_size=24):
    for batch in chunks(rows, batch_size):
        yield from evaluate_batch(model, tokenizer, batch)


def main(args):
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / f"{'targets' if args.targets else 'scores'}-{rank:02d}.jsonl"
    rows = read_rows(args.data)
    shard = rows[rank::world]
    model, tokenizer = model_and_tokenizer(args.model)
    temporary = output.with_suffix(".tmp")
    with temporary.open("w") as handle:
        for i, result in enumerate(evaluate(model, tokenizer, shard), 1):
            if args.targets:
                suffix = (result["evidence"] + "\n</think>" + ANSWER
                          + ("Yes" if result["logit"] >= 0 else "No") + "\n</answer>")
                tokens = tokenizer.encode(suffix, add_special_tokens=False) + [tokenizer.eos_token_id]
                result = dict(id=result["id"], tokens=tokens)
            handle.write(json.dumps(result) + "\n")
            if i % 100 == 0 or i == len(shard):
                handle.flush()
                print(f"rank {rank}: {i}/{len(shard)}", flush=True)
    temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "out", "model"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--targets", action="store_true")
    main(parser.parse_args())

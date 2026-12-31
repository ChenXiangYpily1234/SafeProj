"""Local Qwen3 and Qwen3-VL interfaces for serial teacher probes and one-pass students."""

from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
)

from . import prompts
from .data import chunks, read_rows, write_rows

META = ("label", "source", "final_answer_correct", "overlap_prm_train", "group", "problem_id")


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def single_token(tokenizer, text):
    ids = encode(tokenizer, text)
    if len(ids) != 1 or ids[0] == tokenizer.unk_token_id:
        raise ValueError(f"Expected a single token for {text!r}")
    return ids[0]


def open_image(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    rgb.thumbnail((448, 448), Image.Resampling.BICUBIC)
    return rgb


class Verifier:
    def __init__(self, task, path, device, adapter=None):
        self.task = task
        self.device = torch.device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if task == "math":
            cls = AutoModelForCausalLM
            self.processor = self.tokenizer = AutoTokenizer.from_pretrained(
                path, local_files_only=True
            )
        else:
            cls = AutoModelForImageTextToText
            self.processor = AutoProcessor.from_pretrained(
                path, local_files_only=True, size={"shortest_edge": 32**2, "longest_edge": 448**2}
            )
            self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"
        self.choices = [single_token(self.tokenizer, word) for word in ("No", "Yes")]
        if self.choices[0] == self.choices[1] or self.tokenizer.pad_token_id is None:
            raise ValueError("Need distinct No/Yes tokens and a padding token")
        dtype = torch.float32 if self.device.type == "cpu" else torch.bfloat16
        self.model = cls.from_pretrained(
            path,
            local_files_only=True,
            dtype=dtype,
            attn_implementation="sdpa",
            device_map={"": self.device},
        )
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter, local_files_only=True)
        self.model.eval().requires_grad_(False)

    @property
    def base(self):
        return self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model

    def check_boundary(self, prefix):
        context = encode(self.tokenizer, prefix)
        for word, token in zip(("No", "Yes"), self.choices, strict=True):
            if encode(self.tokenizer, prefix + word) != context + [token]:
                raise ValueError(f"Tokenization changes at the {word} decision boundary")

    def text_batch(self, sequences):
        width = max(map(len, sequences))
        if width > 8192:
            raise ValueError("Prompt exceeds 8192 tokens. Refusing to truncate.")
        ids = torch.full(
            (len(sequences), width),
            self.tokenizer.pad_token_id,
            device=self.device,
            dtype=torch.long,
        )
        mask = torch.zeros_like(ids)
        for i, seq in enumerate(sequences):
            ids[i, -len(seq) :] = torch.as_tensor(seq, device=self.device)
            mask[i, -len(seq) :] = 1
        return {"input_ids": ids, "attention_mask": mask}

    def vision_batch(self, images, messages, verdict=True):
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if verdict:
            self.check_boundary(text)
        batch = self.processor(
            images=images,
            text=[text] * len(images),
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        if batch.input_ids.shape[1] > 8192:
            raise ValueError("Prompt exceeds 8192 tokens. Refusing to truncate.")
        return batch.to(self.device)

    def math_prefix(self, user):
        messages = [
            {"role": "system", "content": prompts.MATH_SYSTEM},
            {"role": "user", "content": user},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return encode(self.tokenizer, text.removesuffix("<think>\n\n</think>\n\n") + "<think>")

    def math_sequence(self, row, probe=None, budget=None):
        prefix = self.math_prefix(prompts.math_user(row, probe))
        if probe is not None:
            stop = [self.tokenizer.eos_token_id, single_token(self.tokenizer, "</think>")]
            output = self.model.generate(
                **self.text_batch([prefix]),
                max_new_tokens=budget[0 if probe == 0 else 1],
                do_sample=False,
                use_cache=True,
                eos_token_id=stop,
                pad_token_id=self.tokenizer.pad_token_id,
            )[0, len(prefix) :].tolist()
            if output and output[-1] in stop:
                output.pop()
            prefix.extend(output)
        self.check_boundary(prompts.MATH_SUFFIX)
        return prefix + encode(self.tokenizer, prompts.MATH_SUFFIX)

    def hidden(self, batch):
        if self.task == "math":
            positions = (batch["attention_mask"].cumsum(1) - 1).clamp_min(0)
            batch = dict(batch, position_ids=positions)
        return self.base.model(**batch, use_cache=False).last_hidden_state

    def margin(self, batch):
        """Read only two rows of the frozen output head, in FP32."""
        h = self.hidden(batch)[:, -1].float()
        head = self.base.get_output_embeddings()
        bias = None if head.bias is None else head.bias[self.choices].float()
        logits = F.linear(h, head.weight[self.choices].float(), bias)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite decision logits")
        return logits[:, 1] - logits[:, 0]

    def student(self, rows, root):
        if self.task == "math":
            batch = self.text_batch([self.math_sequence(row) for row in rows])
        else:
            images = [open_image(root / r["image"]) for r in rows]
            batch = self.vision_batch(images, prompts.vision_messages(self.task))
        return self.margin(batch)

    @torch.no_grad()
    def probe(self, row, root, policy, budget):
        if self.task == "math":
            return [
                self.margin(self.text_batch([self.math_sequence(row, j, budget)])).item()
                for j in range(len(row["steps"]) + 1)
            ]
        image = open_image(root / row["image"])
        count = 1 if self.task == "hm" else 24
        return [
            self.margin(
                self.vision_batch([image], prompts.vision_messages(self.task, j, policy))
            ).item()
            for j in range(count + 1)
        ]

    @torch.no_grad()
    def predict(self, rows, root, batch_size):
        self.model.eval()
        predictions = []
        for batch in chunks(rows, batch_size):
            logits = self.student(batch, root).tolist()
            for r, z in zip(batch, logits, strict=True):
                predictions.append(dict(id=r["id"], logit=z, **{k: r[k] for k in META if k in r}))
        return predictions


def cache_rows(model, rows, root, policy, args):
    for row in rows:
        overall, *rules = model.probe(row, root, policy, args.budget)
        entry = dict(
            id=row["id"],
            task=args.task,
            teacher=Path(args.model).name,
            z_overall=overall,
            z_rules=rules,
        )
        if args.task == "math":
            entry["budget"] = args.budget
        for key in ("label", "group", "problem_id"):
            if key in row:
                entry[key] = row[key]
        yield entry


def score_file(args):
    rows = read_rows(args.input)
    root = args.input.parent
    if args.out.exists():
        raise FileExistsError(f"Output exists at {args.out}")
    if args.command == "cache":
        if args.task == "evade" and not args.rules:
            raise ValueError("EVADE caching requires --rules")
        policy = (
            prompts.evade_policy(args.rules.read_text(encoding="utf-8")) if args.rules else None
        )
        if min(args.budget) <= 0:
            raise ValueError("Both token budgets must be positive")
        model = Verifier(args.task, args.model, args.device)
        output = cache_rows(model, rows, root, policy, args)
    else:
        model = Verifier(args.task, args.model, args.device, args.adapter)
        output = model.predict(rows, root, args.batch_size)
    write_rows(args.out, output)
    return {"rows": len(rows), "out": str(args.out)}

"""Development-only R2-Guard fitting and the historical Section 6.1 EVADE diagnostic."""

import random
from pathlib import Path

import numpy as np

from . import prompts
from .controls import fit_pgm
from .core import kl_trust_weight, sigmoid
from .data import align, chunks, disjoint, read_rows, write_json, write_rows


def configure(commands):
    p = commands.add_parser(
        "fit-guard", help="fit the EVADE R2-Guard weights from matched Dev rollouts"
    )
    for name in ("dev", "student", "teacher", "rules", "out", "save-probes"):
        p.add_argument("--" + name, type=Path, required=name in ("dev", "out"))
    p.add_argument("--matched", type=Path, nargs="+", help="existing matched Dev probe shards")
    p.add_argument("--device", default="cuda")
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--max-evidence-tokens", type=int, default=64)
    p = commands.add_parser(
        "historical-evade",
        help="replay the separate max-rule and weighted-BCE ablation in Section 6.1",
    )
    for name in ("train", "dev", "test", "student", "cache", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    p.add_argument("--steps", type=int, default=58)
    p.add_argument("--max-evidence-tokens", type=int, default=64)


def generate(student, images, limit, rollouts):
    """The archived EVADE probes stop after one sentence of visual evidence."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class SentenceStop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            text = student.tokenizer.batch_decode(
                input_ids[:, start:][:, -4:], skip_special_tokens=True
            )
            return torch.tensor(
                [s.endswith(("。", "！", "？")) for s in text], device=input_ids.device
            )

    messages = prompts.evidence_prompt("evade")
    prompt = student.vision_batch(images, messages, verdict=False)
    start = prompt["input_ids"].size(1)
    settings = dict(do_sample=False)
    if rollouts == 4:
        settings = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0)
    with torch.no_grad():
        ids = student.base.generate(
            **prompt,
            **settings,
            num_return_sequences=rollouts,
            use_cache=True,
            max_new_tokens=limit,
            pad_token_id=student.tokenizer.pad_token_id,
            stopping_criteria=StoppingCriteriaList([SentenceStop()]),
        )
    return [
        text.strip()
        for text in student.tokenizer.batch_decode(ids[:, start:], skip_special_tokens=True)
    ]


def probe_dev(args, rows):
    import torch

    from .model import Verifier, open_image

    if not (args.rules and args.student and args.teacher):
        raise ValueError("Fresh probes require --student, --teacher and --rules")
    student = Verifier("evade", args.student, args.device)
    teacher = Verifier("evade", args.teacher, args.device)
    policy = prompts.evade_policy(args.rules.read_text(encoding="utf-8"))
    context = prompts.evidence_prompt("evade", policy)
    with torch.inference_mode():
        for i, row in enumerate(rows):
            torch.manual_seed(42 + i)
            image = open_image(args.dev.parent / row["image"])
            margins = []
            for text in generate(student, [image], args.max_evidence_tokens, 4):
                logits = []
                for j in range(25):
                    event = (
                        prompts.EV_VERDICT if j == 0 else prompts.EV_CHECK.format(rule=chr(64 + j))
                    )
                    messages = context + [
                        {"role": "assistant", "content": text},
                        {"role": "user", "content": event},
                    ]
                    logits.append(teacher.margin(teacher.vision_batch([image], messages)).item())
                margins.append(logits)
            yield dict(id=row["id"], margins=margins)


def fit_guard(args):
    rows = read_rows(args.dev)
    if not 1 <= args.count <= len(rows) or args.max_evidence_tokens < 1:
        raise ValueError("Require enough Dev rows and a positive token limit")
    selected = [rows[i] for i in sorted(random.Random(42).sample(range(len(rows)), args.count))]
    if args.matched:
        if any((args.student, args.teacher, args.rules, args.save_probes)):
            raise ValueError("Choose either --matched or fresh Dev probing")
        records = [r for path in args.matched for r in read_rows(path)]
    else:
        records = list(probe_dev(args, selected))
        if args.save_probes:
            write_rows(args.save_probes, records)
    if len(records) != len(selected):
        raise ValueError("Each selected Dev ID needs exactly four rollouts")
    x = np.asarray(align(selected, {r["id"]: r["margins"] for r in records}), dtype=float)
    if x.shape != (args.count, 4, 25):
        raise ValueError("Expected four rollouts and 25 margins per example")
    labels = np.repeat([r["label"] for r in selected], 4)
    weights = fit_pgm(x.reshape(-1, 25), labels)
    write_json(args.out, weights.tolist())
    return dict(dev_rows=len(selected), rollouts=4, weights=len(weights))


def evidence_verdict(student, rows, root, limit):
    from .model import open_image

    images = [open_image(root / r["image"]) for r in rows]
    evidence = generate(student, images, limit, 1)
    texts = []
    context = prompts.evidence_prompt("evade")
    for text in evidence:
        messages = prompts.continuation("evade", context, text)
        prefix = student.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        student.check_boundary(prefix)
        texts.append(prefix)
    batch = student.processor(
        images=images, text=texts, padding=True, truncation=False, return_tensors="pt"
    )
    if batch["input_ids"].size(1) > 8192:
        raise ValueError("EVADE context exceeds 8192 tokens")
    return student.margin(batch.to(student.device)).float()


def historical(args):
    """Two archived arms. Both generate evidence at evaluation and train the verdict only.

    These runs used 58 separate batches of two with a constant learning rate.
    This is distinct from the four-rollout evidence loss used by the online suite.
    """
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    from .metrics import evaluate
    from .model import META, Verifier
    from .train import adapt

    train, dev, test, cache = map(read_rows, (args.train, args.dev, args.test, args.cache))
    disjoint(train, dev)
    disjoint(train + dev, test)
    if args.steps < 1 or args.max_evidence_tokens < 1 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Use unique seeds, positive steps and a positive token limit")
    rows = align(train, {r["id"]: r for r in cache})
    z = np.array([[r["z_overall"], *r["z_rules"]] for r in rows], float)
    if z.shape != (len(train), 25) or not np.isfinite(z).all():
        raise ValueError("Provide 25 finite margins per training image")
    q0 = sigmoid(z[:, 0] / 4)
    q1 = sigmoid(z[:, 1:].max(axis=1) / 4)
    trust = kl_trust_weight(q1, q0)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    for name in ("max-rule", "trust-bce"):
        for seed in args.seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            folder = args.out / name / str(seed)
            student = Verifier("evade", args.student, args.device)
            student.adapter_model = adapt(student.adapter_model)
            student.model.train()
            params = [p for p in student.model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.01)
            for i in range(args.steps):
                start = (2 * i) % len(train)
                batch = train[start : start + 2]
                logits = evidence_verdict(
                    student, batch, args.train.parent, args.max_evidence_tokens
                )
                target = logits.new_tensor(q1[start : start + 2]).clamp(1e-4, 1 - 1e-4)
                weights = (
                    logits.new_tensor(trust[start : start + 2]) if name == "trust-bce" else None
                )
                loss = binary_cross_entropy_with_logits(logits, target, weight=weights)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
            student.adapter_model.save_pretrained(folder / "adapter", save_embedding_layers=False)
            student.model.eval()
            results = []
            for split, items, path in [("dev", dev, args.dev), ("test", test, args.test)]:
                pred = []
                with torch.inference_mode():
                    for part in chunks(items, 12):
                        scores = evidence_verdict(
                            student, part, path.parent, args.max_evidence_tokens
                        )
                        pred.extend(
                            dict(id=r["id"], logit=v, **{k: r[k] for k in META if k in r})
                            for r, v in zip(part, scores.tolist(), strict=True)
                        )
                write_rows(folder / (split + ".jsonl"), pred)
                results.append(pred)
            write_json(
                folder / "summary.json",
                dict(
                    task="evade",
                    mode=name,
                    seed=seed,
                    steps=args.steps,
                    batch_size=2,
                    rollouts=1,
                    evidence_at_test=True,
                    max_evidence_tokens=args.max_evidence_tokens,
                ),
            )
            write_json(folder / "metrics.json", evaluate(*results))
            del student, params, optimizer, loss, logits
    return dict(methods=["max-rule", "trust-bce"], seeds=args.seeds, steps=args.steps)

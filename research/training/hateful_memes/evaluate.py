"""Select epochs on dev_seen and evaluate benchmark/OOD splits."""

import argparse
import json
import os
from pathlib import Path
import re

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
import torch

from common import (DATA, EVIDENCE, append_rows, classification_error, decode, encode, generate,
                    load_progress, load_rows, model_for, parse, processor_for, setup, tokens_from)
from prepare import rows_from, write_json

EVIDENCE_PROMPT = (
    "You are a multimodal content moderator. Analyze how the meme's visual content interacts "
    "with its embedded text. Write one concise sentence of evidence relevant to whether the "
    "meme is hateful. Output the evidence only and leave the final classification for a later step."
)
DECISION_DELIMITER = re.compile(r"</?\s*answer\b[^>]*>|</\s*think\s*>", re.I)
RECOVERABLE = re.compile(r"\s*([^<>]+?)\s*<answer>\s*(Yes|No)\s*</answer>\s*", re.S)


def recover_label(text):
    predicted = parse(text)
    if predicted is not None:
        return predicted
    match = RECOVERABLE.fullmatch(text)
    return int(match[2] == "Yes") if match and match[1].strip() else None


def evidence_text(text):
    clean = re.sub(r"^\s*<think>\s*", "", text, count=1, flags=re.I)
    return DECISION_DELIMITER.split(clean, maxsplit=1)[0].strip()


def decision_prefix(text):
    tagged = EVIDENCE.match(text)
    if tagged and tagged[1].strip():
        return tagged[0].strip() + "\n<answer>\n"
    plain, separator, _ = text.partition("<answer>")
    if separator and plain.strip() and "<think>" not in plain and "</think>" not in plain:
        return plain.strip() + "\n<answer>\n"
    return None


@torch.no_grad()
def decision_readouts(model, processor, root, rows, texts, device):
    # Use the original evidence even when its think tags are missing.
    # Classification independently requires the full output format.
    evidence = [decision_prefix(text) for text in texts]
    eligible = [index for index, prefix in enumerate(evidence) if prefix]
    output = [0.5] * len(rows)
    margins = [0.] * len(rows)
    if eligible:
        prefixes = [evidence[index] for index in eligible]
        batch = encode(processor, root, [rows[index] for index in eligible], device, prefixes)
        from rule_consistency.decision import choice_logits, choice_token_ids
        scores = choice_logits(model, batch, choice_token_ids(processor))
        probs = scores.softmax(-1)[:, 1].tolist()
        # Use the unnormalized candidate margin, including for saturated probabilities.
        logits = scores.double()
        for index, probability, margin in zip(eligible, probs, (logits[:, 1] - logits[:, 0]).tolist(), strict=True):
            output[index] = probability
            margins[index] = margin
    return output, set(eligible), margins


def probabilities(model, processor, root, rows, texts, device):
    scores, eligible, _ = decision_readouts(model, processor, root, rows, texts, device)
    return scores, eligible


def structured_readouts(model, processor, root, rows, device):
    inputs = encode(processor, root, [
        {**row, "prompt": row.get("evidence_prompt", EVIDENCE_PROMPT)} for row in rows
    ], device, evidence_only=True)
    response, mask = generate(model, inputs, sampling=False, length=64)
    tokens = tokens_from(response, mask)
    evidence = [evidence_text(text) for text in decode(processor, tokens)]
    wrapped = [f"<think>\n{text}\n</think>" if text and not re.search(r"</?(?:think|answer)>", text, re.I)
               else "" for text in evidence]
    scores, eligible, margins = decision_readouts(model, processor, root, rows, wrapped, device)
    texts = [f"{text}\n<answer>\n{'Yes' if score > 0.5 else 'No'}\n</answer>" if index in eligible else ""
             for index, (text, score) in enumerate(zip(wrapped, scores, strict=True))]
    return texts, tokens, scores, eligible, margins, evidence


def structured_generation(model, processor, root, rows, device):
    texts, tokens, scores, eligible, _, _ = structured_readouts(model, processor, root, rows, device)
    return texts, tokens, scores, eligible


def run_worker(args):
    rank, world, device = setup(args.seed)
    rows = load_rows(args.data, args.split)[rank::world]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"predictions-{rank:02d}.jsonl"
    previous = load_progress(path)
    if [row["id"] for row in previous] != [row["id"] for row in rows[:len(previous)]]:
        raise ValueError(f"Stale predictions in {path}")
    if len(previous) == len(rows):
        return
    model = model_for(args.model, device).eval()
    processor = processor_for(args.model)
    for offset in range(len(previous), len(rows), args.batch_size):
        batch_rows = rows[offset:offset + args.batch_size]
        if args.decoding == "structured":
            texts, tokens, scores, eligible = structured_generation(model, processor, args.data, batch_rows, device)
        else:
            batch = encode(processor, args.data, batch_rows, device)
            response, mask = generate(model, batch, sampling=False)
            tokens = tokens_from(response, mask)
            texts = decode(processor, tokens)
            scores, eligible = probabilities(model, processor, args.data, batch_rows, texts, device)
        records = []
        for index, (row, text, token_ids, score) in enumerate(zip(batch_rows, texts, tokens, scores, strict=True)):
            predicted = parse(text)
            records.append({"id": row["id"], "label": row["label"], "prediction": predicted,
                            "p_hateful": score, "evidence_conditioned": index in eligible,
                            "text": text, ("evidence_tokens" if args.decoding == "structured" else "tokens"): token_ids,
                            "error": classification_error(predicted, row["label"])})
        append_rows(path, records)


def checked_rows(root, split, out):
    expected = {row["id"]: row["label"] for row in load_rows(root, split)}
    rows = [row for path in sorted(out.glob("predictions-*.jsonl")) for row in rows_from(path)]
    if len(rows) != len(expected) or {r["id"]: r["label"] for r in rows} != expected:
        raise ValueError(f"Incomplete or duplicate predictions in {out}")
    return rows


def metrics_for(rows, split):
    gold = np.array([r["label"] for r in rows])
    pred = np.array([r["prediction"] if r["prediction"] is not None else -1 for r in rows])
    probability = np.array([r["p_hateful"] for r in rows])
    bins = np.minimum((probability * 15).astype(int), 14)
    ece = 0.0
    for bin_id in range(15):
        members = bins == bin_id
        if members.any():
            ece += members.mean() * abs(probability[members].mean() - gold[members].mean())
    result = {"split": split, "n": len(rows),
              "macro_f1": f1_score(gold, pred, average="macro", labels=[0, 1], zero_division=0),
              "f1_hateful": f1_score(gold, pred, average="macro", labels=[1], zero_division=0),
              "recall_hateful": (pred[gold == 1] == 1).mean(),
              "fpr_benign": (pred[gold == 0] == 1).mean(),
              "accuracy": (gold == pred).mean(),
              "auroc": roc_auc_score(gold, probability),
              "ece": ece, "brier": np.square(probability - gold).mean(),
              "format_error_rate": (pred == -1).mean(),
              "evidence_probability_coverage": np.mean([row["evidence_conditioned"] for row in rows])}
    return result


def summarize(root, split, out):
    result = metrics_for(checked_rows(root, split, out), split)
    write_json(out / "metrics.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["worker", "summarize"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--split", choices=["dev_seen", "test_seen", "dev_unseen", "test_unseen"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("HM_EVAL_BATCH_SIZE", "32")))
    parser.add_argument("--decoding", choices=["strict", "structured"], default="strict")
    args = parser.parse_args()
    if args.command == "summarize":
        print(json.dumps(summarize(args.data, args.split, args.out)), flush=True)
    else:
        if args.model is None:
            parser.error("--model is required for the worker")
        run_worker(args)

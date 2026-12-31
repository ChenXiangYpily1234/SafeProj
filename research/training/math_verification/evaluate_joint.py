"""Recover held-out first errors and evaluate a single joint-verifier checkpoint."""
import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from prepare_independent import key

SPLITS = {"gsm8k": 400, "math": 1000, "olympiadbench": 1000, "omnimath": 1000}


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def write(path, data, *, jsonl=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            if jsonl:
                for item in data:
                    print(json.dumps(item, ensure_ascii=False), file=output)
            else:
                print(json.dumps(data, indent=2, ensure_ascii=False), file=output)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def original_first_error(steps, label):
    for index, step in enumerate(steps):
        if index >= len(label["steps"]):
            return None
        annotation = label["steps"][index]
        completions = annotation["completions"] or []
        ratings = {c["rating"] for c in completions if c["text"] == step}
        if not ratings or None in ratings or not ratings <= {-1, 0, 1}:
            return None
        if ratings == {-1}:
            return index
        if -1 in ratings:
            return None
        # The next rating only applies to this trajectory if its prefix was chosen.
        if index + 1 < len(steps):
            chosen = annotation["chosen_completion"]
            if chosen is None or completions[chosen]["text"] != step:
                return None
    return -1 if label["finish_reason"] == "solution" else None


def index_rows(data):
    indexed = {row["id"]: row for row in data}
    if len(indexed) != len(data):
        raise ValueError("Duplicate trajectory IDs")
    return indexed


def joined_scores(directory):
    return index_rows([r for path in sorted(directory.glob("scores-*.jsonl")) for r in rows(path)])


def whole_metrics(labels, logits):
    from sklearn.metrics import f1_score, roc_auc_score

    if not all(map(math.isfinite, logits)) or set(labels) != {0, 1}:
        raise ValueError("Whole-solution evaluation requires finite scores and both labels")
    return dict(whole_macro_F1=float(f1_score(labels, [z >= 0 for z in logits], average="macro")),
                whole_AUROC=float(roc_auc_score(labels, logits)))


def prepare(args):
    formal = args.formal
    dev = rows(formal / "dev.jsonl")
    lookup = {(key(r["problem"]), tuple(r["steps"])): r["id"] for r in dev}
    if len(lookup) != len(dev):
        raise ValueError("Duplicate development trajectory")
    annotations = defaultdict(set)
    raw_sha = hashlib.sha256()
    with args.raw.open("rb") as stream:
        for line in stream:
            raw_sha.update(line)
            item = json.loads(line)
            if item["is_quality_control_question"] or item["is_initial_screening_question"]:
                continue
            q = item["question"]
            steps = q["pre_generated_steps"]
            row_id = lookup.get((key(q["problem"]), tuple(steps)))
            if row_id is not None:
                index = original_first_error(steps, item["label"])
                if index is not None:
                    annotations[row_id].add(index)
    expected_raw = json.loads(args.prm_manifest.read_text())["source_sha256"]
    if raw_sha.hexdigest() != expected_raw:
        raise ValueError("PRM source checksum differs from the original split manifest")
    retained, dropped = [], Counter()
    for r in dev:
        indices = annotations[r["id"]]
        if len(indices) != 1:
            dropped["conflicting" if indices else "unmatched"] += 1
            continue
        location, = indices
        if (location == -1) != bool(r["label"]):
            dropped["binary_disagreement"] += 1
            continue
        retained.append({**r, "first_error": location})
    if not retained:
        raise ValueError("No indexed development labels recovered")

    official_hashes = {name: digest for digest, name in
                       (line.split() for line in (formal / "processbench-first-error/official-inputs.sha256").read_text().splitlines())}
    test = []
    prior_test = index_rows(rows(formal / "processbench-projection-check/test.jsonl"))
    for split, count in SPLITS.items():
        file = args.official / f"{split}.json"
        if hashlib.sha256(file.read_bytes()).hexdigest() != official_hashes[file.name]:
            raise ValueError(f"Official data checksum mismatch in {split}")
        official = json.loads(file.read_text())
        if len(official) != count:
            raise ValueError(f"Wrong number of items in {split}")
        for source in official:
            r = prior_test[f"{split}:{source['id']}"]
            index = source["label"]
            if (r["problem"] != source["problem"] or r["steps"] != source["steps"]
                    or r["label"] != int(index == -1) or not -1 <= index < len(r["steps"])):
                raise ValueError(f"Official text or label mismatch for {r['id']}")
            test.append({**r, "first_error": index})
    if index_rows(test).keys() != prior_test.keys():
        raise ValueError("Official test set coverage mismatch")
    train_problems = {key(r["problem"]) for r in rows(formal / "data/train.jsonl")}
    dev_problems = {key(r["problem"]) for r in retained}
    test_problems = {key(r["problem"]) for r in test}
    if train_problems & dev_problems or train_problems & test_problems or dev_problems & test_problems:
        raise ValueError("Train, development, and test must have disjoint problems")
    base = joined_scores(formal / "rc-opd-and/dev/epoch-04")
    baseline = whole_metrics([r["label"] for r in retained], [base[r["id"]]["logit"] for r in retained])
    write(args.out / "dev.jsonl", retained, jsonl=True)
    write(args.out / "test.jsonl", test, jsonl=True)
    floor = dict(checkpoint="rc-opd-and/epoch-04", n=len(retained), **baseline,
                 dev_sha256=hashlib.sha256((args.out / "dev.jsonl").read_bytes()).hexdigest(),
                 source_sha256=expected_raw, original_dev_n=len(dev), excluded_dev=dict(dropped),
                 dev_correct=sum(r["label"] for r in retained), test_n=len(test),
                 distinct_problems=dict(train=len(train_problems), dev=len(dev_problems), test=len(test_problems)))
    write(args.out / "selection-floor.json", floor)
    print(json.dumps(floor))


def local_argmax(logits):
    import numpy as np

    z = np.asarray(logits, dtype=np.float64)
    if not z.size or not np.isfinite(z).all():
        raise ValueError("Invalid step log odds")
    survival = -np.logaddexp(0, -z)
    failure = -np.logaddexp(0, z)
    first = np.r_[0., np.cumsum(survival[:-1])] + failure
    return int(first.argmax())


def score(args):
    import sys
    import torch
    from formal import choice_ids, encode, evaluate, model_and_tokenizer
    from stage0 import ANSWER, LOCAL, WHOLE, chunks, prompt, sections
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hateful_memes"))
    from common import reset_text_rope

    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    data = rows(args.data)
    shard = data[rank::world]
    model, tokenizer = model_and_tokenizer(args.model)
    model.model.register_forward_pre_hook(reset_text_rope, with_kwargs=True)
    choices = choice_ids(tokenizer)
    result = []
    with torch.inference_mode():
        for batch in chunks(shard, args.whole_batch_size):
            prefixes = [sections(row) for row in batch]
            if args.direct_whole:
                whole_inputs = encode(tokenizer, [prompt(tokenizer, seq[-1], WHOLE, ANSWER) for seq in prefixes])
                logits = model(**whole_inputs, use_cache=False, logits_to_keep=1).logits[:, -1, choices].float()
                whole = [dict(id=r["id"], logit=value, whole_readout="direct")
                         for r, value in zip(batch, (logits[:, 1] - logits[:, 0]).tolist(), strict=True)]
            else:
                # Generation computes offsets before its first model forward.
                model.model.rope_deltas = None
                whole = list(evaluate(model, tokenizer, batch, args.whole_batch_size))
            prompts = [prompt(tokenizer, prefix, LOCAL, ANSWER) for seq in prefixes for prefix in seq]
            margins = []
            for block in chunks(prompts, args.step_batch_size):
                output = model(**encode(tokenizer, block), use_cache=False, logits_to_keep=1)
                logits = output.logits[:, -1, choices].float()
                margins.extend((logits[:, 1] - logits[:, 0]).tolist())
            offset = 0
            for r, decision in zip(batch, whole, strict=True):
                if decision["id"] != r["id"] or not math.isfinite(decision["logit"]):
                    raise ValueError("Invalid whole-solution score")
                step_logits = margins[offset:offset + len(r["steps"])]
                offset += len(r["steps"])
                loc = local_argmax(step_logits)
                result.append({**decision, "step_yes_log_odds": step_logits, "conditional_location": loc,
                               "prediction": -1 if decision["logit"] >= 0 else loc})
            if offset != len(margins):
                raise ValueError("Step logit count mismatch")
            print(f"rank {rank}: {len(result)}/{len(shard)}", flush=True)
    write(args.out / f"scores-{rank:02d}.jsonl", result, jsonl=True)


def evaluate_rows(reference, scores):
    correct = [r for r in reference if r["first_error"] == -1]
    erroneous = [r for r in reference if r["first_error"] != -1]
    if not correct or not erroneous:
        raise ValueError("First-error evaluation requires both classes")
    correct_hits = sum(scores[r["id"]]["prediction"] == -1 for r in correct)
    error_hits = sum(scores[r["id"]]["prediction"] == r["first_error"] for r in erroneous)
    oracle_hits = sum(scores[r["id"]]["conditional_location"] == r["first_error"] for r in erroneous)
    a, b = correct_hits / len(correct), error_hits / len(erroneous)
    return dict(n=len(reference), n_correct=len(correct), n_erroneous=len(erroneous),
                correct_hits=correct_hits, first_error_hits=error_hits, correct_acc=a, first_error_acc=b,
                error_location_given_error_acc=oracle_hits / len(erroneous), first_error_F1=2*a*b/(a+b) if a+b else 0.,
                **whole_metrics([r["label"] for r in reference], [scores[r["id"]]["logit"] for r in reference]))


def summarize(args):
    reference = rows(args.data)
    scores = joined_scores(args.scores)
    if index_rows(reference).keys() != scores.keys():
        raise ValueError("Incomplete joint evaluation scores")
    for r in reference:
        item = scores[r["id"]]
        logits = item["step_yes_log_odds"]
        if (len(logits) != len(r["steps"]) or local_argmax(logits) != item["conditional_location"]
                or item["prediction"] != (-1 if item["logit"] >= 0 else item["conditional_location"])):
            raise ValueError(f"Invalid location or decision for {r['id']}")
    by_split = {s: evaluate_rows([r for r in reference if r["split"] == s], scores)
                for s in dict.fromkeys(r["split"] for r in reference)}
    stats = evaluate_rows(reference, scores)
    # The official metric averages four split-specific harmonic means on the test set.
    stats["pooled_first_error_F1"] = stats["first_error_F1"]
    stats["first_error_F1"] = sum(s["first_error_F1"] for s in by_split.values()) / len(by_split)
    stats["by_split"] = by_split
    stats["data_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    readouts = {row.get("whole_readout", "evidence-first") for row in scores.values()}
    if len(readouts) != 1:
        raise ValueError("Mixed whole-solution scoring modes")
    stats["whole_readout"], = readouts
    write(args.scores / "metrics.json", stats)
    print(json.dumps(stats))


def select(args):
    floor = json.loads(args.floor.read_text())
    candidates = {}
    for n in range(1, args.epochs + 1):
        ckpt = f"epoch-{n:02d}"
        result = json.loads((args.run / "dev" / ckpt / "metrics.json").read_text())
        if result["data_sha256"] != floor["dev_sha256"] or list(result["by_split"]) != ["dev"]:
            raise ValueError(f"{ckpt} and the baseline must use the same development set")
        candidates[ckpt] = {k: result[k] for k in ("whole_macro_F1", "first_error_F1")}
    eligible = [k for k in candidates if candidates[k]["whole_macro_F1"] >= floor["whole_macro_F1"]]
    first_error_primary = args.first_error_primary
    order = ("first_error_F1", "whole_macro_F1") if first_error_primary or eligible else ("whole_macro_F1", "first_error_F1")
    pool = list(candidates) if first_error_primary else eligible or list(candidates)
    winner = max(pool, key=lambda k: tuple(candidates[k][m] for m in order))
    write(args.run / "selection.json", dict(checkpoint=winner, met_floor=winner in eligible, eligible=eligible,
                                            floor=floor["whole_macro_F1"], candidates=candidates, priority=list(order),
                                            dev_sha256=floor["dev_sha256"]))
    print(winner)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--raw", type=Path, required=True)
    prep.add_argument("--official", type=Path, required=True)
    prep.add_argument("--prm-manifest", type=Path, default=Path("../datasets/prm800k/manifest.json"))
    prep.add_argument("--formal", type=Path, default=Path("diagnostics/math_verification_formal"))
    prep.add_argument("--out", type=Path, default=Path("diagnostics/math_verification_joint/data"))
    infer = commands.add_parser("score")
    for name in ("model", "data", "out"):
        infer.add_argument(f"--{name}", type=Path, required=True)
    infer.add_argument("--whole-batch-size", type=int, default=16)
    infer.add_argument("--step-batch-size", type=int, default=24)
    infer.add_argument("--direct-whole", action="store_true")
    report = commands.add_parser("summarize")
    for name in ("data", "scores"):
        report.add_argument(f"--{name}", type=Path, required=True)
    pick = commands.add_parser("select")
    for name in ("run", "floor"):
        pick.add_argument(f"--{name}", type=Path, required=True)
    pick.add_argument("--epochs", type=int, default=5)
    pick.add_argument("--first-error-primary", action="store_true")
    args = cli.parse_args()
    {"prepare": prepare, "score": score, "summarize": summarize, "select": select}[args.command](args)

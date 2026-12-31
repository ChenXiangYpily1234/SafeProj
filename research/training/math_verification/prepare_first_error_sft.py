"""Recover verified PRM800K training labels without using held-out problems."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from evaluate_joint import original_first_error, rows, write
from prepare_independent import key


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare(args):
    train = rows(args.train)
    lookup = {(key(r["problem"]), tuple(r["steps"])): r["id"] for r in train}
    if len(lookup) != len(train) or len({r["id"] for r in train}) != len(train):
        raise ValueError("Duplicate training trajectories or IDs")
    train_problems = {problem for problem, _ in lookup}
    for path in (args.dev, args.test):
        if train_problems & {key(r["problem"]) for r in rows(path)}:
            raise ValueError(f"Train and holdout share problem text: {path}")
    source_hash = hashlib.sha256()
    labels = defaultdict(set)
    with args.raw.open("rb") as stream:
        for line in stream:
            source_hash.update(line)
            row = json.loads(line)
            if row["is_quality_control_question"] or row["is_initial_screening_question"]:
                continue
            question = row["question"]
            steps = question["pre_generated_steps"]
            row_id = lookup.get((key(question["problem"]), tuple(steps)))
            if row_id is None:
                continue
            index = original_first_error(steps, row["label"])
            if index is not None:
                labels[row_id].add(index)
    if source_hash.hexdigest() != json.loads(args.prm_manifest.read_text())["source_sha256"]:
        raise ValueError("Raw PRM800K data differs from the recorded source")
    kept, excluded = [], Counter()
    for row in train:
        locations = labels[row["id"]]
        if len(locations) != 1:
            excluded["conflicting" if locations else "unverified"] += 1
            continue
        first, = locations
        kept.append({**row, "first_error": first, "label": int(first == -1)})
    counts = Counter(r["label"] for r in kept)
    if set(counts) != {0, 1}:
        raise ValueError("The supervision needs both clean and erroneous training solutions")
    write(args.out / "train.jsonl", kept, jsonl=True)
    manifest = dict(source_sha256=source_hash.hexdigest(), pool_size=len(train), train_size=len(kept),
                    clean=counts[1], erroneous=counts[0], excluded=dict(excluded),
                    train_sha256=digest(args.out / "train.jsonl"), pool_sha256=digest(args.train),
                    dev_sha256=digest(args.dev), test_sha256=digest(args.test), training_labels="PRM800K")
    write(args.out / "manifest.json", manifest)
    print(json.dumps(manifest))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("train", "dev", "test", "raw", "prm-manifest", "out"):
        cli.add_argument(f"--{option}", type=Path, required=True)
    prepare(cli.parse_args())

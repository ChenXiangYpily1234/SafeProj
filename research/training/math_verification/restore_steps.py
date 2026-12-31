"""Restore original PRM800K step boundaries from the public phase-2 file."""
import argparse
import json
from pathlib import Path
from unicodedata import normalize


def key(problem, solution):
    return " ".join(normalize("NFC", problem).split()), solution


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split in ("dev", "train"):
        with (args.data / f"{split}.jsonl").open() as handle:
            splits[split] = [json.loads(line) for line in handle]
    needed = {key(row["problem"], row["solution"]) for rows in splits.values() for row in rows}
    matched = {}
    with args.raw.open() as handle:
        for line in handle:
            question = json.loads(line)["question"]
            steps = question["pre_generated_steps"]
            trajectory = key(question["problem"], "\n\n".join(steps))
            if trajectory in needed:
                matched.setdefault(trajectory, tuple(steps))
                if matched[trajectory] != tuple(steps):
                    raise ValueError("Ambiguous step boundaries for a matching trajectory")
    if needed - matched.keys():
        raise ValueError(f"Missing original steps for {len(needed - matched.keys())} trajectories")
    for split, rows in splits.items():
        with (args.out / f"{split}.jsonl").open("w") as handle:
            for row in rows:
                steps = matched[key(row["problem"], row["solution"])]
                handle.write(json.dumps({**row, "steps": steps}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "raw", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    main(parser.parse_args())

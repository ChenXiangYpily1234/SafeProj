"""Build a label-free PRM800K pool disjoint by problem from the main run and benchmarks."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from unicodedata import normalize


def key(s):
    return " ".join(normalize("NFC", s).split())


def main(args):
    blocked = set()
    for path in args.exclude:
        with path.open() as f:
            rows = json.load(f) if path.suffix == ".json" else map(json.loads, f)
            blocked.update(key(r["problem"]) for r in rows)
    groups = defaultdict(dict)
    with args.raw.open() as f:
        for line in f:
            q = json.loads(line)["question"]
            problem, steps = q["problem"], tuple(q["pre_generated_steps"])
            k = key(problem)
            if k not in blocked and steps:
                groups[k][steps] = problem
    rng = random.Random(42)
    candidates = [(problem, steps) for group in groups.values()
                  for steps, problem in group.items()]
    rows = rng.sample(candidates, 7462)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    with temp.open("w") as f:
        for i, (problem, steps) in enumerate(rows):
            f.write(json.dumps(dict(id=str(i), problem=problem, steps=steps)) + "\n")
    temp.replace(args.out)
    print(f"Independent train: {len(rows)} trajectories, {len({key(p) for p, _ in rows})} distinct problems")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--exclude", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())

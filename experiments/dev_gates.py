"""Build Table 13 from fifteen local Dev caches, in paper row order."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from safeproj.data import read_rows, write_json
from safeproj.export import write_table
from safeproj.paper import gate_report


@dataclass(frozen=True)
class Setting:
    cache: str
    task: str
    alpha: float | None = None

    @property
    def name(self):
        return self.cache if self.alpha is None else f"{self.cache}-a{self.alpha:.2f}"


def settings():
    return [
        Setting("hm-qwen25vl", "hm"),
        Setting("hm-qwen35", "hm"),
        Setting("hm-internvl3", "hm"),
        Setting("evade-qwen35", "evade", 0.75),
        Setting("evade-qwen35", "evade", 0.50),
        Setting("evade-internvl3-14b", "evade"),
        Setting("pb-512-512", "math"),
        Setting("pb-1024-512", "math"),
        Setting("hm-qwen3vl", "hm"),
        Setting("evade-qwen3vl", "evade"),
        Setting("evade-internvl3-8b", "evade"),
        Setting("evade-qwen25vl", "evade"),
        Setting("evade-internvl25", "evade"),
        Setting("pb-512-128", "math"),
        Setting("pb-128-512", "math"),
        Setting("pb-128-128", "math"),
    ]


def run(args):
    if args.plan:
        for spec in settings():
            print(spec.name, "  ", spec.cache + "/dev.jsonl")
        return
    if args.root is None or args.out is None:
        raise ValueError("Supply --root and --out to run the analysis")
    args.out.mkdir(parents=True, exist_ok=False)
    scores = {}
    table = []
    for spec in settings():
        rows = read_rows(args.root / spec.cache / "dev.jsonl")
        if any(r.get("task", spec.task) != spec.task for r in rows):
            raise ValueError("Mismatched Dev task for " + spec.name)
        if spec.task == "math":
            budget = [int(x) for x in spec.cache.split("-")[1:]]
            if any(r.get("budget", budget) != budget for r in rows):
                raise ValueError("Mismatched Dev budget for " + spec.name)
        result = gate_report(rows, spec.task, draws=args.draws, alpha=spec.alpha, tail=args.tail)
        scores[spec.name] = result
        write_json(args.out / (spec.name + ".json"), result)
        flat = {k: v for k, v in result.items() if k != "stability"}
        table.append(dict(setting=spec.name, **flat, **result.get("stability", {})))
    write_table(args.out / "table13.csv", table)
    if args.plots:
        from safeproj.plots import render

        keys = ("pb-128-512", "evade-qwen3vl", "hm-qwen3vl", "pb-512-512", "hm-qwen35")
        render(args.out, {}, {k: scores[k] for k in keys}, {}, {}, curve="pb-512-512")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--plots", action="store_true")
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--tail", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()

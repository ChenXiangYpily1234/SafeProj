"""Command-line entry points. Compilation needs only NumPy."""

import argparse
import json
from pathlib import Path

from .data import read_rows, write_json
from .targets import MODES, TASKS, compile_targets


def parser():
    root = argparse.ArgumentParser(
        prog="safeproj", description="Gated projection for knowledge distillation"
    )
    commands = root.add_subparsers(dest="command", required=True)
    p = commands.add_parser("compile", help="fit a Dev gate and freeze training targets")
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--train", type=Path, required=True, help="training margins")
    p.add_argument("--dev", type=Path, required=True, help="Dev margins and binary labels")
    p.add_argument("--mode", choices=MODES, default="tier")
    p.add_argument("--temperature", type=float)
    p.add_argument("--alpha", type=float)
    p.add_argument("--out", type=Path, required=True, help="new JSON file")
    p = commands.add_parser("evaluate", help="apply Dev thresholds and score one test split")
    p.add_argument("--dev", type=Path, required=True, help="labeled Dev predictions")
    p.add_argument("--test", type=Path, required=True, help="labeled test predictions")
    p.add_argument("--targets", type=Path, help="compiled targets for Dev risk decomposition")
    for action, help_text in [
        ("cache", "query a frozen teacher serially"),
        ("predict", "score with a single student forward pass"),
        ("train", "distill fixed targets into a LoRA student"),
    ]:
        p = commands.add_parser(action, help=help_text)
        p.add_argument("--task", choices=TASKS, required=True)
        p.add_argument("--model", type=Path, required=True, help="local base model")
        p.add_argument("--device", default="cuda")
        if action == "train":
            p.add_argument("--train", type=Path, required=True)
            p.add_argument("--dev", type=Path, required=True)
            p.add_argument("--targets", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True, help="new run directory")
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--batch-size", type=int, help="effective batch size")
            p.add_argument("--micro-batch", type=int, default=2)
            p.add_argument("--epochs", type=int)
            p.add_argument("--warmup", type=int, help="warmup updates")
            p.add_argument("--opcd-teacher", type=Path, help="enable four online rollouts")
            p.add_argument("--rules", type=Path, help="EVADE teacher context for OPCD")
            p.add_argument("--kl-trust", action="store_true", help="discount evidence only")
            p.add_argument("--evidence-weight", type=float, default=0.5)
            p.add_argument("--max-evidence-tokens", type=int, default=64)
            continue
        p.add_argument("--input", type=Path, required=True, help="JSON or JSONL manifest")
        p.add_argument("--out", type=Path, required=True, help="new JSONL file")
        if action == "cache":
            p.add_argument("--rules", type=Path, help="EVADE policy file (A through X)")
            p.add_argument("--budget", type=int, nargs=2, default=[512, 512], metavar=("H", "L"))
        else:
            p.add_argument("--adapter", type=Path, help="local LoRA adapter")
            p.add_argument("--batch-size", type=int, default=2)
    return root


def run(args):
    if args.command == "train":
        from .train import train

        return train(args)

    if args.command in {"cache", "predict"}:
        from .model import score_file

        return score_file(args)

    if args.command == "evaluate":
        from .metrics import evaluate

        targets = json.loads(args.targets.read_text(encoding="utf-8")) if args.targets else None
        return evaluate(
            read_rows(args.dev), read_rows(args.test), targets["dev_targets"] if targets else None
        )

    if args.command == "compile":
        result = compile_targets(
            read_rows(args.train),
            read_rows(args.dev),
            args.task,
            args.mode,
            args.temperature,
            args.alpha,
        )
        write_json(args.out, result)
        return {k: result[k] for k in ("task", "temperature", "alpha", "mode", "rho", "gate")}


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        result = run(args)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        cli.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

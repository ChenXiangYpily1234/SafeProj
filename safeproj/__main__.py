"""Command-line entry points. Compilation needs only NumPy."""

import argparse
import json
import os
from pathlib import Path

from . import analysis_cli, evade, export, imports, suite
from .controls import DYNAMIC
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
    p.add_argument("--weights", type=Path, help="EVADE R2-Guard weights as a JSON array")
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
        p.add_argument(
            "--internvl", action="store_true", help="execute the supplied local InternVL model code"
        )
        if action == "train":
            p.add_argument("--train", type=Path, required=True)
            p.add_argument("--dev", type=Path, required=True)
            p.add_argument("--targets", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True, help="new run directory")
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--batch-size", type=int, help="effective batch size")
            p.add_argument("--micro-batch", type=int, default=2)
            p.add_argument("--epochs", type=int)
            p.add_argument("--schedule", choices=("cosine", "constant"), default="cosine")
            p.add_argument("--warmup", type=int, help="warmup updates")
            p.add_argument("--opcd-teacher", type=Path, help="enable four online rollouts")
            p.add_argument("--rules", type=Path, help="EVADE teacher context for OPCD")
            p.add_argument(
                "--vanilla-opcd",
                action="store_true",
                help="use the task-specific Figure 5 baseline",
            )
            p.add_argument("--kl-trust", action="store_true", help="discount evidence only")
            p.add_argument(
                "--evidence-weight", type=float, help="default 0.5 for math or 0.7 for vision"
            )
            p.add_argument(
                "--max-evidence-tokens", type=int, help="default 128 for HM, 64 otherwise"
            )
            continue
        p.add_argument("--input", type=Path, required=True, help="JSON or JSONL manifest")
        p.add_argument("--out", type=Path, required=True, help="new JSONL file")
        if action == "cache":
            p.add_argument(
                "--llama-short", action="store_true", help="Table 4 Llama family 128/128 prompt"
            )
            p.add_argument("--rank", type=int, default=0)
            p.add_argument("--shards", type=int, default=1)
            p.add_argument(
                "--verdict-only",
                action="store_true",
                help="omit rule probes for Raw KD and binary competitors",
            )
            p.add_argument(
                "--purpose", choices=("direct", "opcd"), help="tag an independently generated cache"
            )
            p.add_argument(
                "--hm-baselines", action="store_true", help="also cache both historical HM probes"
            )
            p.add_argument("--rules", type=Path, help="EVADE policy file (A through X)")
            p.add_argument("--budget", type=int, nargs=2, default=[512, 512], metavar=("H", "L"))
        else:
            p.add_argument("--adapter", type=Path, help="local LoRA adapter")
            p.add_argument("--batch-size", type=int, default=2)
    p = commands.add_parser(
        "profile", help="measure deployment, teacher caching or shared-prefix drift"
    )
    p.add_argument("--kind", choices=["latency", "cache", "prefix"], required=True)
    p.add_argument("--task", choices=TASKS, required=True)
    for key in ("model", "input", "out", "adapter", "rules"):
        p.add_argument("--" + key, type=Path, required=key in ("model", "input", "out"))
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--internvl", action="store_true", help="execute the supplied local InternVL model code"
    )
    p.add_argument("--budget", type=int, nargs=2, default=[512, 512])
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--verdict-only", action="store_true")
    p.add_argument(
        "--repair", action="store_true", help="recompute serial scores and repair mismatches"
    )
    p = commands.add_parser("candidates", help="generate a fixed MATH-500 pool")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--math500", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--out", type=Path, required=True)
    from .prepare import configure

    configure(commands)
    analysis_cli.configure(commands)
    suite.configure(commands)
    imports.configure(commands)
    export.configure(commands)
    evade.configure(commands)
    return root


def run(args):
    if args.command == "fit-guard":
        return evade.fit_guard(args)
    if args.command == "historical-evade":
        return evade.historical(args)
    if args.command == "export":
        return export.export(args)
    if args.command == "profile":
        from .profile import profile

        return profile(args)
    if args.command in ("import-scores", "import-cache"):
        return imports.convert(args)
    if args.command == "suite":
        return suite.suite(args)
    if args.command in analysis_cli.COMMANDS:
        return analysis_cli.analyze(args)
    if args.command == "prepare":
        from .prepare import prepare

        return prepare(args)
    if args.command == "candidates":
        from .candidates import generate

        return generate(args)

    if args.command == "train":
        from .train import train

        return train(args)

    if args.command in {"cache", "predict"}:
        from .model import score_file

        return score_file(args)

    if args.command == "evaluate":
        from .metrics import evaluate

        targets = json.loads(args.targets.read_text(encoding="utf-8")) if args.targets else None
        if targets and targets["mode"] in DYNAMIC:
            raise ValueError("A dynamic loss does not provide a fixed Dev target")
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
            weights=json.loads(args.weights.read_text(encoding="utf-8")) if args.weights else None,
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
    if int(os.environ.get("RANK", 0)) == 0:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

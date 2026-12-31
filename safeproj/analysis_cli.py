"""CLI for aggregate results. Heavy dependencies are imported only when needed."""

from pathlib import Path

from .data import read_rows, write_json
from .targets import TASKS

COMMANDS = (
    "study",
    "gate",
    "solver-check",
    "decompose",
    "checkpoint",
    "macro",
    "paired-macro",
    "holm",
)


def configure(commands):
    for task, help_text in zip(
        COMMANDS,
        [
            "aggregate per-seed predictions and paired intervals",
            "audit a labeled Dev cache, including tier stability",
            "compare projection to independent branch-wise bisection",
            "compute Dev risk changes for Fig. 4",
            "leave-one-problem-out checkpoint analysis",
            "calculate equally weighted task means",
            "paired cluster bootstrap of mean Brier reduction",
            "adjust one planned family spanning multiple reports",
        ],
        strict=True,
    ):
        p = commands.add_parser(task, help=help_text)
        p.add_argument("--out", type=Path, required=True)
        if task in ("study", "gate", "solver-check", "decompose"):
            p.add_argument("--task", choices=TASKS, required=True)
        if task in ("gate", "solver-check"):
            p.add_argument("--input", type=Path, required=True)
            p.add_argument("--temperature", type=float)
            p.add_argument("--alpha", type=float)
        if task in ("study", "decompose", "checkpoint"):
            p.add_argument("--root", type=Path, required=True)
        if task in ("study", "decompose", "paired-macro"):
            p.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
        if task in ("study", "gate", "decompose", "paired-macro"):
            p.add_argument("--draws", type=int, default=10000)
        if task in ("study", "paired-macro", "holm"):
            p.add_argument("--slots", type=int)
        if task in ("study", "paired-macro"):
            p.add_argument("--methods", nargs="+", required=True)
        if task in ("study", "paired-macro", "macro", "decompose"):
            p.add_argument("--reference", default="tier")
        if task in ("macro", "decompose"):
            p.add_argument("--baseline", default="raw")
        if task in ("macro", "holm"):
            p.add_argument("--reports", nargs="+", type=Path, required=True)
        if task == "holm":
            p.add_argument(
                "--field", choices=["paired", "conditional", "comparisons"], default="paired"
            )
        if task == "paired-macro":
            p.add_argument(
                "--experiment", nargs=2, action="append", metavar=("TASK", "ROOT"), required=True
            )
        if task == "study":
            p.add_argument("--split", default="test")
            p.add_argument("--content", action="store_true", help="label-stratified image groups")
        if task == "gate":
            p.add_argument("--tail", action="store_true", help="add both worst-k-of-B gates")


def analyze(args):
    import json

    from . import paper
    from .statistics import holm

    cmd = args.command
    if cmd == "study":
        results = paper.study(
            args.root,
            args.task,
            args.methods,
            args.seeds,
            args.reference,
            args.draws,
            split=args.split,
            content=args.content,
            slots=args.slots,
        )
    elif cmd == "gate":
        results = paper.gate_report(
            read_rows(args.input),
            args.task,
            draws=args.draws,
            temperature=args.temperature,
            alpha=args.alpha,
            tail=args.tail,
        )
    elif cmd == "solver-check":
        from .solver_check import verify

        results = verify(read_rows(args.input), args.task, args.temperature, args.alpha)
    elif cmd == "decompose":
        results = paper.dev_contrast(
            args.root, args.task, args.reference, args.baseline, args.seeds, args.draws
        )
    elif cmd == "checkpoint":
        results = paper.checkpoint_report(args.root)
    elif cmd == "paired-macro":
        if any(t not in TASKS for t, _ in args.experiment):
            raise ValueError("Unknown task")
        results = paper.paired_macro(
            args.experiment, args.methods, args.seeds, args.reference, args.draws, args.slots
        )
    else:
        reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.reports]
        if cmd == "macro":
            results = paper.task_average(reports, args.reference, args.baseline)
        else:
            results = [
                dict(r, report=path.stem)
                for path, j in zip(args.reports, reports, strict=True)
                for r in j[args.field]
            ]
            for r, p in zip(results, holm([r["p"] for r in results], args.slots), strict=True):
                r["p_holm"] = p
    write_json(args.out, results)
    return results

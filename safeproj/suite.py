"""Run one task, teacher and budget at a time. Each method has its own ID-aligned output."""

import gc
import json
import os
import shutil
from argparse import Namespace
from pathlib import Path

from .controls import DYNAMIC
from .data import align, disjoint, read_rows, write_json, write_rows
from .targets import MODES, TASKS, compile_targets

REFERENCES = ("zero-shot", "teacher")
ONLINE = {
    "vanilla-opcd": "raw",
    "safeproj-opcd": "tier",
    "kltrust-opcd": "tier",
    "full-opcd": "full",
}
PRESETS = ("paper", "direct", "fixed", "online", "transfer", "controls", "continuous")


def methods_for(preset, task):
    if preset == "paper":
        main = methods_for("direct", task)
        main.insert(main.index("full"), "half")
        if task == "math":
            main.extend(["min-step", "logit-mix", "half-logit-mix"])
        return main
    rule = "noisy-or-legacy" if task == "evade" else "product-and"
    return {
        "direct": [
            *REFERENCES,
            "raw",
            "amid",
            "csd",
            "aed",
            "veto-raw",
            "r2-guard",
            rule,
            "full",
            "tier",
        ],
        "fixed": ["raw", "half", "full", "tier"],
        "online": ["vanilla-opcd", "safeproj-opcd", "kltrust-opcd"],
        "transfer": [
            *REFERENCES,
            "raw",
            "r2-guard",
            "min-step" if task == "math" else "veto-raw",
            rule,
            "tier",
        ],
        "controls": ["raw", "half", "logit-mix", "half-logit-mix"]
        + ([] if task == "hm" else ["p1", "p3"]),
        "continuous": ["raw", "full", "direct", "proximal", "tail800", "tail10000"],
    }[preset]


def hm_warmup(method, unseen):
    """Endpoint runs on unseen and K=4 use the original six-step warmup."""
    return 6 if method in ONLINE or (unseen and method in ("raw", "full", "tier")) else 10


def transfer_margins(train, dev):
    """Use only the 25 original Train margins to set the scale of both splits."""
    from .imports import match_scale

    if any(r.get("scaled") for rows in (train, dev) for r in rows):
        raise ValueError("Teacher margins are already scaled")
    return match_scale(train, train), match_scale(train, dev)


def configure(commands):
    p = commands.add_parser("suite", help="run a paper training and evaluation matrix")
    p.add_argument("--task", choices=TASKS, required=True)
    methods = p.add_mutually_exclusive_group()
    methods.add_argument("--preset", choices=PRESETS, default="direct")
    methods.add_argument("--methods", choices=(*REFERENCES, *MODES, *ONLINE), nargs="+")
    p.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    p.add_argument("--plan", action="store_true", help="print methods without reading any files")
    for option in (
        "train",
        "dev",
        "test",
        "cache",
        "student",
        "teacher",
        "rules",
        "weights",
        "out",
    ):
        p.add_argument("--" + option, type=Path)
    p.add_argument("--internvl", action="store_true", help="execute local InternVL model code")
    p.add_argument("--device", default="cuda")
    p.add_argument("--alpha", type=float)
    p.add_argument("--temperature", type=float)
    p.add_argument("--warmup", type=int)
    p.add_argument("--hm-unseen", action="store_true", help="use the HM unseen training schedule")
    p.add_argument("--epochs", type=int)
    p.add_argument("--schedule", choices=("cosine", "constant"), default="cosine")
    p.add_argument(
        "--match-rule-scale",
        action="store_true",
        help="EVADE transfer with Train-only rule normalization",
    )
    p.add_argument("--batch-size", type=int)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--max-evidence-tokens", type=int)
    p.add_argument("--evidence-weight", type=float)


def reuse_fixed(root, bundle, seed, warmup):
    """Share a completed fixed arm only within this fresh suite and the same seed."""
    match = {0.0: "raw", 0.5: "half", 1.0: "full"}.get(bundle["rho"])
    if not match or bundle["mode"] != "tier":
        return False
    folder = root / match / str(seed)
    if not (folder / "metrics.json").is_file():
        return False
    previous = json.loads((root / "targets" / (match + ".json")).read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if (warmup is not None and summary["warmup"] != warmup) or summary["seed"] != seed:
        return False
    if any(previous[k] != bundle[k] for k in ("targets", "dev_targets")):
        return False
    dest = root / "tier" / str(seed)
    shutil.copytree(folder, dest, ignore=shutil.ignore_patterns("summary.json"))
    summary.update(mode="tier", reused_from=match)
    write_json(dest / "summary.json", summary)
    return True


def suite(args):
    methods = args.methods or methods_for(args.preset, args.task)
    plan = dict(task=args.task, methods=methods, seeds=args.seeds)
    if len(set(methods)) != len(methods) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate method or seed")
    if args.plan:
        return plan
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        raise ValueError("Use torchrun with the train subcommand")
    for name in ("train", "dev", "test", "out", "student", "cache"):
        if getattr(args, name) is None:
            raise ValueError(f"Running this suite requires --{name}")
    if ("teacher" in methods or any(k in ONLINE for k in methods)) and args.teacher is None:
        raise ValueError("Supply --teacher for references or online distillation")
    if (
        args.task == "math"
        and any(k in ONLINE for k in methods)
        and any(k in MODES for k in methods)
    ):
        raise ValueError("Use separate Direct-KD and online math caches")
    if args.hm_unseen and args.task != "hm":
        raise ValueError("--hm-unseen is specific to HM")
    from .metrics import evaluate
    from .model import Verifier
    from .train import train

    rows, dev, test = (read_rows(path) for path in (args.train, args.dev, args.test))
    disjoint(rows, dev)
    disjoint(rows + dev, test)
    margins = [read_rows(args.cache / (part + ".jsonl")) for part in ("train", "dev")]
    align(rows, {r["id"]: r for r in margins[0]})
    gold = align(dev, {r["id"]: r["label"] for r in margins[1]})
    if gold != [r["label"] for r in dev]:
        raise ValueError("Dev labels differ between the cache and manifest")
    if args.match_rule_scale:
        if args.task != "evade":
            raise ValueError("Rule normalization is specific to EVADE transfer")
        margins = transfer_margins(*margins)
    if args.task == "math" and any(k in ONLINE for k in methods):
        if any(r.get("purpose") != "opcd" for part in margins for r in part):
            raise ValueError("Figure 5 requires a separate math cache tagged --purpose opcd")
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "plan.json", plan)
    for name in methods:
        if name in REFERENCES:
            continue
        weights = (
            json.loads(args.weights.read_text()) if name == "r2-guard" and args.weights else None
        )
        bundle = compile_targets(
            *margins,
            args.task,
            ONLINE.get(name, name),
            args.temperature,
            args.alpha,
            weights=weights,
        )
        write_json(args.out / "targets" / (name + ".json"), bundle)
    for name in methods:
        fixed = name in REFERENCES
        for seed in args.seeds[:1] if fixed else args.seeds:
            run = args.out / name / str(seed)
            base = args.teacher if name == "teacher" else args.student
            targets = None
            if fixed:
                run.mkdir(parents=True)
                adapter = None
            else:
                target = args.out / "targets" / (name + ".json")
                warmup = args.warmup
                if args.task == "hm" and warmup is None:
                    warmup = hm_warmup(name, args.hm_unseen)
                if name == "tier" and reuse_fixed(
                    args.out,
                    json.loads(target.read_text(encoding="utf-8")),
                    seed,
                    0 if args.schedule == "constant" else warmup,
                ):
                    continue
                cfg = vars(args) | dict(
                    model=base,
                    seed=seed,
                    out=run,
                    targets=target,
                    warmup=warmup,
                    vanilla_opcd=name == "vanilla-opcd",
                    opcd_teacher=args.teacher if name in ONLINE else None,
                    kl_trust=name == "kltrust-opcd",
                )
                train(Namespace(**cfg))
                gc.collect()
                adapter = run / "adapter"
                if name not in DYNAMIC and name != "vanilla-opcd":
                    targets = json.loads(target.read_text())["dev_targets"]
            model = Verifier(args.task, base, args.device, adapter, internvl=args.internvl)
            if fixed:
                write_rows(run / "dev.jsonl", model.predict(dev, args.dev.parent, args.micro_batch))
            preds = model.predict(test, args.test.parent, args.micro_batch)
            write_rows(run / "test.jsonl", preds)
            write_json(run / "metrics.json", evaluate(read_rows(run / "dev.jsonl"), preds, targets))
            del model
            gc.collect()
    return plan

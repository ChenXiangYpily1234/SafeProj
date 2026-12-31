"""Rebuild the main score tables from local runs. No training or model loading."""

import argparse
import json
from pathlib import Path

from safeproj.data import write_json
from safeproj.export import write_table
from safeproj.paper import dev_contrast, paired_macro, study, task_average
from safeproj.statistics import holm

FIXED = ["raw", "half", "full", "tier"]
COMPETITORS = ["amid", "csd", "aed", "veto-raw"]


def interval_row(name, result):
    row = dict(setting=name, **result)
    row["lo"], row["hi"] = row.pop("ci")
    return row


def summarize(args):
    if args.draws < 0:
        raise ValueError("Use zero to skip bootstrapping")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    splits = {
        "HM seen": ("hm", args.hm),
        "EVADE": ("evade", args.evade),
        "PB 128/128": ("math", args.pb128),
        "PB 512/512": ("math", args.pb512),
    }
    if args.unseen:
        splits["HM unseen"] = ("hm", args.unseen)
    studies = {}
    risks = {}
    t2, t3, t9, t10, t17, t18, t19, seeds = [], [], [], [], [], [], [], []
    for name, (task, root) in splits.items():
        plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
        if plan["task"] != task:
            raise ValueError(f"Wrong task in {name} plan")
        methods = plan["methods"]
        main = name != "PB 128/128"
        if not set(FIXED).issubset(methods) or (main and not set(COMPETITORS).issubset(methods)):
            raise ValueError(
                "Use the paper preset for main splits and fixed or paper for PB 128/128"
            )
        report = study(root, task, methods, args.seeds, "tier", draws=0)
        studies[name] = report
        write_json(out / (name.replace("/", "-").replace(" ", "-") + ".json"), report)
        for method, values in report["methods"].items():
            tag = dict(setting=name, method=method)
            metrics = values["mean"]
            seeds.extend(dict(**tag, seed=seed, **v) for seed, v in values["per_seed"].items())
            scores = {k: metrics[k] for k in ("auroc", "accuracy", "macro_f1", "brier")}
            if main and method not in ("half", "min-step", "logit-mix", "half-logit-mix"):
                t2.append(dict(**tag, **scores))
                t10.append(
                    dict(**tag, ece=metrics["ece"], **{k + "_sd": values["sd"][k] for k in scores})
                )
                t17.append(
                    dict(
                        **tag,
                        **{
                            k: metrics[k]
                            for k in ("ap", "accuracy_05", "macro_f1_05", "accuracy", "macro_f1")
                        },
                    )
                )
            if name != "HM unseen" and method in FIXED:
                t3.append(
                    dict(
                        **tag,
                        **scores,
                        **{
                            k: metrics[k]
                            for k in ("conditional_auroc", "excluded_auroc", "reject", "retain")
                            if k in metrics
                        },
                    )
                )
            if task == "math" and "conditional_auroc" in metrics:
                t18.append(dict(**tag, **metrics, conditional_sd=values["sd"]["conditional_auroc"]))
        if main and args.draws:
            matched = study(
                root, task, ["tier", *COMPETITORS], args.seeds, "tier", draws=args.draws
            )
            t9.extend(interval_row(name, r) for r in matched["paired"])
        if (
            task == "math"
            and args.draws
            and "conditional_auroc" in report["methods"]["raw"]["mean"]
        ):
            ref, other = ("full", "half") if name == "PB 128/128" else ("half", "full")
            matched = study(root, task, [ref, "raw", other], args.seeds, ref, draws=args.draws)
            for r in matched["conditional"]:
                row = interval_row(name, r)
                x, y = (report["methods"][k]["mean"] for k in (ref, r["competitor"]))
                for k in x.keys() & y.keys():
                    if k.startswith("auroc_") or k == "excluded_auroc":
                        row["delta_" + k] = x[k] - y[k]
                t19.append(row)
        if name != "HM unseen":
            for m in ["full", "half"] if name == "PB 512/512" else ["full"]:
                risks[f"{name} / {m}"] = dev_contrast(root, task, m, "raw", args.seeds, args.draws)
    if t19:
        if len(t19) != 4:
            raise ValueError("Table 19 needs answer flags for both math budgets")
        for row, p in zip(t19, holm([r["p"] for r in t19]), strict=True):
            row["p_holm"] = p
    for number, rows in [(2, t2), (3, t3), (9, t9), (10, t10), (17, t17), (18, t18), (19, t19)]:
        write_table(out / f"table{number}.csv", rows)
    write_table(out / "seeds.csv", seeds)
    write_table(out / "figure4.csv", [dict(setting=name, **r) for name, r in risks.items()])
    main = ["HM seen", "EVADE", "PB 512/512"]
    reports = [studies[k] for k in main]
    macro = task_average(reports, "tier", "raw")
    for baseline in ["half", "full"]:
        macro[baseline] = task_average(reports, "tier", baseline)[baseline]
    if args.draws:
        macro["paired"] = paired_macro(
            [splits[k] for k in main], FIXED, args.seeds, "tier", args.draws
        )
    write_json(out / "macro.json", macro)
    if args.plots:
        from safeproj.plots import render

        render(out, {k: studies[k] for k in main}, {}, risks, {})
    return macro


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("hm", "unseen", "evade", "pb128", "pb512", "out"):
        p.add_argument("--" + key, type=Path, required=key != "unseen")
    p.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--plots", action="store_true")
    print(json.dumps(summarize(p.parse_args()), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

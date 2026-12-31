"""Export a flat set of metric tables and optional manuscript plots."""

import csv
import json
from pathlib import Path


def configure(commands):
    p = commands.add_parser("export", help="write CSV tables and optional SVG plots from reports")
    for key in ("study", "gate", "risk", "cost"):
        p.add_argument(
            "--" + key, nargs=2, action="append", default=[], metavar=("LABEL", "REPORT")
        )
    p.add_argument("--plots", action="store_true")
    p.add_argument("--out", type=Path, required=True)


def write_table(path, rows):
    if not rows:
        return
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)


def export(args):
    def read(pairs):
        records = {name: json.loads(Path(path).read_text(encoding="utf-8")) for name, path in pairs}
        if len(records) != len(pairs):
            raise ValueError("Use distinct labels within each report type")
        return records

    studies, gates, risks, costs = map(read, (args.study, args.gate, args.risk, args.cost))
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    means = []
    deviations = []
    seeds = []
    comparisons = []
    for label, report in studies.items():
        for method, r in report["methods"].items():
            tags = dict(setting=label, task=report["task"], method=method)
            means.append({**tags, **r["mean"]})
            deviations.append({**tags, **r["sd"]})
            seeds.extend(dict(**tags, seed=s, **values) for s, values in r["per_seed"].items())
        for block in ("paired", "conditional"):
            for r in report.get(block, []):
                pair = dict(setting=label, **r)
                pair["lo"], pair["hi"] = pair.pop("ci")
                comparisons.append(pair)
    for file, values in (
        ("means", means),
        ("sd", deviations),
        ("seeds", seeds),
        ("comparisons", comparisons),
    ):
        write_table(out / (file + ".csv"), values)
    for key, records in (("gates", gates), ("risk", risks), ("cost", costs)):
        rows = []
        for setting, d in records.items():
            row = dict(setting=setting)
            for k, v in d.items():
                if isinstance(v, dict):
                    row.update({k + "_" + name: x for name, x in v.items()})
                elif isinstance(v, list):
                    row.update({k + "_" + str(j): x for j, x in enumerate(v)})
                else:
                    row[k] = v
            rows.append(row)
        write_table(out / (key + ".csv"), rows)
    if args.plots:
        from .plots import render

        render(out, studies, gates, risks, costs)
    return dict(files=sorted(f.name for f in out.iterdir()))

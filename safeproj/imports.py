"""Convert historical score files to the portable schema. Always join with the split manifest."""

import csv
from pathlib import Path

import numpy as np

from .data import align, read_rows, write_rows
from .prepare import records
from .targets import TASKS, endpoints

META = (
    "label",
    "source",
    "final_answer_correct",
    "overlap_prm_train",
    "group",
    "problem_id",
    "candidate_index",
)


def configure(commands):
    for action in ("import-cache", "import-scores"):
        p = commands.add_parser(action, help="convert local archived margins or predictions")
        p.add_argument("--input", type=Path, nargs="+", required=True)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        if action == "import-cache":
            p.add_argument("--task", choices=TASKS, required=True)
            p.add_argument("--teacher")
            p.add_argument("--budget", nargs=2, type=int)
            p.add_argument("--hm-legacy", nargs="+", type=Path)
            p.add_argument("--hm-array", choices=["train", "dev"])
            p.add_argument("--purpose", choices=["opcd", "direct"])
            p.add_argument(
                "--scale-from", type=Path, help="original EVADE cross-family Train margins"
            )
        else:
            p.add_argument(
                "--ordered-f32",
                action="store_true",
                help="one headerless little-endian file in manifest order",
            )


def load(paths):
    for p in paths:
        if p.suffix == ".csv":
            with p.open(encoding="utf-8-sig") as stream:
                yield from csv.DictReader(stream)
        elif p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as a:
                key = next((n for n in ("ids", "id", "item_id", "image_id") if n in a), None)
                if key is None:
                    raise ValueError("NPZ needs an ID array")
                for i, uid in enumerate(a[key]):
                    r = {"id": str(uid)}
                    if "x" in a:
                        r["logits"] = a["x"][i].tolist()
                    if "logit" in a:
                        r["logit"] = float(a["logit"][i])
                    if "y_true" in a:
                        r["label"] = int(a["y_true"][i])
                    yield r
        elif p.suffix in (".json", ".jsonl"):
            yield from records(p)
        else:
            raise ValueError("Expected JSON, JSONL, CSV or NPZ")


def keyed(original, rows, array=None):
    by_id = {}
    for r in original:
        if isinstance(r, list):
            if array is None:
                raise ValueError("Specify --hm-array for positional HM files")
            start = 1 if array == "train" else 2
            r = dict(id=r[0], z_Y=r[start], z_P=r[start + 1])
        uid = next((str(r[k]) for k in ("id", "item_id", "image_id", "sample_id") if k in r), None)
        if not uid or uid in by_id:
            raise ValueError("Missing or duplicate imported ID")
        by_id[uid] = r
    ordered = align(rows, by_id)
    for ref, old in zip(rows, ordered, strict=True):
        if "label" in ref and "label" in old and ref["label"] != int(old["label"]):
            raise ValueError("Imported labels differ from the manifest")
    return ordered


def unpack(row):
    if "z_rules" in row:
        return row["z_overall"], row["z_rules"]
    if "overall" in row:
        return row["overall"], row["steps"]
    if "z_Y" in row:
        return row["z_Y"], [row["z_P"]]
    if "z_y" in row:
        if "z_rule" in row:
            return row["z_y"], [row["z_rule"]]
        return row["z_y"], [row["rule_logits"][chr(i)] for i in range(65, 89)]
    if "z_raw" in row:
        return row["z_raw"], [row["z_saip"]]
    if "y" in row and "p" in row:
        return row["y"], [row["p"]]
    vals = row["logits"] if "logits" in row else row["z"]
    return vals[0], vals[1:]


def by_position(source, rows, budget):
    """Join historical math probes by (budget, trajectory position, check index)."""
    if not budget:
        raise ValueError("Indexed math caches require --budget H L")
    scores = {}
    for r in source:
        i, j, cap = int(r["i"]), int(r["j"]), int(r["cap"])
        if cap != budget[int(j != 0)]:
            continue
        if (
            (i, j) in scores
            or int(r.get("rep", 0))
            or not 0 <= i < len(rows)
            or not 0 <= j <= len(rows[i]["steps"])
        ):
            raise ValueError("Duplicate, out-of-bounds or repeated math probe")
        scores[i, j] = float(r["z"])
    try:
        return [
            dict(overall=scores[i, 0], steps=[scores[i, j + 1] for j in range(len(r["steps"]))])
            for i, r in enumerate(rows)
        ]
    except KeyError as e:
        raise ValueError("Incomplete math budget or missing step") from e


def match_scale(calibration, rows):
    """Match each EVADE check's location and scale to the Train verdict."""
    x = np.array([[r["z_overall"], *r["z_rules"]] for r in calibration], float)
    if x.shape != (len(calibration), 25) or not np.isfinite(x).all() or (x.std(0) <= 0).any():
        raise ValueError("Need nonconstant EVADE Train margins for all 25 queries")
    mean, sd = x.mean(0), x.std(0)
    return [
        dict(
            r,
            scaled=True,
            z_rules=((np.asarray(r["z_rules"]) - mean[1:]) / sd[1:] * sd[0] + mean[0]).tolist(),
        )
        for r in rows
    ]


def convert(args):
    rows = read_rows(args.manifest)
    output = [dict(id=r["id"], **{k: r[k] for k in META if k in r}) for r in rows]
    if args.command == "import-scores":
        if args.ordered_f32:
            if len(args.input) != 1:
                raise ValueError("Specify one ordered f32 file")
            if args.input[0].stat().st_size != 4 * len(rows):
                raise ValueError("Inconsistent ordered file size")
            z = np.fromfile(args.input[0], dtype="<f4")
        else:
            ordered = keyed(load(args.input), rows)
            z = [
                float(
                    next((r[k] for k in ("logit", "logit_fp32", "z", "margin") if k in r), np.nan)
                )
                for r in ordered
            ]
        if not np.isfinite(z).all():
            raise ValueError("Missing or non-finite prediction")
        for item, value in zip(output, z, strict=True):
            item["logit"] = float(value)
    else:
        source = list(load(args.input))
        if not source:
            raise ValueError("No imported records")
        indexed = args.task == "math" and "cap" in source[0]
        original = (
            by_position(source, rows, args.budget)
            if indexed
            else keyed(source, rows, args.hm_array)
        )
        for item, row, old in zip(output, rows, original, strict=True):
            z, rules = unpack(old)
            if args.task == "math" and rules and "steps" in row and len(rules) != len(row["steps"]):
                raise ValueError("Mismatched number of steps")
            item.update(z_overall=float(z), z_rules=list(map(float, rules)), task=args.task)
            for attr in ("scaled", "prompt"):
                if attr in old:
                    item[attr] = old[attr]
            for key in ("teacher", "purpose", "budget"):
                val = getattr(args, key)
                if val is not None and old.get(key, val) != val:
                    raise ValueError(f"Inconsistent {key}")
                if val is not None or key in old:
                    item[key] = old.get(key, val)
            for attr in ("z_attack", "z_protected", "z_legacy"):
                if attr in old:
                    item[attr] = float(old[attr])
        if args.hm_legacy:
            if args.task != "hm":
                raise ValueError("Extra HM checks apply only to HM")
            for item, old in zip(output, keyed(load(args.hm_legacy), rows), strict=True):
                item.update(
                    z_attack=float(old["z_A"]),
                    z_protected=float(old["z_P"]),
                    z_legacy=float(old["z_Y"]),
                )
        if args.scale_from:
            if args.task != "evade":
                raise ValueError("Scale matching applies to EVADE")
            train0 = read_rows(args.scale_from)
            if any(r.get("scaled") for r in output + train0):
                raise ValueError("Already scaled")
            output = match_scale(train0, output)
        _, t, a, _ = TASKS[args.task]
        if any(r["z_rules"] for r in output):
            endpoints(output, args.task, t, a)
        elif not all(np.isfinite(r["z_overall"]) for r in output):
            raise ValueError("Missing or non-finite verdict")
    write_rows(args.out, output)
    return dict(rows=len(output), out=str(args.out))

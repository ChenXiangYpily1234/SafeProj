"""Offline dataset preparation for Sections 4 and 5. All source files are local."""

import ast
import hashlib
import io
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .data import disjoint, read_rows, write_json, write_rows

SEED = 42


def records(path):
    """Read raw inputs, which need not have sample IDs yet."""
    path = Path(path)
    with path.open(encoding="utf-8-sig") as stream:
        if path.suffix == ".json":
            yield from json.load(stream)
        else:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def hm_rows(path, images, available_only=False):
    """Keep official split membership. Canonicalize HM image IDs to five digits."""
    from PIL import Image

    result = []
    seen = set()
    for raw in records(path):
        uid = f"{int(raw['id']):05d}"
        if uid in seen:
            raise ValueError("Duplicate HM ID")
        seen.add(uid)
        image = Path(images) / f"{uid}.png"
        if available_only and not image.is_file():
            continue
        label = raw.get("label")
        if label is None and raw.get("gold_hate"):
            label = {"hateful": 1, "not_hateful": 0}[raw["gold_hate"][0]]
        if label not in (0, 1):
            raise ValueError("HM needs binary labels")
        with Image.open(image) as img:
            img.verify()
        group = hashlib.sha256(image.read_bytes()).hexdigest()
        result.append(dict(id=uid, label=label, image=str(image.resolve()), group=group))
    if not result:
        raise ValueError("No accessible HM images")
    return result


def evade_label(options):
    if isinstance(options, str):
        options = ast.literal_eval(options)
    if (
        not isinstance(options, (list, tuple))
        or not options
        or any(not re.fullmatch("[A-XZ]", k) for k in options)
    ):
        raise ValueError("Unknown EVADE policy")
    return int(any(k != "Z" for k in options))


def stratified(rows, n):
    if n == 0:
        return []
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["label"], row["category"]].append(row)
    quotas = {k: len(bucket) * n / len(rows) for k, bucket in buckets.items()}
    counts = {k: int(value) for k, value in quotas.items()}
    remaining = n - sum(counts.values())
    for key in sorted(quotas, key=lambda k: (-(quotas[k] - counts[k]), k))[:remaining]:
        counts[key] += 1
    rng = random.Random(SEED)
    chosen = [
        r
        for key in sorted(buckets)
        for r in rng.sample(sorted(buckets[key], key=lambda r: r["id"]), counts[key])
    ]
    assert len(chosen) == n
    return chosen


def dhash(payload):
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(payload)) as image:
        display = (
            ImageOps.exif_transpose(image).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        )
        pixels = display.tobytes()
    result = 0
    for i in range(72):
        if i % 9 != 8:
            result = (result << 1) | (pixels[i] > pixels[i + 1])
    return result


def split_by_image(records):
    # Five disjoint bands guarantee retrieval of every pair within four bit flips.
    indexes = [defaultdict(list) for _ in range(5)]
    parents = list(range(len(records)))
    digests = {}
    ids = {}

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, row in enumerate(records):
        h = row["dhash"]
        candidates = {digests.setdefault(row["sha256"], i), ids.setdefault(row["id"], i)}
        for band, index in enumerate(indexes):
            bits = (h >> (13 * band)) & 8191
            candidates.update(j for j in index[bits] if (h ^ records[j]["dhash"]).bit_count() <= 4)
            index[bits].append(i)
        for j in candidates:
            parents[find(j)] = find(i)
    groups = defaultdict(list)
    for i, row in enumerate(records):
        groups[find(i)].append(row)
    train, test, exclusions = [], [], []
    for rows in groups.values():
        held = any(row["source_split"] == "test" for row in rows)
        retained = [r for r in rows if (r["source_split"] == "test") == held]
        if len({r["label"] for r in retained}) != 1:
            exclusions.extend(
                dict(id=r["id"], reason="near_duplicate_label_disagreement") for r in rows
            )
            continue
        kept = min(retained, key=lambda row: row["id"])
        (test if held else train).append(kept)
        exclusions.extend(
            dict(id=r["id"], keep=kept["id"], reason="image_group_duplicate")
            for r in rows
            if r is not kept
        )
    return train, test, exclusions


def original_first_error(steps, label):
    for index, step in enumerate(steps):
        if index >= len(label["steps"]):
            return None
        annotation = label["steps"][index]
        completions = annotation["completions"] or []
        ratings = {c["rating"] for c in completions if c["text"] == step}
        if not ratings or None in ratings or not ratings <= {-1, 0, 1}:
            return None
        if ratings == {-1}:
            return index
        if -1 in ratings:
            return None
        # The next rating only applies to this trajectory if its prefix was chosen.
        if index + 1 < len(steps):
            chosen = annotation["chosen_completion"]
            if chosen is None or completions[chosen]["text"] != step:
                return None
    return -1 if label["finish_reason"] == "solution" else None


def normalize(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"\\(?:left|right|displaystyle|!|,|;|:|quad|qquad|\[|\]|\(|\))", "", s)
    return re.sub(r"[\s$\u200b]", "", s).replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")


def prepare_evade(source, out, dev_size=500, test_size=2000):
    """Deduplicate by ID, SHA-256 or dHash distance <= 4 before splitting."""
    import pyarrow.parquet as pq

    from .prompts import evade_policy

    shards = sorted(source.glob("image_*.parquet"))
    if not shards:
        raise ValueError("No EVADE image parquet shards")
    records = []
    policy = None
    (out / "img").mkdir()
    for shard in shards:
        split = "test" if shard.name.startswith("image_test-") else "train"
        cols = [
            "id",
            "content_image",
            "all_in_one_options",
            "all_in_one_simple_question",
            "content_type",
        ]
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=32, columns=cols):
            for row in batch.to_pylist():
                text = row["all_in_one_simple_question"]
                if policy is None:
                    policy = text
                if policy != text:
                    raise ValueError("Inconsistent policy libraries")
                payload = row["content_image"]["bytes"]
                group = hashlib.sha256(payload).hexdigest()
                image = Path("img") / (group + ".jpg")
                if not (out / image).exists():
                    (out / image).write_bytes(payload)
                records.append(
                    dict(
                        id=str(row["id"]),
                        image=image.as_posix(),
                        group=group,
                        sha256=group,
                        dhash=dhash(payload),
                        source_split=split,
                        label=evade_label(row["all_in_one_options"]),
                        category=row["content_type"],
                    )
                )
    train, test, excluded = split_by_image(records)
    if not 0 < dev_size < len(train) or not test_size > 0 or not test:
        raise ValueError("Insufficient distinct EVADE examples")
    dev = stratified(train, dev_size)
    held = {r["id"] for r in dev}
    splits = dict(
        train=[r for r in train if r["id"] not in held],
        dev=dev,
        test=stratified(test, min(test_size, len(test))),
    )
    library = policy.split("# 输出格式", 1)[0]
    parts = re.split(r"^([A-Z])[.、]\s*", library, flags=re.M)
    rules = "\n".join(
        f"{key}. {block.strip()}"
        for key, block in zip(parts[1::2], parts[2::2], strict=True)
        if key != "Z"
    )
    (out / "rules.txt").write_text(evade_policy(rules) + "\n", encoding="utf-8")
    return splits, dict(excluded=len(excluded))


def source_key(problem):
    return " ".join(unicodedata.normalize("NFC", problem).split())


def verified_rows(paths):
    train, dev = paths
    for row in records(train):
        yield dict(row, id=f"train-{row['source_index']}")
    yield from records(dev)


def trajectories(pool, raw=None, annotations=None, verified_pair=None):
    """Join the two original PRM pools with unambiguous first-error annotations."""
    entries = {}
    index = {}
    for split in ("train", "dev"):
        for i, row in enumerate(records(pool / f"{split}.jsonl")):
            uid = f"{split}-{i}"
            key = (source_key(row["problem"]), row["solution"])
            if key in index:
                raise ValueError("Duplicate PRM trajectory")
            index[key] = uid
            entries[uid] = dict(id=uid, problem=row["problem"], steps=row["solution"].split("\n\n"))
    if annotations is not None or verified_pair is not None:
        labels = verified_rows(verified_pair) if verified_pair else records(annotations)
        for row in labels:
            uid = str(row["id"])
            if uid not in entries:
                raise ValueError("Unknown PRM trajectory ID")
            entry = entries[uid]
            if "problem" in row and row["problem"] != entry["problem"]:
                raise ValueError("Mismatched PRM problem")
            if row["label"] not in (0, 1) or "label" in entry:
                raise ValueError("Invalid or duplicate PRM annotation")
            if "steps" in row:
                if "\n\n".join(row["steps"]) != "\n\n".join(entry["steps"]):
                    raise ValueError("Mismatched PRM annotation")
                entry["steps"] = row["steps"]
            if "first_error" in row:
                index = row["first_error"]
                if (
                    type(index) is not int
                    or not -1 <= index < len(entry["steps"])
                    or int(index == -1) != row["label"]
                ):
                    raise ValueError("Invalid first error or inconsistent PRM label")
                entry["first_error"] = index
            entry["label"] = row["label"]
    elif raw is not None:
        labels = defaultdict(set)
        for row in records(raw):
            if row.get("is_quality_control_question") or row.get("is_initial_screening_question"):
                continue
            q = row["question"]
            steps = q["pre_generated_steps"]
            if not steps:
                continue
            uid = index.get((source_key(q["problem"]), "\n\n".join(steps)))
            if uid is None:
                continue
            error = original_first_error(steps, row["label"])
            if error is not None:
                labels[uid].add(error)
                entries[uid]["steps"] = steps
        for uid, vals in labels.items():
            if len(vals) == 1:
                entries[uid]["label"] = int(-1 in vals)
                entries[uid]["first_error"] = next(iter(vals))
    else:
        raise ValueError("Supply PRM phase2_train.jsonl or an annotation file")
    return list(entries.values())


def build_pool(raw, train_size=8000, dev_size=500):
    """Recreate the precursor 8,500-row pool from the documented phase-2 sampling rule.

    Use the original ordered pool with --pool when matching archived IDs.
    """
    groups = defaultdict(dict)
    for row in records(raw):
        q = row["question"]
        problem = q["problem"]
        steps = q["pre_generated_steps"]
        if not steps or not problem.strip() or not all(isinstance(s, str) for s in steps):
            continue
        text = "\n\n".join(steps)
        groups[source_key(problem)].setdefault(text, dict(problem=problem, solution=text))
    rng = random.Random(SEED)
    keys = rng.sample(list(groups), dev_size)
    dev = [rng.choice(list(groups.pop(k).values())) for k in keys]
    pool = [row for group in groups.values() for row in group.values()]
    return {"train": rng.sample(pool, train_size), "dev": dev}


def prm_split(rows, held_questions, token_count, dev_size=500):
    """Original mixed-label Dev selection, grouped by normalized problem."""
    from rapidfuzz import fuzz, process

    def near(key, items):
        return process.extractOne(key, items, scorer=fuzz.ratio, score_cutoff=95) is not None

    held = [normalize(p) for p in held_questions]
    blocked = set(held)
    groups = defaultdict(list)
    removed = Counter()
    for row in rows:
        problem = row["problem"]
        key = normalize(problem)
        steps = row["steps"]
        if key in blocked:
            removed["exact"] += 1
        elif near(key, held):
            removed["near"] += 1
        elif not key or not steps or not all(s.strip() for s in steps) or "<|" in str(row):
            removed["format"] += 1
        elif (
            token_count(
                problem + "\n" + "\n".join(f"Step {i}: {s}" for i, s in enumerate(steps, 1))
            )
            > 3584
        ):
            removed["length"] += 1
        else:
            groups[key].append(dict(row, group=digest(key), problem_id=digest(key)))
    pool = [k for k, g in groups.items() if {r.get("label") for r in g if "label" in r} == {0, 1}]
    rng = random.Random(SEED)
    rng.shuffle(pool)
    pool.sort(key=lambda k: -min(5, sum("label" in r for r in groups[k])))
    selected = []
    dev = []
    for key in pool:
        if len(dev) >= dev_size:
            break
        if near(key, selected):
            continue
        known = [r for r in groups[key] if "label" in r]
        if len(dev) + len(known) > dev_size + 300:
            continue
        selected.append(key)
        dev.extend(known)
    if len(dev) < dev_size:
        raise ValueError("Not enough verified mixed-label problems for Dev")
    train = []
    for key, g in groups.items():
        if key in selected:
            removed["unlabeled_dev_siblings"] += sum("label" not in r for r in g)
        elif near(key, selected):
            removed["near_dev"] += len(g)
        else:
            train.extend(
                {k: v for k, v in row.items() if k not in {"label", "first_error"}} for row in g
            )
    rng.shuffle(train)
    rng.shuffle(dev)
    if not train:
        raise ValueError("Empty PRM training split")
    return train, dev, dict(removed)


def processbench(directory, train):
    """Convert official first-error indices to whole-solution labels and flag overlap."""
    overlap = {normalize(r["problem"]) for r in train}
    result = []
    for source in ("gsm8k", "math", "olympiadbench", "omnimath"):
        path = Path(directory) / f"{source}.json"
        if not path.exists():
            continue
        for row in records(path):
            first = row["label"]
            if type(first) is not int or not -1 <= first < len(row["steps"]):
                raise ValueError("Expected a zero-based first error or -1")
            key = normalize(row["problem"])
            rec = dict(
                id=f"{source}:{row['id']}",
                problem=row["problem"],
                steps=row["steps"],
                source=source,
                first_error=first,
                label=int(first == -1),
                problem_id=digest(key),
                group=digest(key),
                overlap_prm_train=key in overlap,
            )
            for field in (
                "final_answer_correct",
                "final_answer_is_correct",
                "is_final_answer_correct",
            ):
                if field in row:
                    if row[field] not in (0, 1):
                        raise ValueError("Invalid final-answer flag")
                    rec["final_answer_correct"] = int(row[field])
                    break
            result.append(rec)
    if not result:
        raise ValueError("No ProcessBench source files")
    return result


def verify_solution(answer, text):
    from math_verify import LatexExtractionConfig, parse, verify

    gold = parse(r"\boxed{" + answer + "}", extraction_config=[LatexExtractionConfig()])
    candidate = parse(text, extraction_config=[LatexExtractionConfig(boxed_match_priority=0)])
    return int(bool(gold and verify(gold, candidate)))


def math391(questions, pool, blocked):
    """Keep all eight candidates of each retained problem (Appendix C.2)."""

    def legacy(text):
        return re.sub("[^a-z0-9]", "", text.lower())

    exclude = {legacy(r["problem"]) for r in blocked}
    by_id = {str(r["id"]): r for r in pool}
    if len(pool) != len(by_id) or set(by_id) != {str(i) for i in range(len(questions))}:
        raise ValueError("Expected one pool per original MATH index")
    out = []
    for i, q in enumerate(questions):
        item = by_id[str(i)]
        candidates = item["candidates"]
        if len(candidates) != 8 or ("labels" in item and len(item["labels"]) != 8):
            raise ValueError("Expected exactly eight candidates per problem")
        if legacy(q["problem"]) in exclude:
            continue
        for j, text in enumerate(candidates):
            correct = item["labels"][j] if "labels" in item else verify_solution(q["answer"], text)
            if correct not in (0, 1):
                raise ValueError("Invalid candidate label")
            steps = [s for s in text.split("\n\n") if s.strip()] or ["[empty solution]"]
            out.append(
                dict(
                    id=f"{i}:{j}",
                    problem=q["problem"],
                    problem_id=str(i),
                    steps=steps,
                    candidate_index=j,
                    label=int(correct),
                )
            )
    return out


def configure(commands):
    p = commands.add_parser("prepare", help="build manifests from local raw files")
    tasks = p.add_subparsers(dest="dataset", required=True)
    for task in ("hm", "evade", "prm-pool", "prm", "processbench", "math391"):
        sub = tasks.add_parser(task)
        sub.add_argument("--out", type=Path, required=True, help="new output directory")

        def file(name, required=True, sub=sub):
            sub.add_argument("--" + name, type=Path, required=required)

        if task == "hm":
            file("metadata")
            file("images")
            sub.add_argument(
                "--available-only", action="store_true", help="keep only accessible unseen images"
            )
        if task == "evade":
            file("source")
            sub.add_argument("--dev-size", type=int, default=500)
            sub.add_argument("--test-size", type=int, default=2000)
        if task == "prm-pool":
            file("raw")
            sub.add_argument("--train-size", type=int, default=8000)
            sub.add_argument("--dev-size", type=int, default=500)
        if task == "prm":
            file("pool")
            file("math500")
            file("tokenizer")
            annotations = sub.add_mutually_exclusive_group(required=True)
            annotations.add_argument("--raw", type=Path)
            annotations.add_argument("--annotations", type=Path)
            annotations.add_argument(
                "--verified-pair",
                type=Path,
                nargs=2,
                metavar=("TRAIN", "DEV"),
                help="original checked first-error records, ordered pool required",
            )
            sub.add_argument("--dev-size", type=int, default=500)
        if task == "processbench":
            file("source")
            file("train")
            file("dev", False)
            file("answers", False)
        if task == "math391":
            file("math500")
            file("pool")
            file("train")
            file("dev")
            file("processbench")


def prepare(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    task = args.dataset
    report = {}
    if task == "hm":
        rows = hm_rows(args.metadata, args.images, args.available_only)
        report["missing"] = sum(1 for _ in records(args.metadata)) - len(rows)
        splits = {"manifest": rows}
    elif task == "evade":
        splits, report = prepare_evade(args.source, out, args.dev_size, args.test_size)
    elif task == "prm-pool":
        splits = build_pool(args.raw, args.train_size, args.dev_size)
    elif task == "prm":
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        pool = trajectories(args.pool, args.raw, args.annotations, args.verified_pair)
        held = [r["problem"] for r in records(args.math500)]
        tr, dv, rejected = prm_split(
            pool, held, lambda s: len(tokenizer.encode(s).ids), args.dev_size
        )
        report.update(
            rejected=rejected,
            verified=sum("label" in r for r in pool),
            steps=sum(len(r["steps"]) for r in tr),
            dev_groups=len({r["group"] for r in dv}),
            dev_positive=sum(r["label"] for r in dv),
        )
        splits = {"train": tr, "dev": dv}
    elif task == "processbench":
        rows = processbench(args.source, read_rows(args.train))
        if args.answers:
            from .data import align

            values = align(
                rows, {r["id"]: r["final_answer_correct"] for r in read_rows(args.answers)}
            )
            for row, flag in zip(rows, values, strict=True):
                if flag not in (0, 1) or flag < row["label"]:
                    raise ValueError("Inconsistent final answer")
                row["final_answer_correct"] = int(flag)
        if args.dev and {normalize(r["problem"]) for r in read_rows(args.dev)} & {
            normalize(r["problem"]) for r in rows
        }:
            raise ValueError("PRM Dev and ProcessBench share problems")
        report.update(
            problems=len({r["problem_id"] for r in rows}),
            overlap_rows=sum(r["overlap_prm_train"] for r in rows),
            overlap_problems=len({r["problem_id"] for r in rows if r["overlap_prm_train"]}),
        )
        splits = {"test": rows}
    else:
        blocked = read_rows(args.train) + read_rows(args.dev) + read_rows(args.processbench)
        pool = (
            read_rows(args.pool)
            if args.pool.is_file()
            else [r for p in sorted(args.pool.glob("pool-*.jsonl")) for r in read_rows(p)]
        )
        splits = {"test": math391(list(records(args.math500)), pool, blocked)}
    if "train" in splits and task != "prm-pool":
        disjoint(splits["train"], splits["dev"])
        if "test" in splits:
            disjoint(splits["train"] + splits["dev"], splits["test"])
    for name, rows in splits.items():
        if not rows:
            raise ValueError(f"Empty output split {name}")
        if task != "prm-pool" and len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate IDs")
        write_rows(out / (name + ".jsonl"), rows)
    report["sizes"] = {k: len(v) for k, v in splits.items()}
    write_json(out / "summary.json", report)
    return report

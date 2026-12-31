"""Recompute manuscript statistics from local margins and per-seed predictions."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .controls import DYNAMIC
from .core import compute_proximal_gate, labels, nearest_tier, sigmoid
from .data import align, read_rows
from .metrics import evaluate, shortcut_controls
from .statistics import cluster_weights, gate_stability, interval, paired_tests, tail_gate
from .targets import TASKS, endpoints


def gate_report(rows, task, *, draws=10000, temperature=None, alpha=None, tail=False):
    """Dev target risks, disagreement outcomes and tier stability (Fig. 1 and Table 13)."""
    _, t, a, _ = TASKS[task]
    t = t if temperature is None else temperature
    a = a if alpha is None else alpha
    y = labels([r["label"] for r in rows], len(rows))
    q0, q1 = endpoints(rows, task, t, a)
    gate = compute_proximal_gate(y, q0, q1)
    rule = np.array([(max if task == "evade" else min)(r["z_rules"]) >= 0 for r in rows])
    conflict = rule != (q0 >= 0.5)
    out = dict(
        task=task,
        temperature=t,
        alpha=a,
        n=len(y),
        disagreements=int(conflict.sum()),
        rule_share=float((rule[conflict] == y[conflict]).mean()) if conflict.any() else None,
        direct_tier=nearest_tier(float(np.clip(gate.gamma, 0, 1))),
        **asdict(gate),
    )
    groups = [r.get("group", r.get("problem_id")) for r in rows]
    if draws > 0:
        out["stability"] = gate_stability(y, q0, q1, groups, draws=draws, stratify=task != "math")
    if tail:
        for n, k in [(800, 50), (10000, 500)]:
            out[f"tail{n}"] = tail_gate(y, q0, q1, groups, draws=n, k=k, stratify=task != "math")
    return out


def checkpoint_risk(y, probabilities, groups, steps):
    """Appendix D.3. Select on remaining problems, score all held-out siblings."""
    p = np.asarray(probabilities, dtype=float)
    y = labels(y, len(y))
    if (
        p.shape != (len(steps), len(y))
        or not np.all((0 <= p) & (p <= 1))
        or list(steps) != sorted(set(steps))
    ):
        raise ValueError("Expected aligned predictions at increasing steps")
    if len(groups) != len(y) or None in groups or len(set(groups)) < 2:
        raise ValueError("At least two complete problem groups are required")
    loss = (p - y) ** 2
    best = loss.mean(1).argmin()
    heldout = np.empty_like(y)
    for group in np.unique(groups):
        held = np.asarray(groups) == group
        chosen = loss[:, ~held].mean(1).argmin()
        heldout[held] = loss[chosen, held]
    return dict(
        selected=int(steps[best]),
        dev_brier=float(loss[best].mean()),
        by_step={str(s): float(x) for s, x in zip(steps, loss.mean(1), strict=True)},
        leave_problem_out=float(heldout.mean()),
    )


def _aligned(rows, anchor):
    if anchor is None:
        return rows
    ordered = align(anchor, {r["id"]: r for r in rows})
    for a, b in zip(anchor, ordered, strict=True):
        for key in (
            "label",
            "source",
            "problem_id",
            "group",
            "overlap_prm_train",
            "candidate_index",
            "final_answer_correct",
        ):
            if a.get(key) != b.get(key):
                raise ValueError(f"Inconsistent {key} across runs for ID {a['id']}")
    return ordered


def _flatten(scores):
    result = dict(scores)
    for k, v in result.pop("dev_risk", {}).items():
        result["dev_" + k] = v
    return result


def _report(runs):
    if not runs:
        raise ValueError("At least one run required")
    names = set(next(iter(runs.values())))
    if any(set(r) != names for r in runs.values()):
        raise ValueError("Runs do not report the same metrics")

    def column(k):
        return [v[k] for v in runs.values()]

    return dict(
        per_seed=runs,
        mean={k: float(np.mean(column(k))) for k in sorted(names)},
        sd={k: float(np.std(column(k), ddof=1)) if len(runs) > 1 else None for k in sorted(names)},
    )


def _group_ids(rows, task, content):
    if task == "math":
        return [r.get("problem_id", r.get("group")) for r in rows]
    return [r["group" if content else "id"] for r in rows]


def study(
    root,
    task,
    methods,
    seeds,
    reference,
    draws=10000,
    *,
    split="test",
    content=False,
    slots=None,
    seed=42,
):
    """Pair by example ID and seed before computing any contrasts."""
    if (
        len(set(seeds)) != len(seeds)
        or not seeds
        or len(set(methods)) != len(methods)
        or reference not in methods
    ):
        raise ValueError("Expected unique paired seeds and a reference method")
    root = Path(root)
    report = dict(task=task, split=split, seeds=seeds, reference=reference, methods={})
    dev = test = None
    predictions = {}
    for method in methods:
        target_path = root / "targets" / (method + ".json")
        targets = None
        if target_path.is_file():
            bundle = json.loads(target_path.read_text(encoding="utf-8"))
            if bundle["task"] != task:
                raise ValueError("Target task mismatch")
            if bundle["mode"] not in DYNAMIC and method != "vanilla-opcd":
                targets = bundle["dev_targets"]
        runs = {}
        preds = []
        fixed = method in ("teacher", "zero-shot")
        for s in seeds[:1] if fixed else seeds:
            folder = root / method / str(s)
            dev = _aligned(read_rows(folder / "dev.jsonl"), dev)
            test = _aligned(read_rows(folder / (split + ".jsonl")), test)
            summary = folder / "summary.json"
            if summary.exists():
                cfg = json.loads(summary.read_text(encoding="utf-8"))
                if cfg["seed"] != s or cfg["task"] != task:
                    raise ValueError("Seed or task mismatch")
            runs[str(s)] = _flatten(evaluate(dev, test, targets))
            preds.append([r["logit"] for r in test])
        report["methods"][method] = _report(runs)
        predictions[method] = np.array(preds * len(seeds) if fixed else preds)
    if "final_answer_correct" in test[0] and all(
        row["source"].lower().replace("-", "") in ("gsm8k", "math", "olympiadbench", "omnimath")
        for row in test
    ):
        report["shortcuts"] = shortcut_controls(test)
    if draws > 0 and len(methods) > 1:
        y = np.array([r["label"] for r in test])
        groups = _group_ids(test, task, content)
        report["paired"] = paired_tests(
            y,
            predictions,
            reference=reference,
            groups=groups,
            draws=draws,
            stratify=content and task != "math",
            slots=slots,
            seed=seed,
        )
        if "final_answer_correct" in test[0]:
            mask = np.array([bool(r["final_answer_correct"]) for r in test])
            sources = np.array([r["source"] for r in test])
            report["conditional"] = paired_tests(
                y,
                predictions,
                reference=reference,
                groups=groups,
                sources=sources,
                eligible=mask,
                draws=draws,
                seed=seed,
            )
    return report


def task_average(reports, reference, baseline):
    """Average metrics over seeds, then give each task one vote."""

    def score(name, key):
        return float(np.mean([r["methods"][name]["mean"][key] for r in reports]))

    if not reports or reference == baseline:
        raise ValueError("Expected comparable reports")
    common = set.intersection(
        *(set(r["methods"][key]["mean"]) for r in reports for key in [reference, baseline])
    )
    metrics = [
        "auroc",
        "brier",
        "accuracy",
        "macro_f1",
        "macro_f1_05",
        "accuracy_05",
        "ap",
        "ece",
        "platt_brier",
    ]
    result = {
        name: {k: score(name, k) for k in metrics if k in common} for name in [reference, baseline]
    }
    raw = result[baseline]
    projected = result[reference]
    result.update(
        relative_brier_drop_pct=100 * (1 - projected["brier"] / raw["brier"])
        if raw["brier"]
        else None,
        auroc_gain_points=100 * (projected["auroc"] - raw["auroc"]),
    )
    return result


def _paired_probabilities(root, methods, seeds, split):
    rows = None
    prob = {}
    for method in methods:
        predictions = []
        for seed in seeds:
            rows = _aligned(read_rows(Path(root) / method / str(seed) / (split + ".jsonl")), rows)
            z = np.array([r["logit"] for r in rows], float)
            if not np.isfinite(z).all():
                raise ValueError("Invalid student scores")
            predictions.append(sigmoid(z))
        prob[method] = np.asarray(predictions)
    return rows, prob


def paired_macro(tasks, methods, seeds, reference, draws=10000, slots=None):
    """Appendix D.1. Resample each task independently and keep seeds paired."""
    from .statistics import holm

    rivals = [m for m in methods if m != reference]
    if not tasks or not rivals or reference not in methods or not seeds:
        raise ValueError("Need tasks, methods, reference and seeds")
    effects = []
    for i, (task, root) in enumerate(tasks):
        rows, p = _paired_probabilities(root, methods, seeds, "test")
        y = labels([r["label"] for r in rows], len(rows))
        row_loss = {m: ((v - y) ** 2).mean(0) for m, v in p.items()}
        difference = np.column_stack([row_loss[m] - row_loss[reference] for m in rivals])
        parts = [difference.mean(0, keepdims=True)]
        for w in cluster_weights(
            y, _group_ids(rows, task, True), draws, seed=42 + i, stratify=task != "math"
        ):
            parts.append((w @ difference) / w.sum(1, keepdims=True))
        effects.append(np.concatenate(parts))
    values = np.mean(effects, axis=0)
    results = [
        dict(competitor=m, **interval(values[1:, j], values[0, j])) for j, m in enumerate(rivals)
    ]
    for row, adjusted in zip(results, holm([r["p"] for r in results], slots), strict=True):
        row["p_holm"] = adjusted
    return dict(reference=reference, metric="brier_reduction", comparisons=results)


def dev_contrast(root, task, method, baseline, seeds, draws=10000):
    """Figure 4. Return changes relative to the baseline, not a score ensemble."""
    names = [method, baseline]
    rows, prob = _paired_probabilities(root, names, seeds, "dev")
    y = labels([r["label"] for r in rows], len(rows))
    terms = []
    for name in names:
        bundle = json.loads((Path(root) / "targets" / (name + ".json")).read_text(encoding="utf-8"))
        if bundle["task"] != task or bundle["mode"] in DYNAMIC or name == "vanilla-opcd":
            raise ValueError("Risk decomposition requires fixed targets for the same task")
        q = np.asarray(align(rows, bundle["dev_targets"]))
        residual = q - y
        e = prob[name] - q
        terms.append(
            np.column_stack(
                (
                    residual**2,
                    (e**2).mean(0),
                    2 * residual * e.mean(0),
                    ((prob[name] - y) ** 2).mean(0),
                )
            )
        )
    diff = terms[0] - terms[1]
    result = dict(
        zip(("target", "imitation", "cross", "student"), diff.mean(0).tolist(), strict=True)
    )
    if draws:
        effects = np.concatenate(
            [
                (w @ diff[:, 3]) / w.sum(1)
                for w in cluster_weights(
                    y, _group_ids(rows, task, True), draws, stratify=task != "math"
                )
            ]
        )
        result.update(student_ci=interval(effects, result["student"])["ci"])
    return result


def checkpoint_report(run):
    paths = sorted((run / "checkpoints").glob("*.jsonl"), key=lambda p: int(p.stem))
    if not paths:
        raise ValueError("Missing checkpoint Dev predictions")
    rows = None
    p = []
    for path in paths:
        rows = _aligned(read_rows(path), rows)
        p.append(sigmoid([r["logit"] for r in rows]))
    return checkpoint_risk(
        [r["label"] for r in rows],
        p,
        _group_ids(rows, "math", False),
        [int(path.stem) for path in paths],
    )

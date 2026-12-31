"""Algorithm 1, lines 2–11. The gate sees only the labeled development split."""

from dataclasses import asdict

import numpy as np

from .controls import CONTROLS, DYNAMIC, POOLING, control, fit_rule_weights
from .core import compute_proximal_gate, fixed_target, nearest_tier, saip_project_batch, sigmoid
from .data import disjoint

# Constraint, temperature, per-rule KL weight, number of rules (variable for math).
TASKS = {
    "hm": ("SINGLE", 4.0, 0.85, 1),
    "evade": ("OR", 4.0, 0.75, 24),
    "math": ("AND", 3.0, 0.75, None),
}
GATED = (
    "tier",
    "proximal",
    "direct",
    "direct-tier",
    "raw",
    "half",
    "full",
    "quarter",
    "three-quarters",
    "tail800",
    "tail10000",
)
MODES = GATED + DYNAMIC + POOLING + CONTROLS


def endpoints(rows, task, temperature, alpha):
    kind, _, _, size = TASKS[task]
    z = np.array([r["z_overall"] for r in rows], dtype=np.float64)
    rules = [r["z_rules"] for r in rows]
    if z.ndim != 1 or any(not isinstance(x, list) or (size and len(x) != size) for x in rules):
        raise ValueError(
            f"{task} requires one verdict and {size or 'a variable number of'} rule margins"
        )
    q1 = saip_project_batch(z, rules, temperature, alpha, kind)
    return sigmoid(z / temperature), q1


def by_id(rows, values):
    return {r["id"]: float(v) for r, v in zip(rows, values, strict=True)}


def compile_targets(train, dev, task, mode="tier", temperature=None, alpha=None, *, weights=None):
    """Compile fixed probabilities or preserve margins for a dynamic objective."""
    if not train or not dev or mode not in MODES:
        raise ValueError("Need nonempty splits and a known training objective")
    disjoint(train, dev)
    _, t, a, _ = TASKS[task]
    temperature = t if temperature is None else temperature
    alpha = a if alpha is None else alpha
    for key in ("budget", "teacher", "task", "purpose", "scaled", "prompt"):
        value = dev[0].get(key)
        if any(r.get(key) != value for r in dev + train) or (
            key == "task" and value not in (None, task)
        ):
            raise ValueError(f"Inconsistent {key} across the two caches")
    if weights is not None and (task, mode) != ("evade", "r2-guard"):
        raise ValueError("Weights apply only to EVADE R2-Guard")
    verdict_only = mode in ("raw", *DYNAMIC)
    if verdict_only:

        def verdict(rows):
            z = np.asarray([r["z_overall"] for r in rows], float)
            if z.shape != (len(rows),) or not np.isfinite(z).all() or not 0 < temperature < np.inf:
                raise ValueError("Expected finite verdict margins and positive temperature")
            return sigmoid(z / temperature)

        q1 = q0 = verdict(train)
        dev1 = dev0 = verdict(dev)
    else:
        dev0, dev1 = endpoints(dev, task, temperature, alpha)
        q0, q1 = endpoints(train, task, temperature, alpha)
    y = [r["label"] for r in dev]
    gate = compute_proximal_gate(y, dev0, dev1)
    direct = float(np.clip(gate.gamma, 0, 1))
    rho = {
        "tier": gate.tier,
        "proximal": gate.rho_prox,
        "direct": direct,
        "direct-tier": nearest_tier(direct),
        "raw": 0.0,
        "half": 0.5,
        "full": 1.0,
        "quarter": 0.25,
        "three-quarters": 0.75,
    }.get(mode)
    parameters = {}
    if mode in ("tail800", "tail10000"):
        from .statistics import tail_gate

        draws, k = (800, 50) if mode == "tail800" else (10000, 500)
        groups = [r.get("group", r.get("problem_id")) for r in dev]
        rho = tail_gate(y, dev0, dev1, groups, draws=draws, k=k, stratify=task != "math")
        parameters.update(draws=draws, k=k, seed=42)
    if mode in GATED:
        values = fixed_target(q0, q1, rho)
        dev_values = fixed_target(dev0, dev1, rho, eps=0)
    elif mode in DYNAMIC:
        # This is only the unmodified reference distribution. The actual
        # loss reads the raw margins below on every optimizer step.
        values, dev_values = q0, dev0
    else:
        if (mode, task) == ("r2-guard", "evade"):
            parameters["weights"] = fit_rule_weights(dev, weights)
        values = control(train, task, mode, temperature, alpha, q0, q1, parameters)
        dev_values = control(dev, task, mode, temperature, alpha, dev0, dev1, parameters)
    if not np.isfinite(values).all() or not np.isfinite(dev_values).all():
        raise ValueError("Non-finite target")
    bundle = dict(
        task=task,
        temperature=temperature,
        alpha=alpha,
        mode=mode,
        rho=rho,
        gate=None if verdict_only else asdict(gate),
        parameters=parameters,
        q0=by_id(train, q0),
        targets=by_id(train, np.clip(values, 1e-6, 1 - 1e-6)),
        dev_targets=by_id(dev, dev_values),
        purpose=dev[0].get("purpose"),
        budget=dev[0].get("budget"),
        teacher=dev[0].get("teacher"),
        scaled=dev[0].get("scaled", False),
        prompt=dev[0].get("prompt"),
    )
    if mode in DYNAMIC:
        bundle["teacher_logits"] = by_id(train, [r["z_overall"] for r in train])
    return bundle

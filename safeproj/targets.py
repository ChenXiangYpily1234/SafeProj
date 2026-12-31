"""Algorithm 1, lines 2–11. The gate sees only the labeled development split."""

from dataclasses import asdict

import numpy as np

from .core import compute_proximal_gate, fixed_target, nearest_tier, saip_project_batch, sigmoid
from .data import disjoint

# Constraint, temperature, per-rule KL weight, number of rules (variable for math).
TASKS = {
    "hm": ("SINGLE", 4.0, 0.85, 1),
    "evade": ("OR", 4.0, 0.75, 24),
    "math": ("AND", 3.0, 0.75, None),
}
MODES = ("tier", "proximal", "direct", "direct-tier", "raw", "half", "full")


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


def compile_targets(train, dev, task, mode="tier", temperature=None, alpha=None):
    disjoint(train, dev)
    _, t, a, _ = TASKS[task]
    temperature = t if temperature is None else temperature
    alpha = a if alpha is None else alpha
    for key in ("budget", "teacher", "task"):
        value = dev[0].get(key)
        if any(r.get(key) != value for r in dev + train) or (
            key == "task" and value not in (None, task)
        ):
            raise ValueError(f"Inconsistent {key} across the two caches")
    dev0, dev1 = endpoints(dev, task, temperature, alpha)
    gate = compute_proximal_gate([r["label"] for r in dev], dev0, dev1)
    direct = float(np.clip(gate.gamma, 0, 1))
    rho = {
        "tier": gate.tier,
        "proximal": gate.rho_prox,
        "direct": direct,
        "direct-tier": nearest_tier(direct),
        "raw": 0.0,
        "half": 0.5,
        "full": 1.0,
    }[mode]
    q0, q1 = endpoints(train, task, temperature, alpha)
    return dict(
        task=task,
        temperature=temperature,
        alpha=alpha,
        mode=mode,
        rho=rho,
        gate=asdict(gate),
        q0=by_id(train, q0),
        targets=by_id(train, fixed_target(q0, q1, rho)),
        dev_targets=by_id(dev, fixed_target(dev0, dev1, rho, eps=0)),
    )

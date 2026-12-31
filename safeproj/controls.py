"""Rule aggregation, logit mixing and equal-mean ablations in Tables 2–4 and 12."""

import numpy as np

from .core import saip_project_batch, sigmoid

DYNAMIC = ("veto-raw", "amid", "csd", "aed")
POOLING = ("min-step", "product-and", "noisy-or", "noisy-or-legacy", "r2-guard")
CONTROLS = ("logit-mix", "half-logit-mix", "max-rule", "p1", "p3")


def pgm_margin(margins, weights):
    """Exact marginalization of soft rule -> violation implications on EVADE."""
    x = np.asarray(margins, dtype=float)
    rules = x[..., 1:]
    return x[..., 0] + (np.logaddexp(0, rules) - np.logaddexp(0, rules - weights)).sum(-1)


def fit_pgm(margins, labels):
    """Fit 24 bounded implication weights on unscaled Dev logits, prior log(2)."""
    from scipy.optimize import minimize

    x = np.asarray(margins, dtype=float)
    y = np.asarray(labels)
    if (
        x.shape != (y.size, 25)
        or y.shape != (y.size,)
        or not np.isfinite(x).all()
        or set(y) != {0, 1}
    ):
        raise ValueError("Expected labeled, two-class Dev margins for 24 policies")
    prior = np.full(24, np.log(2.0))

    def objective(w):
        z = pgm_margin(x, w)
        return np.logaddexp(0, np.where(y, -z, z)).mean() + 0.01 * np.square(w - prior).mean()

    result = minimize(objective, prior, method="L-BFGS-B", bounds=[(0, 4)] * 24)
    if not result.success:
        raise ValueError(f"Dev PGM fit failed with {result.message}")
    return result.x


def fit_rule_weights(rows, weights=None):
    if weights is None:
        weights = fit_pgm(
            [[r["z_overall"], *r["z_rules"]] for r in rows], [r["label"] for r in rows]
        )
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (24,) or not np.all((0 <= weights) & (weights <= 4)):
        raise ValueError("Need 24 finite EVADE weights in [0,4]")
    return weights.tolist()


def pooled(row, mode, task, temperature, weights):
    z = row["z_overall"]
    b = row["z_rules"]
    if task == "hm":
        if not all(k in row for k in ("z_attack", "z_protected")):
            raise ValueError("HM rule baselines need cache --hm-baselines")
        # The historical two-check cache used a different protected prompt.
        z = row.get("z_legacy", z)
        b = [row["z_attack"], row["z_protected"]]
    b = np.asarray(b, dtype=float)
    if not np.isfinite(z) or not np.isfinite(b).all():
        raise ValueError("Non-finite baseline margin")
    a = sigmoid(b / temperature)
    if mode == "r2-guard":
        if task == "evade":
            return sigmoid(pgm_margin(np.r_[z, b] / temperature, weights))
        # Verdict -> each necessary condition, fixed implication weight log(2).
        return sigmoid(z / temperature + np.log((1 + a) / 2).sum())
    if task == "math" and mode == "min-step":
        return a.min()
    if task != "evade" and mode == "product-and":
        return a.prod()
    if task != "math" and mode == "noisy-or":
        return 1 - (1 - a).prod()
    if task == "evade" and mode == "noisy-or-legacy":
        # Historical EVADE runs aggregate before applying temperature.
        eps = np.finfo(float).eps
        log_none = np.log1p(-np.clip(sigmoid(b), eps, 1 - eps)).sum()
        return sigmoid((np.log(-np.expm1(log_none)) - log_none) / temperature)
    raise ValueError(f"{mode} does not apply to {task}")


def control(rows, task, mode, t, alpha, q0, q1, parameters):
    if mode in POOLING:
        return np.array([pooled(r, mode, task, t, parameters.get("weights")) for r in rows])
    z = np.array([r["z_overall"] for r in rows], dtype=float)
    b = [r["z_rules"] for r in rows]
    if mode in ("logit-mix", "half-logit-mix", "max-rule"):
        if mode == "max-rule" and task != "evade":
            raise ValueError("The reconstructed max-rule control is EVADE-only")
        rule = np.array([(max if task == "evade" else min)(x) for x in b])
        if task == "math":
            rule = np.minimum(rule, z)
        if mode == "max-rule":
            return sigmoid(rule / t)
        mix = sigmoid(((1 - alpha) * z + alpha * rule) / t)
        return (q0 + mix) / 2 if mode == "half-logit-mix" else mix

    if mode not in ("p1", "p3") or task not in ("math", "evade"):
        raise ValueError("The mean-matched controls use math or EVADE")
    kind = "OR" if task == "evade" else "AND"

    def shifted(offset):
        if mode == "p1":
            with np.errstate(divide="ignore"):
                return sigmoid(np.log(q1) - np.log1p(-q1) + offset)
        return saip_project_batch(z + offset, b, t, alpha, kind)

    if "shift" not in parameters:
        # Solve once on Train. Apply that same shift on Dev.
        from scipy.optimize import brentq

        goal = float(((q0 + q1) / 2).mean())
        if abs(shifted(0).mean() - goal) < 1e-14:
            parameters["shift"] = 0.0
        else:
            parameters["shift"] = float(brentq(lambda x: shifted(x).mean() - goal, -1.0e4, 1.0e4))
        parameters["mean"] = goal
    return shifted(parameters["shift"])

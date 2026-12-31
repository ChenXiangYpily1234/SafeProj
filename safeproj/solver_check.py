"""Independent check for Appendix A.1. Enumerate all OR witnesses, then bisect."""

from types import SimpleNamespace

import numpy as np
from scipy.special import expit

from .data import chunks
from .targets import TASKS, endpoints


def kl(x, t):
    # Bernoulli KL(sigmoid(x) || sigmoid(t)) in natural coordinates.
    return expit(x) * (x - t) + np.logaddexp(0.0, t) - np.logaddexp(0.0, x)


def solve(z, b, s):
    m = b.shape[1]
    a = s.alpha
    t = s.T
    is_or = s.rubric == "OR24"
    assert np.all(np.isfinite(z)) and np.isfinite(b[:, 0]).all()
    assert s.rubric in ("SINGLE", "AND", "OR24") and (not is_or or m == 24)
    ok = np.isfinite(b)
    assert ok.all() or (s.rubric == "AND" and (b[~ok] == np.inf).all())
    mn = np.minimum(z, np.where(ok, b, np.inf).min(1))
    mx = np.maximum(z, np.where(ok, b, -np.inf).max(1))
    shape = (len(z), m if is_or else 1)
    lo = np.broadcast_to(mn[:, None], shape).copy()
    hi = np.broadcast_to(mx[:, None], shape).copy()
    if is_or:

        def grad(v):
            # For each pinned coordinate k, r_k=r_Y. All others are capped at r_Y.
            d = np.minimum(v[:, :, None] - b[:, None, :], 0.0).sum(2)
            return (1 - a) * (v - z[:, None]) + a * (d + np.maximum(v - b, 0.0))
    else:

        def grad(v):
            # For input v each rule logit below v is lifted to v.
            return (1 - a) * (v - z[:, None]) + a * np.maximum(v - b, 0.0).sum(1, keepdims=True)

    assert np.all(grad(lo) <= 0) and np.all(grad(hi) >= 0)
    for _ in range(100):
        v = (lo + hi) / 2
        neg = grad(v) < 0
        lo = np.where(neg, v, lo)
        hi = np.where(neg, hi, v)
    v = np.where(abs(grad(lo)) <= abs(grad(hi)), lo, hi)
    resid = abs(grad(v)).max()
    tol = abs(hi - lo).max()
    rindex = np.arange(len(z))
    if is_or:
        ry = np.minimum(b[:, None, :], v[:, :, None])
        ix = np.arange(m)
        ry[:, ix, ix] = v
        assert np.array_equal(ry.max(2), v)
        cost = (1 - a) * kl(v / t, z[:, None] / t) + a * kl(ry / t, b[:, None, :] / t).sum(2)
        best = np.argmin(cost, axis=1)
        anchor = b.argmax(1)
        gap = cost[rindex, anchor] - cost.min(1)
        vstar = v[rindex, anchor]
        best_value = v[rindex, best]
        # Multiple witnesses may be active. Test the pooled verdict as well as the cost.
        drift = np.abs(expit(vstar / t) - expit(best_value / t))
        optimal = cost.min(1)
        pin_count = np.sum(ry[rindex, anchor, :] == vstar[:, None], 1)
        stats = dict(
            max_anchor_cost_gap=max(gap),
            max_anchor_q_gap=max(drift),
            multiple_active=int(sum(pin_count > 1)),
            witnesses=len(z) * m,
        )
    else:
        vstar = v[:, 0]
        best_value = vstar
        ry = np.maximum(b, v)
        assert np.all(ry >= v)
        # Skip the padded positions, which are not rule observations.
        optimal = (1 - a) * kl(vstar / t, z / t) + a * kl(
            np.where(ok, ry, 0) / t, np.where(ok, b, 0) / t
        ).sum(1)
        stats = dict(
            max_anchor_cost_gap=0.0,
            max_anchor_q_gap=0.0,
            multiple_active=int(sum(np.sum(ry == v, 1) > 1)),
            witnesses=len(z),
        )
    assert np.isfinite(optimal).all()
    return expit(best_value / t), dict(
        **stats,
        max_stationarity=resid,
        max_bracket=tol,
        min_cost=optimal.min(),
        sum_cost=optimal.sum(),
    )


def verify(rows, task, temperature=None, alpha=None):
    kind, t, a, _ = TASKS[task]
    s = SimpleNamespace(
        T=t if temperature is None else temperature,
        alpha=a if alpha is None else alpha,
        rubric="OR24" if task == "evade" else kind,
    )
    maximum = 0.0
    mismatches = 0
    for batch in chunks(rows, 128):
        _, q = endpoints(batch, task, s.T, s.alpha)
        b = np.full((len(batch), max(len(r["z_rules"]) for r in batch)), np.inf)
        for j, r in enumerate(batch):
            b[j, : len(r["z_rules"])] = r["z_rules"]
        reference, _ = solve(np.array([r["z_overall"] for r in batch], dtype=float), b, s)
        maximum = max(maximum, float(np.abs(q - reference).max()))
        mismatches += int(np.count_nonzero(q.astype("f") != reference.astype("f")))
    if maximum > 1e-11:
        raise ArithmeticError("Active set disagrees with the independent solver")
    return dict(n=len(rows), max_error=maximum, fp32_differences=mismatches)

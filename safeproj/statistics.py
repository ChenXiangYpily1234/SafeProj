"""Paired cluster resampling, Holm adjustment and the Appendix D.3 sensitivity checks."""

import numpy as np

from .core import compute_proximal_gate, labels, nearest_tier, sigmoid


def _cluster_codes(group_ids, labels, stratify):
    if group_ids is None:
        raise ValueError("provide one question or content ID per row")
    keys = np.asarray(group_ids, dtype=object)
    if keys.shape != labels.shape:
        raise ValueError("row count of group IDs differs")
    if any(
        k is None
        or not str(k).strip()
        or str(k).strip().lower() in ("nan", "missing", "none", "<na>")
        for k in keys
    ):
        raise ValueError("missing group IDs")
    groups, g = np.unique(np.asarray(keys, dtype=str), return_inverse=True)
    count = np.bincount(g)
    if stratify:
        pos = np.bincount(g, weights=labels)
        tag = np.where(pos == 0, 0, np.where(pos == count, 1, 2))
    else:
        tag = np.zeros_like(count)
    return g, count, [np.flatnonzero(tag == key) for key in np.unique(tag)]


def _resample(g, count, strata, coefficients, seed, draws):
    # Group *sums* and actual row count preserve per-sample weighting.
    sums = np.zeros((count.size, coefficients.shape[1]), dtype=np.float64)
    np.add.at(sums, g, coefficients)
    rng = np.random.default_rng(seed)
    totals = np.zeros((draws, sums.shape[1]), dtype=np.float64)
    denom = np.zeros(draws, dtype=np.int64)
    for index in strata:
        batch = max(1, min(250, 1000000 // len(index)))
        for i in range(0, draws, batch):
            j = min(i + batch, draws)
            picked = rng.choice(index, size=(j - i, index.size))
            denom[i:j] += count[picked].sum(axis=1)
            totals[i:j] += sums[picked].sum(axis=1)
    return totals / denom[:, None]


def gate_resamples(y, q0, q1, groups, draws, seed, stratify):
    gate = compute_proximal_gate(y, q0, q1)
    y = np.asarray(y)
    u = np.asarray(q1) - q0
    coeff = np.column_stack(((y - q0) * u, u * u))
    if draws < 1:
        raise ValueError("Require positive resample count")
    return gate, _resample(*_cluster_codes(groups, y, stratify), coeff, seed, draws)


def tail_gate(y, q0, q1, groups, *, draws=800, k=50, seed=42, stratify=False):
    """Leftmost minimizer of the mean of the k worst excess risks in B draws."""
    if not 1 <= k <= draws:
        raise ValueError("Require 1 <= k <= draws")
    gate, coeff = gate_resamples(y, q0, q1, groups, draws, seed, stratify)
    a, d = coeff.T

    def derivative(r):
        # For r>0 rank L/r. At zero use the right limit. Ties go to
        # the larger right derivative, which selects the first minimizer.
        top = np.lexsort((d, r * d - 2 * a))[-k:]
        return (2 * r * d[top] - 2 * a[top]).mean()

    lo, hi = 0.0, float(np.clip(2 * gate.gamma, 0, 1))
    if hi == 0 or derivative(0) >= 0:
        return 0.0
    if derivative(hi) < 0:
        return hi
    for _ in range(120):
        r = (lo + hi) / 2
        if r == lo or r == hi:
            break
        if derivative(r) < 0:
            lo = r
        else:
            hi = r
    return hi


def gate_stability(y, q0, q1, groups, *, draws=10000, seed=42, stratify=False):
    gate, coeff = gate_resamples(y, q0, q1, groups, draws, seed, stratify)
    a, d = coeff.T
    gamma = np.divide(a, d, out=np.zeros_like(d), where=d > 0)
    direct = np.digitize(gamma, [0.25, 0.75]) / 2
    proximal = np.digitize(gamma, [0.625, 0.875]) / 2
    base = nearest_tier(float(np.clip(gate.gamma, 0, 1)))
    return dict(
        draws=draws,
        direct_switch=float(np.mean(direct != base)),
        proximal_switch=float(np.mean(proximal != gate.tier)),
    )


def holm(p_values, slots=None):
    """Include any planned identical pairs in the family size."""
    p = np.asarray(p_values, dtype=float)
    n = p.size if slots is None else slots
    if p.ndim != 1 or not p.size or not np.all((0 <= p) & (p <= 1)) or n < p.size:
        raise ValueError("Invalid p-values or family size")
    idx = np.argsort(p, kind="stable")
    result = np.empty_like(p)
    result[idx] = np.minimum(1.0, np.maximum.accumulate(p[idx] * (n - np.arange(len(p)))))
    return result.tolist()


def weighted_auroc(y, z, weights):
    """Exact weighted Mann-Whitney statistic. Count tied pairs as one half."""
    order = np.argsort(z, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(np.asarray(z)[order])) + 1]
    ranked = np.asarray(y)[order]
    w = np.asarray(weights, dtype=float)[:, order]
    positive = np.add.reduceat(w * ranked, starts, axis=1)
    negative = np.add.reduceat(w * (1 - ranked), starts, axis=1)
    denom = positive.sum(1) * negative.sum(1)
    num = (positive * (negative.cumsum(1) - 0.5 * negative)).sum(1)
    return np.divide(num, denom, out=np.full(len(w), np.nan), where=denom > 0)


def interval(draws, point):
    """Unadjusted percentile interval and centered two-sided bootstrap test."""
    x = np.asarray(draws, dtype=float)
    p = (1 + np.count_nonzero(np.abs(x - point) >= abs(point))) / (len(x) + 1)
    return dict(delta=float(point), ci=np.quantile(x, [0.025, 0.975]).tolist(), p=float(p))


def _weights(inverse, strata, size, rng):
    counts = np.zeros((size, sum(map(len, strata))), dtype=np.int32)
    for ids in strata:
        selected = rng.choice(ids, size=(size, len(ids)))
        np.add.at(counts, (np.arange(size)[:, None], selected), 1)
    return counts[:, inverse].astype(float)


def cluster_weights(y, groups, draws, *, seed=42, stratify=False, sources=None):
    """Yield bounded-size batches. All methods and seeds see the same group weights."""
    if draws < 1:
        raise ValueError("Expected a positive number of draws")
    if sources is not None:
        if stratify or len(sources) != len(y):
            raise ValueError("Invalid source strata")
        # An identically worded problem from another source is sampled separately.
        _cluster_codes(groups, y, False)
        s = np.asarray(sources, dtype=str)
        pairs = np.column_stack((s, np.asarray(groups, dtype=str)))
        keys, inv = np.unique(pairs, return_inverse=True, axis=0)
        inv = inv.reshape(-1)
        strata = [np.flatnonzero(keys[:, 0] == k) for k in np.unique(s)]
    else:
        inv, _, strata = _cluster_codes(groups, y, stratify)
    rng = np.random.default_rng(seed)
    for i in range(0, draws, 128):
        yield _weights(inv, strata, min(128, draws - i), rng)


def paired_tests(
    y,
    logits,
    *,
    reference,
    groups,
    sources=None,
    eligible=None,
    draws=10000,
    seed=42,
    stratify=False,
    slots=None,
):
    """Tables 9/19. Supply {method: [seeds, rows]} for a single fixed split.

    Positive effects favor the reference for both AUROC gains and Brier
    reductions. With sources, specify an optional binary eligibility mask.
    Draw whole problems within each source, then score only eligible rows.
    """
    y = labels(y, len(y))
    arrays = {k: np.asarray(v, dtype=float) for k, v in logits.items()}
    if len(arrays) < 2 or reference not in arrays:
        raise ValueError("Supply the reference and at least one competitor")
    shape = arrays[reference].shape
    if (
        len(shape) != 2
        or not shape[0]
        or shape[1] != len(y)
        or any(a.shape != shape or not np.isfinite(a).all() for a in arrays.values())
    ):
        raise ValueError("All methods need matching seeds and finite logits")
    include = np.ones(len(y), dtype=bool)
    if eligible is not None:
        if sources is None:
            raise ValueError("Eligibility is only used for the conditional analysis")
        include = labels(eligible, len(y)).astype(bool)
    if sources is None:
        masks = [include]
    else:
        s = np.asarray(sources)
        if s.shape != y.shape:
            raise ValueError("Mismatched source labels")
        masks = [include & (s == k) for k in np.unique(s)]
    if any(set(y[m]) != {0, 1} for m in masks):
        raise ValueError("Every stratum must contain both classes")
    errors = {k: ((sigmoid(a) - y) ** 2).mean(0) for k, a in arrays.items()}
    rivals = [k for k in arrays if k != reference]
    metrics = ["auroc", "brier"] if sources is None else ["conditional_auroc"]

    def calculate(w):
        scores = {}
        for name, a in arrays.items():
            auroc = np.zeros(len(w))
            for m in masks:
                weight = w[:, m]
                auc = np.mean([weighted_auroc(y[m], z[m], weight) for z in a], axis=0)
                auroc += auc * (weight @ (1 - y[m]))
            auroc /= w @ (include * (1 - y))
            # Negate Brier so both paired differences favor the reference.
            scores[name] = (
                [auroc] if sources is not None else [auroc, -(w @ errors[name]) / w.sum(1)]
            )
        return np.column_stack(
            [x - z for k in rivals for x, z in zip(scores[reference], scores[k], strict=True)]
        )

    point = calculate(np.ones((1, len(y))))[0]
    if draws < 1:
        raise ValueError("Expected positive draw count")
    parts = []
    accepted = rejected = 0
    # Discard class-degenerate draws jointly for every comparison.
    for weights in cluster_weights(
        y, groups, 20 * draws + 128, seed=seed, stratify=stratify, sources=sources
    ):
        valid = np.ones(len(weights), dtype=bool)
        for m in masks:
            valid &= (weights[:, m] @ y[m] > 0) & (weights[:, m] @ (1 - y[m]) > 0)
        idx = np.flatnonzero(valid)[: draws - accepted]
        if len(idx):
            parts.append(calculate(weights[idx]))
            accepted += len(idx)
        if accepted == draws:
            rejected += int(idx[-1] + 1 - len(idx))
            break
        rejected += len(weights) - len(idx)
    if accepted < draws:
        raise ValueError("Too many class-degenerate resamples")
    dist = np.concatenate(parts)
    results = []
    for name in rivals:
        for metric in metrics:
            j = len(results)
            results.append(
                dict(
                    reference=reference,
                    competitor=name,
                    metric=metric,
                    valid=draws,
                    discarded=rejected,
                    **interval(dist[:, j], point[j]),
                )
            )
    adjusted = holm([r["p"] for r in results], slots)
    for r, p in zip(results, adjusted, strict=True):
        r["p_holm"] = p
    return results

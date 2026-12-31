"""Portable continuous gate. NumPy only. No training, file or device side effects.

The audit used 10,000 draws with a common fixed seed (42), 5% empirical upper
tail, whole questions for math, and complete content clusters stratified by
label composition for visual tasks. Use the existing full-precision q0, q1.
No additional temperature transform. Input must be aligned by sample ID first.
"""
from dataclasses import asdict, dataclass
import numpy as np

_N = 10000
_TOP = 500

@dataclass(frozen=True)
class Decision:
    rho: float
    direct: float
    proximal: float
    teacher_tail: float
    gamma: float | None
    cap: float
    rows: int
    groups: int
    teacher_excess: float
    teacher_excess_upper_tail: float
    teacher_draw_harm: float
    proxy_excess_upper_tail: float | None
    uses_reference_students: bool

    def as_dict(self):
        return asdict(self)

    def targets(self, train_q0, train_q1):
        """Train a real KD student on this target or reuse a matching checkpoint."""
        a = _probabilities(train_q0, "train_q0")
        b = _probabilities(train_q1, "train_q1")
        if a.shape != b.shape or a.ndim != 1:
            raise ValueError("one pair of ordered training targets per row required")
        return a + self.rho * (b - a)


def _probabilities(source, label):
    a = np.asarray(source, dtype=np.float64)
    if not (a.size and np.all(np.isfinite(a)) and a.min() >= 0 and a.max() <= 1):
        raise ValueError(label + " must contain finite probabilities in [0,1]")
    return a


def _coefficients(a, b, labels):
    u = b - a
    c = np.stack(((labels - a) * u, u * u), axis=-1)
    # Compute the loss for each seed before averaging, never ensemble logits.
    return c if c.ndim == 2 else c.mean(axis=0)


def _cluster_codes(group_ids, labels, stratify):
    if group_ids is None:
        raise ValueError("provide one question or content ID per row")
    keys = np.asarray(group_ids, dtype=object)
    if keys.shape != labels.shape:
        raise ValueError("row count of group IDs differs")
    if any(k is None or not str(k).strip() or str(k).strip().lower() in
           ("nan", "missing", "none", "<na>") for k in keys):
        raise ValueError("missing group IDs")
    groups, g = np.unique(np.asarray(keys, dtype=str), return_inverse=True)
    count = np.bincount(g)
    if stratify:
        pos = np.bincount(g, weights=labels)
        tag = np.where(pos == 0, 0, np.where(pos == count, 1, 2))
    else:
        tag = np.zeros_like(count)
    return g, count, [np.flatnonzero(tag == key) for key in np.unique(tag)]


def _resample(g, count, strata, coefficients, seed):
    # Group *sums* and actual row count preserve per-sample weighting.
    sums = np.zeros((count.size, coefficients.shape[1]), dtype=np.float64)
    np.add.at(sums, g, coefficients)
    rng = np.random.default_rng(seed)
    totals = np.zeros((_N, sums.shape[1]), dtype=np.float64)
    denom = np.zeros(_N, dtype=np.int64)
    for index in strata:
        batch = max(1, min(250, 1000000 // len(index)))
        for i in range(0, _N, batch):
            j = min(i + batch, _N)
            draws = rng.choice(index, size=(j-i, index.size))
            denom[i:j] += count[draws].sum(axis=1)
            totals[i:j] += sums[draws].sum(axis=1)
    return totals / denom[:, None]


def _tail(r, co):
    # At r>0 rank by excess/r. At zero take the right limit.
    # Break ties in favor of a larger right derivative.
    c, d = co.T
    z = r * d - 2 * c
    top = np.lexsort((d, z))[-_TOP:]
    return float(z[top].mean()), float((2*r*d[top] - 2*c[top]).mean())


def _boundary(hi, keep_lower):
    lo = 0.0
    for _ in range(120):
        x = (hi + lo) / 2
        if x == hi or x == lo:
            break
        if keep_lower(x):
            lo = x
        else:
            hi = x
    return lo, hi


def _optimize(limit, co):
    if limit == 0 or _tail(0., co)[1] >= 0:
        return 0.
    if _tail(limit, co)[1] < 0:
        return float(limit)
    return _boundary(float(limit), lambda x: _tail(x, co)[1] < 0)[1]


def select_continuous(q0, q1, y, group_ids, *, stratify_labels=False,
                      reference_raw=None, reference_full=None, seed=42):
    """Return an unrounded correction weight for one fixed teacher projection.

    q0, q1, y, group_ids must be 1-D with identical row order. Use group IDs
    shared by all rows in each independent unit. Only when rows really are
    independent should individual sample IDs be used. Visual tasks in this
    audit set stratify_labels=True. Both optional reference student arrays
    must be paired by seed and sample and have shape (seeds, rows). Each input
    is an uncalibrated probability, never a logit or a hard prediction.
    """
    a = _probabilities(q0, "q0")
    b = _probabilities(q1, "q1")
    labels = np.asarray(y, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or a.shape != labels.shape:
        raise ValueError("aligned one-dimensional Dev arrays required")
    if not np.isin(labels, (0., 1.)).all():
        raise ValueError("labels must be binary")
    g, count, strata = _cluster_codes(group_ids, labels, stratify_labels)
    x = _coefficients(a, b, labels)
    c, d = x.mean(axis=0)
    if (reference_raw is None) != (reference_full is None):
        raise ValueError("provide both reference arrays or neither")
    uses_ref = reference_raw is not None
    if uses_ref:
        p = _probabilities(reference_raw, "reference_raw")
        z = _probabilities(reference_full, "reference_full")
        if p.ndim != 2 or p.shape != z.shape or p.shape[1] != a.size:
            raise ValueError("references must share shape (seeds, Dev rows)")
        x = np.column_stack((x, _coefficients(p, z, labels)))
    draws = _resample(g, count, strata, x, seed)
    teacher = draws[:, :2]
    if d == 0:
        gamma, plain, prox, cap = None, 0., 0., 0.
    else:
        gamma = float(c / d)
        plain = float(np.clip(gamma, 0., 1.))
        prox = float(np.clip(2*gamma-1, 0., 1.))
        cap = float(np.clip(2*gamma, 0., 1.))
        if _tail(0., teacher)[0] >= 0:
            cap = 0.
        elif _tail(cap, teacher)[0] > 0:
            cap = _boundary(cap, lambda r: _tail(r, teacher)[0] <= 0)[0]
    target_weight = _optimize(cap, teacher)
    rho = _optimize(cap, draws[:, 2:]) if uses_ref else target_weight
    proxy_tail = rho * _tail(rho, draws[:, 2:])[0] if uses_ref else None
    excess = rho * (rho * teacher[:, 1] - 2 * teacher[:, 0])
    return Decision(rho, plain, prox, target_weight, gamma, cap, len(a),
                    int(count.size), float(rho*(rho*d-2*c)),
                    rho*_tail(rho, teacher)[0], float(np.mean(excess > 0)),
                    proxy_tail, uses_ref)


"""One seed per call. Fit thresholds and Platt scaling exclusively on Dev."""

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from .core import labels, risk_decomposition
from .data import align, disjoint


def scores(rows):
    y = labels([r["label"] for r in rows], len(rows))
    z = np.asarray([r["logit"] for r in rows], dtype=np.float64)
    if z.shape != y.shape or not np.isfinite(z).all() or len(np.unique(y)) != 2:
        raise ValueError("Metrics require finite scalar logits and both classes")
    return y, z, expit(z)


def best_threshold(y, p):
    """Smallest Dev macro-F1 maximizer. Equality predicts Yes (Appendix B.3)."""
    thresholds = np.unique(np.r_[0.0, p, 0.5, 1.0])
    fn = np.searchsorted(np.sort(p[y == 1]), thresholds)
    tn = np.searchsorted(np.sort(p[y == 0]), thresholds)
    tp, fp = (y == 1).sum() - fn, (y == 0).sum() - tn
    macro = tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn)
    return float(thresholds[macro.argmax()])


def fit_platt(y, z):
    """Fit a monotone logistic map on the unscaled student margins."""

    def objective(ab):
        x = ab[0] * z + ab[1]
        residual = expit(x) - y
        return np.sum(np.logaddexp(0, x) - y * x), np.array([residual @ z, residual.sum()])

    result = minimize(
        objective,
        [1e-6, 0],
        jac=True,
        method="L-BFGS-B",
        bounds=[(1e-6, 100), (None, None)],
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not result.success and np.linalg.norm(result.jac) > 1e-4:
        raise ValueError(f"Platt fit failed: {result.message}")
    return result.x


def conditional_auroc(y, z, sources):
    """Weight each within-source AUROC by its hidden-error count (Eq. in E.1)."""
    total = 0.0
    errors = int((y == 0).sum())
    if not errors:
        raise ValueError("No hidden errors in the selected subset")
    for name in np.unique(sources):
        mask = sources == name
        count = int((y[mask] == 0).sum())
        if count:
            if count == mask.sum():
                raise ValueError("A source with hidden errors needs at least one valid solution")
            total += count * roc_auc_score(y[mask], z[mask])
    return float(total / errors)


def hidden_errors(rows, y, z, p, t90):
    source = np.array([r["source"] for r in rows])
    correct = labels([r["final_answer_correct"] for r in rows], len(y)).astype(bool)
    if np.any((y == 1) & ~correct):
        raise ValueError("Valid solutions must have a correct final answer")

    def conditional(mask):
        return conditional_auroc(y[mask], z[mask], source[mask])

    result = dict(
        t90=float(t90),
        conditional_auroc=conditional(correct),
        pooled_auroc=float(roc_auc_score(y[correct], z[correct])),
        reject=float((p[correct & (y == 0)] < t90).mean()),
        retain=float((p[correct & (y == 1)] >= t90).mean()),
    )
    if any("overlap_prm_train" in r for r in rows):
        overlap = labels([r["overlap_prm_train"] for r in rows], len(y)).astype(bool)
        result["excluded_auroc"] = conditional(correct & ~overlap)
    return result


def evaluate(dev, test, dev_targets=None):
    """Report uncalibrated metrics on a 0–1 scale, plus a separate Platt Brier."""
    disjoint(dev, test)
    yd, zd, pd = scores(dev)
    threshold = best_threshold(yd, pd)
    a, b = fit_platt(yd, zd)
    y, z, p = scores(test)
    bins = np.minimum((p * 15).astype(int), 14)
    result = dict(
        n=len(y),
        auroc=float(roc_auc_score(y, z)),
        ap=float(average_precision_score(y, z)),
        brier=float(np.mean((p - y) ** 2)),
        platt_brier=float(np.mean((expit(a * z + b) - y) ** 2)),
        ece=float(abs(np.bincount(bins, weights=p - y)).sum() / len(y)),
        threshold=threshold,
    )
    for t, suffix in ((threshold, ""), (0.5, "_05")):
        pred = p >= t
        result["accuracy" + suffix] = float((pred == y).mean())
        result["macro_f1" + suffix] = float(f1_score(y, pred, average="macro"))
    if any("final_answer_correct" in r for r in test):
        valid = np.sort(pd[yd == 1])
        result.update(hidden_errors(test, y, z, p, valid[-math.ceil(0.9 * len(valid))]))
    if dev_targets is not None:
        result["dev_risk"] = risk_decomposition(yd, align(dev, dev_targets), pd)
    return result

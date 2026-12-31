"""NumPy-only binary metrics and paired bootstrap for HM Dev."""

import math
import numpy as np


def binary_metrics(labels, probabilities):
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if len(y) == 0 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Empty or invalid evaluation scores")
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    if not pos or not neg:
        raise ValueError("Both labels are required")
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    ranks = np.empty(len(p), dtype=np.float64)
    i = 0
    while i < len(p):
        j = i + 1
        while j < len(p) and sorted_p[j] == sorted_p[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    auc = (ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)
    descending = np.argsort(-p, kind="mergesort")
    ys = y[descending]
    cumulative_tp = np.cumsum(ys == 1)
    cumulative_fp = np.cumsum(ys == 0)
    keep = np.r_[p[descending][:-1] != p[descending][1:], True]
    tp, fp = cumulative_tp[keep], cumulative_fp[keep]
    recall_curve, fpr_curve = tp / pos, fp / neg
    precision_curve = tp / np.maximum(tp + fp, 1)
    ap = float(np.sum((recall_curve - np.r_[0.0, recall_curve[:-1]]) * precision_curve))
    recall5 = float(np.max(recall_curve[fpr_curve <= 0.05], initial=0.0))
    recall10 = float(np.max(recall_curve[fpr_curve <= 0.10], initial=0.0))
    predictions = p >= 0.5
    tp0 = int(np.sum((y == 1) & predictions)); fn0 = pos - tp0
    tn0 = int(np.sum((y == 0) & ~predictions)); fp0 = neg - tn0
    f1_pos = 2 * tp0 / max(2 * tp0 + fp0 + fn0, 1)
    f1_neg = 2 * tn0 / max(2 * tn0 + fp0 + fn0, 1)
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    bins = np.minimum((p * 15).astype(int), 14)
    ece = 0.0
    for b in range(15):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return {
        "n": int(len(y)), "positive": pos, "negative": neg,
        "auroc": float(auc), "ap": float(ap), "macro_f1_at_0_5": float((f1_pos + f1_neg) / 2),
        "positive_precision_at_0_5": float(tp0 / max(tp0 + fp0, 1)),
        "positive_recall_at_0_5": float(tp0 / pos), "fixed_threshold_fpr": float(fp0 / neg),
        "recall_at_5pct_fpr": recall5, "recall_at_10pct_fpr": recall10,
        "brier": float(np.mean((p - y) ** 2)),
        "nll": float(-np.mean(y * np.log(clipped) + (1-y) * np.log1p(-clipped))),
        "ece_15_equal_width": float(ece),
    }


def macro_f1_at_threshold(labels, probabilities, threshold):
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    pred = p >= float(threshold)
    pos, neg = y == 1, y == 0
    tp, fp, fn = np.sum(pred & pos), np.sum(pred & neg), np.sum(~pred & pos)
    tn, fn_neg, fp_neg = np.sum(~pred & neg), fp, fn
    f1_pos = 2 * tp / max(2 * tp + fp + fn, 1)
    f1_neg = 2 * tn / max(2 * tn + fn_neg + fp_neg, 1)
    return float((f1_pos + f1_neg) / 2)


def best_dev_threshold(labels, probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    candidates = np.unique(np.r_[0.0, p, 0.5, 1.0])
    scored = [(macro_f1_at_threshold(labels, p, t), float(t)) for t in candidates]
    score, threshold = max(scored, key=lambda pair: (pair[0], -pair[1]))
    return {"threshold": threshold, "macro_f1": score, "candidate_count": int(len(candidates))}


def paired_stratified_bootstrap(labels, left, right, *, draws=2000, seed=42):
    y = np.asarray(labels, dtype=np.int64)
    l = np.asarray(left, dtype=np.float64)
    r = np.asarray(right, dtype=np.float64)
    groups = [np.flatnonzero(y == cls) for cls in (0, 1)]
    rng = np.random.default_rng(seed)
    draws_idx = np.concatenate([rng.choice(g, (draws, len(g)), replace=True) for g in groups], axis=1)
    keys = ("auroc", "ap", "macro_f1_at_0_5", "recall_at_5pct_fpr", "recall_at_10pct_fpr", "brier")
    samples = {key: [] for key in keys}
    for indices in draws_idx:
        ml, mr = binary_metrics(y[indices], l[indices]), binary_metrics(y[indices], r[indices])
        for key in keys:
            samples[key].append(ml[key] - mr[key])
    result = {}
    for key, values in samples.items():
        arr = np.asarray(values)
        low, high = np.quantile(arr, [0.025, 0.975])
        # Two-sided centered bootstrap sign test; zero differences count half.
        p_two = min(1.0, 2 * min(float(np.mean(arr <= 0)), float(np.mean(arr >= 0))))
        result[key] = {"delta": float(binary_metrics(y, l)[key] - binary_metrics(y, r)[key]),
                       "ci95": [float(low), float(high)], "p_two_sided": p_two}
    return result

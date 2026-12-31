import numpy as np
from scipy.stats import rankdata


def weights(y, g, math):
    rng = np.random.default_rng(42)
    n = len(y)
    if math:
        _, idx = np.unique(g, return_inverse=True)
        sets = [np.arange(idx.max() + 1)]
    else:
        sets = [np.flatnonzero(y == c) for c in np.unique(y)]
    w = np.ones((10001, n), np.uint8)
    for a in sets:
        k = len(a)
        for start in range(1, 10001, 100):
            ix = rng.integers(k, size=(100, k)) + np.arange(100)[:, None] * k
            b = np.bincount(ix.ravel(), minlength=100 * k).reshape(100, k)
            if math:
                w[start : start + 100] = b[:, idx]
            else:
                w[start : start + 100, a] = b
    return w


def ci(r, k, v):
    r[k], r[k + "_lo"], r[k + "_hi"] = v[0], *np.nanpercentile(v[1:], [2.5, 97.5])


def stats(r, w, **d):
    a = w @ np.column_stack(list(d.values()) + [np.ones(w.shape[1])]).astype(float)
    for k, x in zip(d, a.T):
        ci(r, k, x / a[:, -1])


def mid(w, x):
    o = x.argsort()
    v = x[o]
    i = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    z = np.add.reduceat(w[:, o], i, axis=1, dtype=float)
    return (z.cumsum(1) - z / 2)[:, np.searchsorted(v[i], x)]


def assoc(w, x, ys, c):
    out = []
    for start in range(0, len(w), 200):
        b = w[start : start + 200].astype(float)
        b /= b.sum(1)[:, None]

        def rank(v):
            a = mid(b, v) - 0.5
            return a / np.sqrt((b * a * a).sum(1))[:, None]

        rx = b * rank(x)
        X = np.c_[np.ones(len(x)), c, x]
        beta = np.linalg.pinv(
            (b @ (X[:, :, None] * X[:, None, :]).reshape(len(x), -1)).reshape(
                -1, X.shape[1], X.shape[1]
            )
        )[:, -1]
        out.append(
            np.array(
                [
                    [(rx * rank(v)).sum(1), (beta * (b @ (X * v[:, None]))).sum(1)]
                    for v in ys
                ]
            )
        )
    return np.concatenate(out, axis=-1)


def auc(w, y, p):
    if len(set(y)) < 2:
        return np.full(len(w), np.nan)
    vals = []
    for i in range(0, len(w), 300):
        b = w[i : i + 300].astype(float)
        a = b * y
        vals.append((a * mid(b * (1 - y), p)).sum(1) / ((b @ y) * (b @ (1 - y))))
    return np.concatenate(vals)

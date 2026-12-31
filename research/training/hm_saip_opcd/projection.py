"""Closed-form weighted Bernoulli I-projection for HM necessary conditions."""

from __future__ import annotations

import numpy as np
from scipy.special import expit


def project_logits(z_y, z_a, z_p, alpha: float):
    """Project logits onto r_y <= r_a and r_y <= r_p.

    The objective is the weighted sum of Bernoulli KL(projected || source),
    with w_y=1-alpha and w_a=w_p=alpha/2.  The returned tuple contains the
    projected logits (y, a, p) and an active-set code (0, 1, or 2).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    y, a, p = np.broadcast_arrays(
        np.asarray(z_y, dtype=np.float64), np.asarray(z_a, dtype=np.float64),
        np.asarray(z_p, dtype=np.float64),
    )
    if not (np.isfinite(y).all() and np.isfinite(a).all() and np.isfinite(p).all()):
        raise ValueError("projection inputs must be finite logits")
    wy, wr = 1.0 - alpha, alpha / 2.0
    low_is_a = a <= p
    low = np.where(low_is_a, a, p)
    high = np.where(low_is_a, p, a)
    pool_low = (wy * y + wr * low) / (wy + wr)
    both = (y > low) & (pool_low > high)
    one = (y > low) & ~both
    pooled = np.where(both, (wy * y + wr * a + wr * p) / (wy + 2.0 * wr),
                      np.where(one, pool_low, y))
    out_a = np.where(one & low_is_a, pooled, a)
    out_p = np.where(one & ~low_is_a, pooled, p)
    out_a = np.where(both, pooled, out_a)
    out_p = np.where(both, pooled, out_p)
    active = np.where(both, 2, np.where(one, 1, 0)).astype(np.int8)
    if np.any(pooled > out_a + 1e-12) or np.any(pooled > out_p + 1e-12):
        raise ArithmeticError("projection failed the necessary-condition constraints")
    return pooled, out_a, out_p, active


def probability(logit):
    return expit(np.asarray(logit, dtype=np.float64))

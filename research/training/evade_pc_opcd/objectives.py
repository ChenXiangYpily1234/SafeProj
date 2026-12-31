"""PC-OPCD strict-OR projection and matched reverse-KL objectives."""
import numpy as np
from scipy.special import expit
import torch
from torch.nn import functional as F


def strict_or(logits, beta=2.0):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 1 or logits.size < 2 or not np.isfinite(logits).all() or beta <= 0:
        raise ValueError("Expected finite overall and rule logits and positive beta")
    z, rules = np.clip(logits, -30, 30)[0], np.clip(logits, -30, 30)[1:]
    overall, probabilities = expit(z), expit(rules)
    if overall < probabilities.max():
        low, high = z, rules.max()
        for _ in range(64):
            mid = (low + high) / 2
            if mid - z - beta * np.maximum(rules - mid, 0).sum() < 0:
                low = mid
            else:
                high = mid
        overall = expit((low + high) / 2)
        return np.r_[overall, np.minimum(probabilities, overall)], "lower"
    if overall > probabilities.sum():
        low, high = 0., 128. * max(1., beta)
        for _ in range(64):
            mid = (low + high) / 2
            if expit(z-mid) > expit(rules+mid/beta).sum():
                low = mid
            else:
                high = mid
        dual = (low+high)/2
        return np.r_[expit(z-dual), expit(rules+dual/beta)], "upper"
    return np.r_[overall, probabilities], "none"


def noisy_or(rule_logits):
    return -np.expm1(-np.logaddexp(0., rule_logits).sum())


def pgm_margin(logits, weights):
    """Exact marginal for the star MLN of soft rule -> violation implications."""
    logits, weights = np.asarray(logits), np.asarray(weights)
    rules = logits[..., 1:]
    normalizer = np.logaddexp(0, rules)
    log_satisfied_partition = (np.logaddexp(0, rules-weights)-normalizer).sum(axis=-1)
    return logits[..., 0]-log_satisfied_partition


def token_rkl(student, teacher):
    if student.shape != teacher.shape:
        raise ValueError("RKL supports differ")
    log_student = F.log_softmax(student.float(), dim=-1)
    log_teacher = F.log_softmax(teacher.detach().float(), dim=-1)
    return (log_student.exp()*(log_student-log_teacher)).sum(-1)


def decision_rkl(logits, probability):
    target = torch.as_tensor(probability, device=logits.device, dtype=torch.float32).clamp(1e-7, 1-1e-7)
    return token_rkl(logits, torch.stack((torch.log1p(-target), target.log())).view_as(logits)).mean()

"""PC-OPCD strict-OR projection and matched reverse-KL objectives."""
import numpy as np
from scipy.special import expit
import torch
from torch.nn import functional as F


def witness_or_logits(logits, alpha):
    """Equal-weight Bernoulli I-projection onto r_Y = max_i r_i, in logit space."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 0 or logits.shape[-1] < 2 or not np.isfinite(logits).all() or not 0 <= alpha <= 1:
        raise ValueError("Expected finite overall/rule logits and alpha in [0, 1]")
    overall, rules = logits[..., :1], logits[..., 1:]
    sorted_rules = np.sort(rules, axis=-1)[..., ::-1]
    count = np.arange(1, rules.shape[-1] + 1)
    pooled = ((1 - alpha) * overall + alpha * np.cumsum(sorted_rules, axis=-1)) / (
        1 + (count - 1) * alpha)
    next_rule = np.pad(sorted_rules[..., 1:], [(0, 0)] * (rules.ndim - 1) + [(0, 1)],
                       constant_values=-np.inf)
    active = np.argmax(pooled >= next_rule, axis=-1, keepdims=True)
    target = np.take_along_axis(pooled, active, axis=-1)
    fitted_rules = np.minimum(rules, target)
    winner = np.argmax(rules, axis=-1, keepdims=True)
    np.put_along_axis(fitted_rules, winner, target, axis=-1)
    return np.concatenate((target, fitted_rules), axis=-1)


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


def token_rkl(student, teacher, block_size=8192):
    if student.shape != teacher.shape:
        raise ValueError("RKL supports differ")
    student = student.float()
    teacher = teacher.detach().float()
    student_norm = student.logsumexp(dim=-1)
    teacher_norm = teacher.logsumexp(dim=-1)
    total = torch.zeros_like(student_norm)
    for start in range(0, student.shape[-1], block_size):
        log_p = student[..., start:start+block_size]-student_norm.unsqueeze(-1)
        log_q = teacher[..., start:start+block_size]-teacher_norm.unsqueeze(-1)
        total = total + (log_p.exp()*(log_p-log_q)).sum(-1)
    return total


def grouped_rkl(student, teacher, top_k):
    if top_k >= student.shape[-1]:
        return token_rkl(student, teacher)
    ids = student.detach().topk(top_k, dim=-1).indices
    mask = torch.zeros_like(student, dtype=torch.bool).scatter(-1, ids, True)
    def buckets(logits):
        logits = logits.float()
        other = logits.masked_fill(mask, float("-inf")).logsumexp(-1, keepdim=True)
        return torch.cat((logits.gather(-1, ids), other), dim=-1)
    return token_rkl(buckets(student), buckets(teacher.detach()))


def bernoulli_rkl(student_margin, target_margin):
    z = student_margin.float()
    target = torch.as_tensor(target_margin, device=z.device, dtype=torch.float32).detach()
    return (z.sigmoid()*(z-target)+F.softplus(target)-F.softplus(z)).mean()


def combine(evidence, count, verdict, segmented):
    if count == 0:
        return verdict
    if segmented:
        return .5*evidence+.5*verdict
    return (count*evidence+verdict)/(count+1)

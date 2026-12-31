"""Table 2 binary adaptations on a Yes-minus-No margin (Appendix B.2)."""

import math

import torch
from torch.nn import functional as F


def verdict_loss(mode, student, teacher, temperature, step, total):
    """One loss per row. Only the student has gradients. Steps are one-based.

    For the four dynamic competitors, teacher holds *raw* logits. For
    ordinary BCE it holds the locked probability. No extra T-squared factor
    was used in the experiments.
    """
    if not 1 <= step <= total or not 0 < temperature < math.inf or student.shape != teacher.shape:
        raise ValueError("Invalid schedule, temperature or binary batch")
    teacher = teacher.detach()
    if mode == "veto-raw":
        fraction = (total - step) / max(1, total - 1)
        teacher = (teacher / temperature + fraction * student.detach()).sigmoid()

    if mode not in ("csd", "aed", "amid"):
        return F.binary_cross_entropy_with_logits(student, teacher, reduction="none")

    def log_prob(x):
        return torch.stack([x, torch.zeros_like(x)], dim=-1).log_softmax(-1)

    s, t = student / temperature, teacher / temperature
    log_q, log_p = log_prob(s), log_prob(t)
    q, p = log_q.exp(), log_p.exp()
    if mode == "csd":
        return 0.5 * q.detach().prod(-1) * (s - t).square()
    if mode == "aed":
        weight = 1 + (p * log_p).sum(-1, keepdim=True) / math.log(2)
        return (q * ((1 - weight) * log_q - weight * log_p)).sum(-1)

    # AMiD. The assistant distribution remains differentiable.
    a, b = 0.2, 0.7
    u = (0.1 * p.square() + 0.9 * q.square()).clamp_min(torch.finfo(q.dtype).tiny).sqrt()
    r = u / u.sum(-1, keepdim=True)
    div = (a * p ** (a + b) + b * r ** (a + b)) / (a + b) - p**a * r**b
    return (div / (a * b)).sum(-1)

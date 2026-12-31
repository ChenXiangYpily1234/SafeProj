"""Weighted Bernoulli KL projection and minimum-change gating (Sections 3.1–3.4)."""

import math
from dataclasses import dataclass

import numpy as np


def sigmoid(x):
    """Stable logistic function for scalars and arrays."""
    return np.exp(-np.logaddexp(0.0, -np.asarray(x, dtype=np.float64)))


def joint_projection(z_overall, z_rules, temperature, local_weight, constraint):
    """Return the optimal verdict and revised checks in their input order (Eqs. 1–2).

    Inputs are unscaled Yes-minus-No margins. Every check has weight alpha,
    irrespective of the number of checks. For tied OR maxima we pin the first.
    """
    kind = constraint.upper()
    alpha, value = float(local_weight), float(z_overall)
    rules = np.asarray(z_rules, dtype=np.float64)
    if kind not in {"SINGLE", "OR", "AND"}:
        raise ValueError("Expected SINGLE, OR or AND")
    if not (0 < alpha < 1 and 0 < temperature < math.inf):
        raise ValueError("Require 0 < alpha < 1 and a finite positive temperature")
    if rules.ndim != 1 or not rules.size or (kind == "SINGLE" and rules.size != 1):
        raise ValueError("Supply one rule for SINGLE and a nonempty vector otherwise")
    if not math.isfinite(value) or not np.isfinite(rules).all():
        raise ValueError("Margins must be finite")

    is_or = kind == "OR"
    order = np.argsort(-rules if is_or else rules, kind="stable")
    mass = 1 - alpha
    for i, index in enumerate(order):
        candidate = float(rules[index])
        # Equality with the maximum requires one witness even when Y is larger.
        if is_or:
            if i and candidate <= value:
                break
        elif candidate >= value:
            break
        value = (mass * value + alpha * candidate) / (mass + alpha)
        mass += alpha

    verdict = float(sigmoid(value / temperature))
    checks = sigmoid(rules / temperature)
    if is_or:
        checks = np.minimum(checks, verdict)
        checks[order[0]] = verdict
    else:
        checks = np.maximum(checks, verdict)
    return verdict, checks


def saip_project_logits(z_overall, z_rules, temperature, local_weight, constraint="OR"):
    return joint_projection(z_overall, z_rules, temperature, local_weight, constraint)[0]


def saip_project_batch(z_overall, z_rules, temperature, local_weight, constraint="OR"):
    """Project a batch, allowing a different number of steps per solution."""
    return np.array(
        [
            saip_project_logits(z, rules, temperature, local_weight, constraint)
            for z, rules in zip(z_overall, z_rules, strict=True)
        ]
    )


def _probabilities(x, y):
    a, b = (np.asarray(v, dtype=np.float64) for v in (x, y))
    if not a.size or a.shape != b.shape:
        raise ValueError("Probabilities must be nonempty and aligned")
    if not all(np.all((0 <= v) & (v <= 1)) for v in (a, b)):
        raise ValueError("Expected finite probabilities in [0, 1]")
    return a, b


def labels(y, n):
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (n,) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected one binary label per sample")
    return y


def nearest_tier(rho: float) -> float:
    """Round to the nearest half, with both ties going up."""
    if not 0 <= rho <= 1:
        raise ValueError("rho must be in [0, 1]")
    return 0.0 if rho < 0.25 else 0.5 if rho < 0.75 else 1.0


@dataclass(frozen=True)
class ProximalGate:
    risk_q0: float
    risk_q1: float
    direction_energy: float
    gamma: float
    rho_prox: float
    tier: float


def compute_proximal_gate(y, q0, q1) -> ProximalGate:
    """Fit one shared weight per teacher, task and budget on labeled Dev only."""
    a, b = _probabilities(q0, q1)
    if a.ndim != 1:
        raise ValueError("Gate inputs must be vectors")
    y = labels(y, len(a))
    u = b - a
    r0, r1 = (float(np.mean((q - y) ** 2)) for q in (a, b))
    d = float(np.mean(u**2))
    gamma = float(np.mean((y - a) * u)) / d if d else 0.0
    # Eq. 6, using the factored risk difference for small movements.
    gain = float(np.mean(u * ((y - a) + (y - b))))
    rho = min(1.0, max(0.0, gain / d)) if d else 0.0
    return ProximalGate(r0, r1, d, gamma, rho, nearest_tier(rho))


def fixed_target(q0, q1, rho: float, eps: float = 1e-6):
    """Interpolate once before training. Set eps=0 for unclipped risk analysis."""
    a, b = _probabilities(q0, q1)
    if not 0 <= rho <= 1 or not 0 <= eps < 0.5:
        raise ValueError("Require rho in [0, 1] and eps in [0, 0.5)")
    return np.clip(b if rho == 1 else a + rho * (b - a), eps, 1 - eps)


def risk_decomposition(y, target, student):
    """Eq. 4 for one seed. Average the terms across seeds after decomposition."""
    q, p = _probabilities(target, student)
    if p.ndim != 1:
        raise ValueError("Expected one probability per sample")
    y = labels(y, len(p))
    return dict(
        target=float(np.mean((q - y) ** 2)),
        imitation=float(np.mean((p - q) ** 2)),
        cross=float(2 * np.mean((q - y) * (p - q))),
        student=float(np.mean((p - y) ** 2)),
    )


def kl_trust_weight(q_target, q0):
    """Eq. 8, applied only to the optional OPCD evidence loss."""
    q, p = (np.clip(x, 1e-6, 1 - 1e-6) for x in _probabilities(q_target, q0))
    kl = q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p))
    return np.exp(-np.maximum(0, kl))

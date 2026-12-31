"""SafeProj for binary knowledge distillation."""

from .core import (
    compute_proximal_gate,
    fixed_target,
    joint_projection,
    kl_trust_weight,
    nearest_tier,
    risk_decomposition,
    saip_project_batch,
    saip_project_logits,
)

__all__ = [
    "compute_proximal_gate",
    "fixed_target",
    "joint_projection",
    "kl_trust_weight",
    "nearest_tier",
    "risk_decomposition",
    "saip_project_batch",
    "saip_project_logits",
]

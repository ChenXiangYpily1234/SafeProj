"""Tiny, read-only comparisons with function definitions in the experiment sources."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from safeproj.core import compute_proximal_gate, joint_projection, kl_trust_weight
from safeproj.statistics import tail_gate

ROOT = Path(__file__).resolve().parents[1] / "research"


@pytest.mark.parametrize("name", ["AMiD", "CSD", "AED"])
@pytest.mark.parametrize("temperature", [3.0, 4.0])
def test_loss_and_gradient_match_table2(name, temperature):
    torch = pytest.importorskip("torch")
    from safeproj.losses import verdict_loss

    ref = runpy.run_path(str(ROOT / "results/round9_2026_4comp_v2/losses.py"))["objective"]
    z = torch.tensor([-10.0, -1.0, 0.0, 0.8, 7.0], dtype=torch.float64, requires_grad=True)
    teacher = torch.tensor([3.0, -4.0, 0.1, 0.3, -2.0], dtype=torch.float64)
    actual = verdict_loss(name.lower(), z, teacher, temperature, 2, 8)
    expected = ref(name, z, teacher, temperature)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-14)
    grads = [torch.autograd.grad(x.sum(), z)[0] for x in (actual, expected)]
    torch.testing.assert_close(*grads, rtol=1e-12, atol=1e-14)


def test_projection_gate_and_kltrust_match_original():
    torch = pytest.importorskip("torch")
    code = runpy.run_path(str(ROOT / "scripts/safeproj_prox_core.py"))
    rng = np.random.default_rng(19)
    for name, m in [("SINGLE", 1), ("OR", 24), ("AND", 13)]:
        for _ in range(12):
            rules = rng.integers(-4, 5, size=m).astype(float)
            verdict = float(rng.normal())
            z = code["saip_project_single_item"](verdict, rules, 0.75, 3.0, name)
            assert joint_projection(verdict, rules, 3.0, 0.75, name)[0] == pytest.approx(
                z, abs=1e-15
            )
    q0, q1 = rng.uniform(size=(2, 64))
    y = rng.integers(2, size=64)
    old = code["compute_proximal_gates"](y, q0, q1)
    gate = compute_proximal_gate(y, q0, q1)
    assert gate.gamma == pytest.approx(old["gamma_raw"])
    assert gate.rho_prox == pytest.approx(old["rho_prox"])
    t = code["compute_kl_trust_weight"](torch.tensor(q1), torch.tensor(q0))
    np.testing.assert_allclose(kl_trust_weight(q1, q0), t.numpy())


@pytest.mark.parametrize("stratify", [False, True])
def test_tail_800_matches_audit_source(stratify):
    ref = runpy.run_path(str(ROOT / "safeproj_gate_audit/code/continuous_gate800_50.py"))
    rng = np.random.default_rng(74)
    y = rng.integers(2, size=240)
    groups = np.arange(len(y)) // 2
    q0 = rng.uniform(0.1, 0.9, len(y))
    q1 = rng.uniform(0.1, 0.9, len(y))
    expected = ref["select_continuous"](q0, q1, y, groups, stratify_labels=stratify)
    assert 0 < expected.rho < 1
    assert tail_gate(y, q0, q1, groups, stratify=stratify) == pytest.approx(expected.rho, abs=1e-12)

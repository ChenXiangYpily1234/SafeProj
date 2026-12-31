"""Regression checks for the binary competitors, rule pooling and shift controls."""

import math
from itertools import product

import numpy as np
import pytest

from safeproj.core import sigmoid
from safeproj.targets import compile_targets


def rows(rules, **kwargs):
    base = dict(z_overall=2.0, z_rules=rules, **kwargs)
    return [dict(base, id="train")], [
        dict(base, id="a", label=0),
        dict(base, id="b", label=1, z_overall=-1.0),
    ]


def test_ragged_rules_and_logic():
    train, dev = rows([-3, 3])
    train.append(dict(id="t2", z_overall=-1.0, z_rules=[0]))
    a, b = sigmoid([-1, 1])
    for name, truth in [
        ("product-and", a * b),
        ("min-step", a),
        ("r2-guard", sigmoid(2 / 3 + np.log((1 + a) * (1 + b) / 4))),
    ]:
        got = compile_targets(train, dev, "math", name)
        assert got["targets"]["train"] == pytest.approx(truth)
        assert got["rho"] is None
    with pytest.raises(ValueError):
        compile_targets(train, dev, "math", "noisy-or")


def test_hm_legacy_rules_are_separate_from_projection():
    train, dev = rows([-4], z_attack=1.0, z_protected=-2.0, z_legacy=1.5)
    x = np.array([1.5, 1.0, -2.0]) / 4
    v = np.array(list(product([0.0, 1.0], repeat=3)))
    y, a, b = v.T
    mass = np.exp(v @ x - np.log(2) * y * (2 - a - b))
    got = compile_targets(train, dev, "hm", "r2-guard")
    assert got["targets"]["train"] == pytest.approx(mass @ y / mass.sum())
    assert compile_targets(train, dev, "hm", "product-and")["targets"]["train"] == pytest.approx(
        np.prod(sigmoid(x[1:]))
    )
    with pytest.raises(ValueError, match="hm-baselines"):
        compile_targets(*rows([0.0]), "hm", "product-and")


def test_evade_noisy_order_and_dev_fit():
    train, dev = rows([-10] * 24)
    for mode, expected in [
        ("noisy-or", 1 - (1 - sigmoid(-2.5)) ** 24),
        ("noisy-or-legacy", sigmoid(np.log((1 - sigmoid(-10)) ** -24 - 1) / 4)),
    ]:
        assert compile_targets(train, dev, "evade", mode)["targets"]["train"] == pytest.approx(
            expected
        )
    train, dev = rows([-1] * 24)
    bundle = compile_targets(train, dev, "evade", "r2-guard")
    assert len(bundle["parameters"]["weights"]) == 24
    weights = np.zeros(24)
    got = compile_targets(train, dev, "evade", "r2-guard", weights=weights)
    assert got["targets"]["train"] == pytest.approx(sigmoid(0.5))
    assert compile_targets(train, dev, "evade", "max-rule")["targets"]["train"] == pytest.approx(
        sigmoid(-1 / 4)
    )


def test_matched_mean_and_logit_controls():
    train, dev = rows([-5, 0, 1])
    train.append(dict(id="x", z_overall=-6.0, z_rules=[1.0]))
    goal = np.mean(list(compile_targets(train, dev, "math", "half")["targets"].values()))
    for m in ("p1", "p3"):
        out = compile_targets(train, dev, "math", m)
        assert np.mean(list(out["targets"].values())) == pytest.approx(goal, abs=1e-10)
        assert out["parameters"]["shift"] > 0
    for k, r in [("logit-mix", 1), ("half-logit-mix", 0.5)]:
        assert compile_targets(train, dev, "math", k)["targets"]["train"] == pytest.approx(
            (1 - r) * sigmoid(2 / 3) + r * sigmoid((0.25 * 2 - 0.75 * 5) / 3)
        )


@pytest.mark.parametrize("mode", ["veto-raw", "csd", "amid", "aed"])
def test_dynamic_competitors_equations_and_backward(mode):
    torch = pytest.importorskip("torch")
    from safeproj.losses import verdict_loss

    out = compile_targets(*rows([0.0]), "math", mode)
    assert out["teacher_logits"]["train"] == 2.0
    z = torch.tensor([1.0, -2.0], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([2.0, -4.0], dtype=torch.float64, requires_grad=True)
    got = verdict_loss(mode, z, t, 3.0, 2, 5)
    lq = torch.stack([z / 3, z * 0], -1).log_softmax(-1)
    lp = torch.stack([t / 3, t * 0], -1).log_softmax(-1)
    q, p = lq.exp(), lp.exp()
    if mode == "csd":
        expected = 0.5 * q.detach().prod(-1) * ((z - t) / 3).square()
    elif mode == "aed":
        w = 1 + (p * lp).sum(-1) / math.log(2)
        expected = (1 - w) * (q * lq).sum(-1) - w * (q * lp).sum(-1)
    elif mode == "amid":
        u = (0.1 * p**2 + 0.9 * q**2).sqrt()
        r = u / u.sum(-1, keepdim=True)
        expected = (((0.2 * p**0.9 + 0.7 * r**0.9) / 0.9 - p**0.2 * r**0.7) / 0.14).sum(-1)
    else:
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            z, (t / 3 + 0.75 * z.detach()).sigmoid(), reduction="none"
        )
    torch.testing.assert_close(got, expected)
    got.sum().backward()
    assert t.grad is None and z.grad.isfinite().all() and z.grad.abs().sum() > 0
    torch.testing.assert_close(z.grad, torch.autograd.grad(expected.sum(), z)[0])


@pytest.mark.parametrize("mode", ["raw", "veto-raw", "csd", "amid", "aed"])
def test_only_verdict_baselines_work_with_no_checks(mode):
    bundle = compile_targets(
        [dict(id="a", z_overall=1.0)], [dict(id="b", z_overall=2.0, label=1)], "math", mode
    )
    assert bundle["targets"]["a"] == pytest.approx(sigmoid(1 / 3))
    assert bundle["gate"] is None

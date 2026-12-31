"""Small, hand-computed cases for Eqs. 1–8."""

from math import exp, log

import numpy as np
import pytest

from safeproj import core


@pytest.mark.parametrize(
    "rubric,overall,rules,pooled",
    [
        ("SINGLE", 3, [1], 1.5),  # Y > P
        ("SINGLE", -2, [1], -2),  # already feasible
        ("OR", 4, [0, -2], 1),  # max witness is mandatory
        ("OR", 0, [1, 2], 1.5),  # second rule inactive
        ("OR", -4, [2, -1, 2], 2 / 1.75),
        ("AND", 4, [-2, 1, -2], -2 / 1.75),
        ("AND", -3, [-1, 1], -3),
    ],
)
def test_pooled_logit_before_temperature(rubric, overall, rules, pooled):
    got = core.saip_project_logits(overall, rules, 2, 0.75, rubric)
    assert got == pytest.approx(1 / (1 + exp(-pooled / 2)))


def test_variable_step_counts():
    got = core.saip_project_batch([0, 0], [[-2], [1, -2]], 1, 0.75, "AND")
    np.testing.assert_allclose(got, [0.1824255238, 0.1824255238])


@pytest.mark.parametrize(
    "rules,t,alpha,kind",
    [
        ([], 1, 0.5, "AND"),
        ([0, 0], 1, 0.5, "SINGLE"),
        ([np.nan], 1, 0.5, "OR"),
        ([0], np.inf, 0.5, "OR"),
        ([0], 0, 0.5, "AND"),
        ([0], 1, 1, "OR"),
        ([0], 1, 0.3, "X"),
    ],
)
def test_invalid_projection(rules, t, alpha, kind):
    with pytest.raises(ValueError):
        core.saip_project_logits(0, rules, t, alpha, kind)


def test_dev_gate_and_frozen_targets():
    # R0 = 0.41, R1 = 0.37, D = 0.10
    gate = core.compute_proximal_gate([1, 0], [0.1, 0.1], [0.3, 0.5])
    assert gate.rho_prox == pytest.approx(0.4)
    assert gate.tier == 0.5
    np.testing.assert_allclose(core.fixed_target([0.2, 0.8], [0.4, 0.6], gate.tier), [0.3, 0.7])


@pytest.mark.parametrize("q1,expected", [([0.3, 0.7], 0), ([0.6, 0.4], 0), ([0.1, 0.9], 1)])
def test_zero_shift_or_endpoint(q1, expected):
    gate = core.compute_proximal_gate([0, 1], [0.3, 0.7], q1)
    assert gate.rho_prox == gate.tier == expected


def test_threshold_ties_round_up():
    assert [core.nearest_tier(r) for r in (0.249, 0.25, 0.749, 0.75)] == [0, 0.5, 0.5, 1]


def test_nonzero_small_shift_is_not_forced_to_zero():
    assert core.compute_proximal_gate([1], [0.5], [0.5000001]).rho_prox == 1


def test_invalid_gate_and_targets():
    with pytest.raises(ValueError):
        core.compute_proximal_gate([-1], [0.2], [0.1])
    with pytest.raises(ValueError):
        core.fixed_target([1.2], [0.1], 0.5)
    with pytest.raises(ValueError):
        core.fixed_target([0.2], [0.1], np.nan)


def test_clipped_endpoints_and_trust():
    q = core.fixed_target([0, 1], [0.1, 0.1], 0)
    np.testing.assert_allclose(q, [1e-6, 1 - 1e-6])
    weight = core.kl_trust_weight([0.5, 0.5], [0.5, 0.1])
    assert weight[0] == 1
    assert weight[1] == pytest.approx(exp(-0.5 * log(25 / 9)))


def test_or_retains_inactive_checks_and_pins_one_tied_witness():
    y, checks = core.joint_projection(4, [0, -2, 0], 1, 0.75, "OR")
    np.testing.assert_allclose(checks, [0.7310585786, 0.1192029220, 0.5])
    assert y == max(checks)


def test_figure_3_single():
    y, checks = core.joint_projection(log(4), [log(0.28 / 0.72)], 1, 0.85, "SINGLE")
    assert y == checks[0] == pytest.approx(0.36, abs=0.005)
    assert core.fixed_target([0.8], [y], 0.5)[0] == pytest.approx(0.58, abs=0.005)


def test_cancellation_in_student_brier():
    parts = core.risk_decomposition([1, 0], [0.4, 0.6], [0.6, 0.4])
    assert parts == pytest.approx(dict(target=0.36, imitation=0.04, cross=-0.24, student=0.16))


def test_continuous_direct_and_proximal_differ_in_tie():
    gate = core.compute_proximal_gate([1, 0], [0.25, 0.25], [0.75, 0.75])
    assert gate.gamma == 0.5
    assert gate.rho_prox == 0

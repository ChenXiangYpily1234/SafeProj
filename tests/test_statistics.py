import numpy as np
import pytest


def test_paired_resampling_keeps_whole_problems_and_averages_seeds():
    from safeproj.statistics import paired_tests

    # Within each problem the two seeds have AUROCs of 1 and 0.5.
    results = paired_tests(
        [1, 0, 1, 0],
        {"gate": [[2, -2, 2, -2], [1, 1, 1, 1]], "raw": [[0] * 4, [0] * 4]},
        reference="gate",
        groups=["a", "a", "b", "b"],
        draws=20,
    )
    auc, brier = results
    assert auc["delta"] == 0.25
    assert auc["ci"] == pytest.approx([0.25, 0.25])
    assert brier["delta"] > 0
    assert auc["p_holm"] == pytest.approx(2 / 21)


def test_conditional_resampling_weights_sources_by_hidden_error_counts():
    from safeproj.statistics import paired_tests

    (result,) = paired_tests(
        [1, 0, 0, 1, 0],
        {"gate": [[1, 1, -1, -1, 1]], "raw": [[0] * 5]},
        reference="gate",
        groups=["p", "p", "p", "q", "q"],
        sources=["a"] * 3 + ["b"] * 2,
        draws=20,
    )
    assert result["delta"] == 0
    assert result["p_holm"] == 1


def test_tail_uses_row_mass_and_smallest_minimizer():
    from safeproj.statistics import tail_gate

    # Every resample contains the same group. gamma = 0.7, rho_prox = 0.4.
    assert tail_gate([1, 0], [0.1, 0.1], [0.3, 0.5], ["a", "a"]) == pytest.approx(0.7)
    assert tail_gate([1, 0], [0.4, 0.6], [0.4, 0.6], ["a", "b"]) == 0
    assert tail_gate([1, 0], [0.5, 0.5], [0.6, 0.2], ["a", "b"], stratify=True) == 1


def test_holm_includes_preplanned_identical_pairs():
    from safeproj.statistics import holm

    np.testing.assert_allclose(holm([0.05, 0.01, 0.011], slots=5), [0.15, 0.05, 0.05])


def test_multiple_sources_and_ties_match_reference():
    from sklearn.metrics import roc_auc_score

    from safeproj.statistics import weighted_auroc

    rng = np.random.default_rng(4)
    z = rng.integers(-5, 5, 30)
    y = np.arange(30) % 2
    weights = rng.integers(1, 4, (3, 30))
    np.testing.assert_allclose(
        weighted_auroc(y, z, weights), [roc_auc_score(y, z, sample_weight=w) for w in weights]
    )


def test_resampling_groups_and_malformed():
    from safeproj.statistics import gate_stability, paired_tests, tail_gate

    with pytest.raises(ValueError, match="group"):
        tail_gate([1, 0], [0.3, 0.2], [0.4, 0.6], [None, "g"])
    with pytest.raises(ValueError):
        paired_tests(
            [1, 0], {"a": [[2, 4]], "b": [[3, 4], [2, 1]]}, reference="a", groups=["x", "y"]
        )
    stable = gate_stability([1, 0], [0.2, 0.1], [0.2, 0.1], ["x", "y"], draws=10)
    assert stable["direct_switch"] == stable["proximal_switch"] == 0


def test_resample_whole_problems_before_filtering_correct_answers():
    from safeproj.statistics import paired_tests

    # A third problem has only a wrong answer. Its exclusion from scoring
    # must not exclude it from the source's sampling frame.
    y = [1, 0, 1, 0, 0]
    actual = paired_tests(
        y,
        {"a": [[2, 1, 4, 3, 20]], "b": [[3, 3, 4, 4, -20]]},
        reference="a",
        groups=["p", "p", "q", "q", "w"],
        sources=["s"] * 5,
        eligible=[1, 1, 1, 1, 0],
        draws=256,
        seed=42,
    )
    assert actual[0]["delta"] == pytest.approx(0.25)
    assert actual[0]["discarded"] > 0

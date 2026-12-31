"""Paper values are recomputed from per-seed predictions in manifest order."""

import numpy as np
import pytest

from safeproj.data import write_rows


def make_data(path):
    for method in ("raw", "tier"):
        for seed in (41, 42):
            dest = path / method / str(seed)
            for split in ["dev", "test"]:
                rows = [
                    dict(
                        id=split + str(i),
                        label=i % 2,
                        logit=(2 * i % 4 - 1)
                        * (1 if method == "tier" else (0 if seed == 42 else -1)),
                        problem_id=str(i // 2),
                        source="A",
                        final_answer_correct=1,
                    )
                    for i in range(4)
                ]
                write_rows(dest / (split + ".jsonl"), rows if seed == 41 else rows[::-1])


def test_compare_aligned_runs_with_different_file_order(tmp_path):
    from safeproj.paper import study

    make_data(tmp_path)
    out = study(tmp_path, "math", ["raw", "tier"], [41, 42], "tier", 20)
    assert out["methods"]["tier"]["mean"]["auroc"] == 1.0
    assert out["methods"]["raw"]["mean"]["auroc"] == pytest.approx(0.25)
    assert out["methods"]["raw"]["sd"]["auroc"] == pytest.approx(np.std([0.0, 0.5], ddof=1))
    assert out["paired"][0]["delta"] == pytest.approx(0.75)
    assert out["conditional"][0]["delta"] == pytest.approx(0.75)
    assert out["paired"][0]["metric"] == "auroc"


def test_reject_unpaired_splits(tmp_path):
    from safeproj.paper import study

    make_data(tmp_path)
    path = tmp_path / "raw/41/test.jsonl"
    path.write_text(path.read_text().replace("test0", "test22"))
    with pytest.raises(ValueError, match="ID"):
        study(tmp_path, "math", ["raw", "tier"], [41, 42], "tier", 20)


def test_bon_tie_is_fractional_credit():
    from safeproj.metrics import best_of_eight

    rows = [
        dict(problem_id="a", candidate_index=i, label=int(i == 1), logit=int(i < 2))
        for i in range(8)
    ]
    assert best_of_eight(rows) == 0.5
    with pytest.raises(ValueError):
        best_of_eight(rows[:-1])


def test_loo_checkpoint_keeps_siblings_together():
    from safeproj.paper import checkpoint_risk

    report = checkpoint_risk([1, 1, 0], [[1, 1, 1], [0, 0, 0]], ["a", "a", "b"], [62, 124])
    assert report["selected"] == 62 and report["dev_brier"] == pytest.approx(1 / 3)
    assert report["leave_problem_out"] == 1


def test_macro_does_not_pool_rows_or_round_early():
    from safeproj.paper import task_average

    rows = []
    for _ in range(3):
        rows.append(
            dict(
                methods={
                    m: dict(mean=dict(brier=b, auroc=a))
                    for m, a, b in [("raw", 0.70, 0.2), ("tier", 0.72, 0.19)]
                }
            )
        )
    result = task_average(rows, "tier", "raw")
    assert result["relative_brier_drop_pct"] == pytest.approx(5)
    assert result["auroc_gain_points"] == pytest.approx(2)


def test_disagreement_has_no_double_counting():
    from safeproj.paper import gate_report

    rows = [
        dict(id=str(i), z_overall=z, z_rules=[a], label=y)
        for i, (z, a, y) in enumerate([(4, -1, 0), (-1, 1, 1), (1, 2, 0)])
    ]
    result = gate_report(rows, "hm", draws=0)
    assert result["disagreements"] == 2
    assert result["rule_share"] == 1


def test_macro_cluster_intervals_and_risk_decomposition(tmp_path):
    from safeproj.data import write_json
    from safeproj.paper import dev_contrast, paired_macro

    make_data(tmp_path)
    for m in ("raw", "tier"):
        write_json(
            tmp_path / "targets" / (m + ".json"),
            dict(
                task="math",
                mode=m,
                dev_targets={"dev" + str(i): 0.8 if m == "raw" else 0.6 for i in range(4)},
            ),
        )
    result = paired_macro([("math", tmp_path)], ["raw", "tier"], [41, 42], "tier", draws=11)
    assert result["comparisons"][0]["delta"] > 0
    result = dev_contrast(tmp_path, "math", "tier", "raw", [41, 42], draws=20)
    assert result["student"] == pytest.approx(
        result["target"] + result["imitation"] + result["cross"]
    )


def test_solver_check_for_tied_or_and_variable_steps():
    from safeproj.solver_check import verify

    for task, checks in [
        ("hm", [[0.0]]),
        ("math", [[0.0, 1.0], [1.0]]),
        ("evade", [[2.0, 2.0] + [0.0] * 22, [-1.0] * 24]),
    ]:
        report = verify(
            [{"id": str(i), "z_overall": 5.0, "z_rules": c} for i, c in enumerate(checks)], task
        )
        assert report["max_error"] < 1e-12 and not report["fp32_differences"]


def test_figure_inputs_and_report_commands(tmp_path):
    from safeproj.__main__ import parser, run

    make_data(tmp_path)
    output = tmp_path / "report.json"
    cmd = [
        "study",
        "--task",
        "math",
        "--root",
        str(tmp_path),
        "--methods",
        "tier",
        "raw",
        "--seeds",
        "41",
        "42",
        "--draws",
        "15",
        "--out",
        str(output),
    ]
    report = run(parser().parse_args(cmd))
    assert report["methods"]["tier"]["mean"]["auroc"] == 1 and output.is_file()


def test_single_reference_is_not_three_independent_seeds(tmp_path):
    from safeproj.paper import study

    make_data(tmp_path)
    for part in ("dev", "test"):
        write_rows(
            tmp_path / "teacher" / "41" / (part + ".jsonl"),
            [
                dict(
                    id=part + str(i),
                    label=i % 2,
                    logit=1.0,
                    problem_id=str(i // 2),
                    source="A",
                    final_answer_correct=1,
                )
                for i in range(4)
            ],
        )
    out = study(tmp_path, "math", ["teacher", "tier"], [41, 42], "tier", 0)
    assert out["methods"]["teacher"]["sd"]["auroc"] is None

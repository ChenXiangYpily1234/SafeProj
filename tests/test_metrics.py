import json
import subprocess
import sys
from math import log

import pytest

pytest.importorskip("sklearn")


def row(uid, y, p, **extra):
    return dict(id=uid, label=y, logit=log(p / (1 - p)), **extra)


def evaluate(tmp_path, dev, test):
    for name, rows in [("dev", dev), ("test", test)]:
        (tmp_path / f"{name}.json").write_text(json.dumps(rows))
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "safeproj",
            "evaluate",
            "--dev",
            str(tmp_path / "dev.json"),
            "--test",
            str(tmp_path / "test.json"),
        ],
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_smallest_dev_maximizer_and_raw_test_metrics(tmp_path):
    dev = [row("a", 0, 0.1), row("b", 1, 0.4)]
    test = [row("c", 0, 0.41), row("d", 1, 0.45)]
    m = evaluate(tmp_path, dev, test)
    assert m["threshold"] == pytest.approx(0.4)
    assert m["auroc"] == m["ap"] == 1
    assert m["accuracy"] == 0.5
    assert m["macro_f1"] == pytest.approx(1 / 3)
    assert m["brier"] == pytest.approx((0.41**2 + 0.55**2) / 2)
    assert m["ece"] == pytest.approx(0.07)  # same bin for 15 bins


def test_threshold_ties_with_extra_candidate_and_fifteen_bins(tmp_path):
    dev = [row("a", 0, 0.4), row("b", 1, 0.8)]
    test = [row("c", 0, 0.44), row("d", 1, 0.48)]
    m = evaluate(tmp_path, dev, test)
    assert m["threshold"] == 0.5
    assert m["ece"] == pytest.approx(0.48)  # different bins for 15, same bin for 10


def test_source_conditional_auroc_and_t90(tmp_path):
    dev = [row(str(j), 1, j / 10) for j in range(1, 10)] + [row("x", 1, 0.95), row("y", 0, 0.05)]
    items = [
        ("A", 1, 0.80, 1, 0),
        ("A", 0, 0.80, 1, 0),
        ("A", 0, 0.10, 1, 1),
        ("B", 1, 0.20, 1, 0),
        ("B", 0, 0.30, 1, 0),
        ("B", 0, 0.01, 0, 0),
    ]
    test = [
        row(f"t{i}", y, p, source=s, final_answer_correct=c, overlap_prm_train=o)
        for i, (s, y, p, c, o) in enumerate(items)
    ]
    m = evaluate(tmp_path, dev, test)
    assert m["t90"] == pytest.approx(0.20)
    assert m["conditional_auroc"] == pytest.approx(0.5)
    assert m["excluded_auroc"] == pytest.approx(0.25)
    assert m["reject"] == pytest.approx(1 / 3)
    assert m["retain"] == 1


def test_e1_shortcut_reconstruction_from_paper_counts():
    from safeproj.metrics import shortcut_controls

    rows = []
    for s, total, hidden in [
        ("gsm8k", 200, 7),
        ("math", 500, 94),
        ("olympiadbench", 500, 161),
        ("omnimath", 500, 259),
    ]:
        for i in range(2 * total):
            rows.append(
                dict(source=s, label=int(hidden <= i < total), final_answer_correct=int(i < total))
            )
    out = shortcut_controls(rows)
    assert out["n_hidden"] == 521
    assert out["n_valid"] == 1179
    assert out["final_only_auroc"] == pytest.approx(0.8827, abs=0.00005)
    assert out["source_only_auroc"] == pytest.approx(0.7094, abs=0.00005)
    assert out["final_only_conditional"] == out["source_only_conditional"] == 0.5

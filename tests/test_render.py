import json

import pytest

from safeproj.__main__ import parser, run


def test_table_and_figure_outputs(tmp_path):
    pytest.importorskip("matplotlib")
    runs = {}
    for name, x in [("raw", 0.2), ("tier", 0.1), ("vanilla-opcd", 0.31), ("safeproj-opcd", 0.21)]:
        means = dict(brier=x, auroc=1 - x, macro_f1=0.7)
        runs[name] = dict(mean=means, sd={key: 0.01 for key in means}, per_seed={"42": means})
    for name, record in [
        (
            "test",
            dict(
                task="hm",
                methods=runs,
                paired=[dict(metric="auroc", delta=0.01, ci=[0, 0.02], p=0.1, p_holm=0.2)],
            ),
        ),
        ("risks", dict(target=-0.2, imitation=-0.1, cross=0.25, student=-0.05)),
        (
            "gate",
            dict(
                gamma=0.742,
                rho_prox=0.484,
                tier=0.5,
                risk_q0=0.1472,
                risk_q1=0.1209,
                direction_energy=0.0543,
                rule_share=0.51,
            ),
        ),
        ("timing", dict(mean_s=0.05, mean_ms=50.0)),
    ]:
        (tmp_path / f"{name}.json").write_text(json.dumps(record))
    dest = tmp_path / "new"
    run(
        parser().parse_args(
            [
                "export",
                "--out",
                str(dest),
                "--study",
                "HM",
                str(tmp_path / "test.json"),
                "--risk",
                "HM",
                str(tmp_path / "risks.json"),
                "--gate",
                "HM",
                str(tmp_path / "gate.json"),
                "--cost",
                "HM",
                str(tmp_path / "timing.json"),
                "--plots",
            ]
        )
    )
    assert "macro_f1" in (dest / "means.csv").read_text()
    assert "p_holm" in (dest / "comparisons.csv").read_text()
    for name in ("conflicts", "mechanism", "risk", "online", "cost"):
        assert (dest / f"{name}.svg").stat().st_size > 1000

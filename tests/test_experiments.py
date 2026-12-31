"""The same CLI and reports are used for paper runs and temporary CPU smoke tests."""

import csv
import json
from argparse import Namespace

from safeproj.data import write_json, write_rows


def test_matrix_summary(tmp_path):
    from experiments.main_tables import summarize
    from safeproj.suite import methods_for

    specs = {"hm": "hm", "evade": "evade", "pb128": "math", "pb512": "math"}
    for setting, task in specs.items():
        root = tmp_path / setting
        methods = methods_for("paper", task) if setting != "pb128" else methods_for("fixed", task)
        write_json(root / "plan.json", dict(task=task, methods=methods, seeds=[42]))
        for name in methods:
            for split in ("dev", "test"):
                rows = []
                for i in range(8):
                    label = i % 2
                    row = dict(
                        id=split + str(i),
                        label=label,
                        logit=(2 * label - 1) * (0.5 if name == "raw" else 1.0),
                        group="g" + str(i),
                        problem_id=str(i // 2),
                    )
                    if task == "math":
                        row.update(source="math", final_answer_correct=1, overlap_prm_train=0)
                    rows.append(row)
                write_rows(root / name / "42" / (split + ".jsonl"), rows)
            if name in ("raw", "half", "full", "tier"):
                write_json(
                    root / "targets" / (name + ".json"),
                    dict(
                        task=task,
                        mode=name,
                        dev_targets={"dev" + str(j): 0.25 + 0.5 * (j % 2) for j in range(8)},
                    ),
                )
    args = Namespace(
        **{k: tmp_path / k for k in specs},
        unseen=None,
        out=tmp_path / "out",
        plots=False,
        seeds=[42],
        draws=16,
    )
    summarize(args)

    def records(name):
        with (args.out / name).open() as f:
            return list(csv.DictReader(f))

    assert len(records("table9.csv")) == 24
    assert len(records("table19.csv")) == 4
    assert len(records("figure4.csv")) == 5
    assert len(records("table3.csv")) == 16
    assert json.loads((args.out / "macro.json").read_text())["relative_brier_drop_pct"] > 0
    assert all(0 <= float(r["p_holm"]) <= 1 for r in records("table19.csv"))


def test_table13_reuses_the_qwen35_scores(tmp_path):
    from experiments.dev_gates import run, settings

    assert len(settings()) == 16
    assert len({s.cache for s in settings()}) == 15
    for cfg in settings():
        path = tmp_path / cfg.cache / "dev.jsonl"
        if path.exists():
            continue
        m = {"math": 3, "evade": 24, "hm": 1}[cfg.task]
        write_rows(
            path,
            [
                dict(id=str(i), label=i % 2, z_overall=float(i), z_rules=[0.2] * m, group=str(i))
                for i in range(4)
            ],
        )
    run(
        Namespace(
            root=tmp_path, plan=False, draws=0, plots=False, out=tmp_path / "reports", tail=False
        )
    )
    with (tmp_path / "reports" / "table13.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 16 and all("tier" in r for r in rows)

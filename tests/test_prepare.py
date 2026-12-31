"""Tiny invented records exercise the conversion code without embedding a dataset."""

import json

import pytest


def test_hm_unavailable_and_five_digit_id(tmp_path):
    from PIL import Image

    from safeproj.prepare import hm_rows

    Image.new("RGB", (10, 10)).save(tmp_path / "00123.png")
    source = tmp_path / "input.json"
    source.write_text(json.dumps([dict(id=123, label=1), dict(id=456, label=0)]))
    with pytest.raises(FileNotFoundError):
        hm_rows(source, tmp_path)
    rows = hm_rows(source, tmp_path, available_only=True)
    assert len(rows) == 1 and rows[0]["id"] == "00123" and rows[0]["label"] == 1


def test_evade_groups_and_labels():
    from safeproj.prepare import evade_label, split_by_image, stratified

    assert evade_label("['Z']") == 0
    assert evade_label(["Z", "A"]) == 1
    with pytest.raises(ValueError):
        evade_label(["Y"])

    def item(uid, h, split="train", label=1):
        return dict(id=uid, dhash=h, sha256=uid, label=label, category="cat", source_split=split)

    records = [
        item("a", 0),
        item("b", 3),
        item("c", 31, "test"),
        item("d", 255 << 12),
        item("e", 254 << 12, label=0),
        item("f", 255 << 36),
    ]
    tr, te, discard = split_by_image(records)
    assert len(discard) == 4 and tr[0]["id"] == "f" and te[0]["id"] == "c"
    assert stratified(records, 3) == stratified(records[::-1], 3)


def test_math_annotation_and_split():
    from safeproj.prepare import normalize, original_first_error, prm_split

    assert normalize(r" $\left( A \right)$ ") == normalize("(a)")
    first = dict(completions=[dict(text="a", rating=1)], chosen_completion=0)
    wrong = dict(completions=[dict(text="b", rating=-1)], chosen_completion=None)
    label = dict(steps=[first, wrong], finish_reason="solution")
    assert original_first_error(["a", "b"], label) == 1
    first["chosen_completion"] = None
    assert original_first_error(["a", "b"], label) is None
    rows = [
        dict(id=str(i), problem=p, steps=[str(i)], label=i % 2)
        for i, p in enumerate(["A", "a", "B", "b", "C", "C"])
    ]
    train, dev, stats = prm_split(rows, ["C"], lambda text: 3, dev_size=2)
    assert len(train) == len(dev) == 2 and stats["exact"] == 2
    assert all("label" not in x for x in train)
    assert set(x["group"] for x in train).isdisjoint(x["group"] for x in dev)


def test_processbench_and_ood(tmp_path):
    from safeproj.prepare import math391, processbench

    raw = [
        dict(id="a", problem="A", steps=["1"], label=-1, final_answer_correct=True),
        dict(id="b", problem="B", steps=["1"], label=0, final_answer_correct=True),
    ]
    (tmp_path / "math.json").write_text(json.dumps(raw))
    result = processbench(tmp_path, [dict(problem="a")])
    assert [r["label"] for r in result] == [1, 0]
    assert [r["overlap_prm_train"] for r in result] == [True, False]
    assert result[0]["id"] == "math:a"
    questions = [dict(problem="a!"), dict(problem="C")]
    pool = [dict(id=str(i), candidates=["s"] * 8, labels=[0, 1] * 4) for i in range(2)]
    out = math391(questions, pool, result)
    assert len(out) == 8 and out[0]["id"] == "1:0" and out[1]["label"] == 1
    pool[1]["candidates"].pop()
    with pytest.raises(ValueError):
        math391(questions, pool, result)


def test_verified_prm_sources_preserve_multiline_steps_and_label_checks(tmp_path):
    from safeproj.prepare import trajectories

    pool = tmp_path / "pool"
    pool.mkdir()
    pieces = ["1\n\n2", "3"]
    checked = []
    for split in ("train", "dev"):
        data = dict(problem=split, solution="\n\n".join(pieces))
        (pool / (split + ".jsonl")).write_text(json.dumps(data) + "\n")
        extra = dict(id="dev-0") if split == "dev" else dict(source_index=0, id="different")
        checked.append(tmp_path / (split + ".jsonl"))
        checked[-1].write_text(
            json.dumps(dict(steps=pieces, problem=split, label=1, first_error=-1, **extra)) + "\n"
        )
    rows = trajectories(pool, verified_pair=checked)
    assert [r["id"] for r in rows] == ["train-0", "dev-0"]
    assert all(r["steps"] == pieces and r["label"] == 1 for r in rows)
    broken = json.loads(checked[0].read_text())
    broken["first_error"] = 0
    checked[0].write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="first error"):
        trajectories(pool, verified_pair=checked)


def test_evade_prepare_parquet_and_rules(tmp_path):
    import io

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    from safeproj.__main__ import parser, run
    from safeproj.data import read_rows

    rng = np.random.default_rng(422)
    for part in ("train", "test"):
        items = []
        for i in range(6):
            buff = io.BytesIO()
            Image.fromarray(rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)).save(
                buff, "JPEG"
            )
            items.append(
                dict(
                    id=f"{part}-{i}",
                    content_image={"bytes": buff.getvalue()},
                    all_in_one_options=["A" if i % 2 else "Z"],
                    all_in_one_simple_question="".join(f"{chr(65 + j)}. rule\n" for j in range(24)),
                    content_type="c",
                )
            )
        pq.write_table(pa.Table.from_pylist(items), tmp_path / f"image_{part}-01.parquet")
    out = tmp_path / "prepared"
    result = run(
        parser().parse_args(
            [
                "prepare",
                "evade",
                "--source",
                str(tmp_path),
                "--dev-size",
                "2",
                "--test-size",
                "4",
                "--out",
                str(out),
            ]
        )
    )
    assert result["sizes"] == dict(train=4, dev=2, test=4)
    assert len((out / "rules.txt").read_text().splitlines()) == 24
    assert all((out / r["image"]).exists() for r in read_rows(out / "dev.jsonl"))

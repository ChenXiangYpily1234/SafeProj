import pytest

from safeproj.__main__ import parser, run
from safeproj.data import read_rows, write_rows


@pytest.mark.parametrize(
    "task,raw",
    [
        ("math", dict(id="a", overall=1.25, steps=[2.0, -1.0])),
        ("hm", dict(image_id="a", z_Y=1.25, z_P=2.0)),
        ("evade", dict(id="a", logits=[1.25] + [2.0] * 24)),
        ("evade", dict(item_id="a", z_overall=1.25, z_rules=[2.0] * 24)),
    ],
)
def test_import_archived_layout(tmp_path, task, raw):
    man = tmp_path / "m.jsonl"
    old = tmp_path / "old.jsonl"
    out = tmp_path / "new.jsonl"
    write_rows(man, [dict(id="a", label=1, steps=["a", "b"])])
    write_rows(old, [raw])
    flags = []
    if task == "hm":
        write_rows(tmp_path / "prior.jsonl", [dict(image_id="a", z_A=1.0, z_P=-1.0, z_Y=1.1)])
        flags = ["--hm-legacy", str(tmp_path / "prior.jsonl")]
    run(
        parser().parse_args(
            [
                "import-cache",
                "--task",
                task,
                "--manifest",
                str(man),
                "--input",
                str(old),
                "--out",
                str(out),
                *flags,
            ]
        )
    )
    item = read_rows(out)[0]
    assert item["z_rules"][0] == 2 and item["z_overall"] == 1.25 and item["label"] == 1
    if task == "hm":
        assert item["z_attack"] == 1.0 and item["z_protected"] == -1.0 and item["z_legacy"] == 1.1


def test_cross_budget_import_uses_correct_positions(tmp_path):
    man = tmp_path / "m.jsonl"
    old = tmp_path / "old.jsonl"
    out = tmp_path / "new.jsonl"
    write_rows(man, [dict(id="a", steps=["a", "b"])])
    write_rows(old, [dict(i=0, j=j, cap=c, z=c + j) for c in (128, 512) for j in range(3)])
    args = [
        "import-cache",
        "--task",
        "math",
        "--manifest",
        str(man),
        "--input",
        str(old),
        "--out",
        str(out),
        "--budget",
        "512",
        "128",
    ]
    run(parser().parse_args(args))
    row = read_rows(out)[0]
    assert row["z_overall"] == 512 and row["z_rules"] == [129.0, 130.0]
    with pytest.raises(ValueError):
        run(parser().parse_args(args + ["--budget", "1024", "128"]))


def test_import_prediction_is_by_id(tmp_path):
    man = tmp_path / "m.jsonl"
    orig = tmp_path / "z.jsonl"
    out = tmp_path / "new.jsonl"
    write_rows(man, [dict(id="a", label=1, source="math"), dict(id="b", label=0, source="math")])
    write_rows(orig, [dict(image_id="b", logit_fp32=1.0), dict(image_id="a", logit_fp32=2.0)])
    run(
        parser().parse_args(
            ["import-scores", "--manifest", str(man), "--input", str(orig), "--out", str(out)]
        )
    )
    assert [r["logit"] for r in read_rows(out)] == [2.0, 1.0]


def test_transfer_matching_uses_the_same_training_moments():
    from safeproj.imports import match_scale

    train = [dict(z_overall=z, z_rules=[2 + 3 * z] * 24) for z in [-1, 1]]
    assert match_scale(train, [dict(z_rules=[8] * 24)])[0]["z_rules"] == [2.0] * 24


def test_evade_raw_parquet_build(tmp_path):
    import pytest

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    import io
    import random

    from PIL import Image

    updates = 0
    for split in ["train", "test"]:
        records = []
        for i in range(4):
            uid = i + updates
            image = Image.frombytes("L", (24, 24), random.Random(uid).randbytes(576))
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            records.append(
                dict(
                    id=str(uid),
                    content_image=dict(bytes=buffer.getvalue()),
                    all_in_one_options="['A']" if i % 2 else "['Z']",
                    content_type="sample",
                    all_in_one_simple_question="".join(f"{chr(65 + j)}. rule\n" for j in range(24))
                    + "Z. none\n",
                )
            )
        updates += 4
        pq.write_table(pa.Table.from_pylist(records), tmp_path / f"image_{split}-1.parquet")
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
                "3",
                "--out",
                str(out),
            ]
        )
    )
    assert result["sizes"] == dict(train=2, dev=2, test=3)
    assert len((out / "rules.txt").read_text().splitlines()) == 24

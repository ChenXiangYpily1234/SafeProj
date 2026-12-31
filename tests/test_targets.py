import json
import math
import subprocess
import sys

import pytest


def run_compile(tmp_path, train, dev, *extra):
    for name, rows in [("train", train), ("dev", dev)]:
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "safeproj",
            "compile",
            "--task",
            "math",
            "--train",
            str(tmp_path / "train.jsonl"),
            "--dev",
            str(tmp_path / "dev.jsonl"),
            "--out",
            str(tmp_path / "targets.json"),
            *extra,
        ],
        text=True,
        capture_output=True,
    )


def margin_row(uid, p, q, label=None):
    # One violated AND check chosen to yield exactly q after projection.
    overall = 3 * math.log(p / (1 - p))
    rule = (3 * math.log(q / (1 - q)) - 0.25 * overall) / 0.75
    row = dict(id=uid, z_overall=overall, z_rules=[rule])
    if label is not None:
        row["label"] = label
    return row


# Dev risks are 0.41 and 0.37, independent of the Train labels.
DEV = [margin_row("a", 0.9, 0.7, 0), margin_row("b", 0.9, 0.5, 1)]
TRAIN = [margin_row("01", 0.9, 0.3, 0), margin_row("1", 0.6, 0.4)]


@pytest.mark.parametrize(
    "mode,rho",
    [
        ([], 0.5),
        (["--mode", "proximal"], 0.4),
        (["--mode", "direct"], 0.7),
        (["--mode", "raw"], 0),
        (["--mode", "full"], 1),
    ],
)
def test_gate_is_fit_only_on_dev(tmp_path, mode, rho):
    proc = run_compile(tmp_path, TRAIN, DEV, *mode)
    assert proc.returncode == 0, proc.stderr
    result = json.loads((tmp_path / "targets.json").read_text())
    assert result["rho"] == pytest.approx(rho)
    assert result["targets"] == pytest.approx({"01": 0.9 - rho * 0.6, "1": 0.6 - rho * 0.2})
    assert set(result["dev_targets"]) == {"a", "b"}


@pytest.mark.parametrize(
    "train,dev,why",
    [
        (TRAIN + TRAIN, DEV, "duplicate"),
        (TRAIN, TRAIN, "overlap"),
        (TRAIN, [margin_row("d", 0.7, 0.3)], "label"),
        ([], DEV, "empty"),
        (TRAIN, [dict(DEV[0], z_rules=[])], "rule"),
        (TRAIN, [dict(DEV[0], label=-1)], "binary"),
        ([dict(TRAIN[0], budget=[128, 128])], [dict(r, budget=[512, 512]) for r in DEV], "budget"),
    ],
)
def test_malformed_cache_never_produces_targets(tmp_path, train, dev, why):
    proc = run_compile(tmp_path, train, dev)
    assert proc.returncode and why in proc.stderr.lower(), proc.stderr
    assert not (tmp_path / "targets.json").exists()


def test_refuse_overwrite(tmp_path):
    dest = tmp_path / "targets.json"
    dest.write_text("existing output")
    proc = run_compile(tmp_path, TRAIN, DEV)
    assert proc.returncode and "exist" in proc.stderr.lower()
    assert dest.read_text() == "existing output"

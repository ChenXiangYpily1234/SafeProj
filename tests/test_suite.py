import pytest

from safeproj.__main__ import parser, run


@pytest.mark.parametrize("task", ["hm", "evade", "math"])
def test_main_and_online_training_matrix(task):
    def plan(preset):
        return run(parser().parse_args(["suite", "--preset", preset, "--task", task, "--plan"]))

    direct = plan("direct")
    assert {
        "zero-shot",
        "teacher",
        "raw",
        "amid",
        "csd",
        "aed",
        "veto-raw",
        "r2-guard",
        "full",
        "tier",
    } <= set(direct["methods"])
    assert ("noisy-or-legacy" if task == "evade" else "product-and") in direct["methods"]
    assert direct["seeds"] == [41, 42, 43]
    online = plan("online")
    assert online["methods"] == ["vanilla-opcd", "safeproj-opcd", "kltrust-opcd"]
    assert plan("continuous")["methods"][-2:] == ["tail800", "tail10000"]


def test_hm_checkpoints_and_warmup():
    from safeproj.suite import hm_warmup

    assert hm_warmup("raw", True) == 6
    assert hm_warmup("tier", True) == 6
    assert hm_warmup("full", False) == 10
    assert hm_warmup("amid", True) == 10
    assert hm_warmup("vanilla-opcd", False) == 6


def test_match_transfer_scales_from_training_margins_once():
    import numpy as np

    from safeproj.suite import transfer_margins

    rows = [dict(id=str(i), z_overall=i, z_rules=[3 * i + 2] * 24) for i in range(4)]
    train, dev = transfer_margins(rows[:3], rows[3:])
    np.testing.assert_allclose(train[0]["z_rules"], 0.0, atol=1e-12)
    np.testing.assert_allclose(dev[0]["z_rules"], 3.0)
    with pytest.raises(ValueError, match="scaled"):
        transfer_margins(train, dev)


def test_reuse_only_matching_rounded_targets(tmp_path):
    from safeproj.data import write_json
    from safeproj.suite import reuse_fixed

    target = dict(mode="tier", rho=0.5, targets={"a": 0.6}, dev_targets={"b": 0.1})
    fixed = tmp_path / "half" / "42"
    write_json(tmp_path / "targets" / "half.json", dict(target, mode="half"))
    write_json(fixed / "summary.json", dict(mode="half", seed=42, warmup=10))
    write_json(fixed / "metrics.json", dict(auroc=0.7))
    assert not reuse_fixed(tmp_path, target, 42, 6)
    assert not reuse_fixed(tmp_path, dict(target, targets={"a": 0.61}), 42, 10)
    assert reuse_fixed(tmp_path, target, 42, 10)
    import json

    assert (
        json.loads((tmp_path / "tier" / "42" / "summary.json").read_text())["reused_from"] == "half"
    )
    assert json.loads((fixed / "summary.json").read_text())["mode"] == "half"

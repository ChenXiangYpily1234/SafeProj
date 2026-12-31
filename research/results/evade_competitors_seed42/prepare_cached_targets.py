"""Build seed-42 Noisy-OR and R²-Guard caches from the locked 25-logit shards."""
import json
import math
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
TRAIN_SOURCE = ROOT / "results/evade_offline_rule_seed42"
DEV_SOURCE = ROOT / "results/evade_teacher_replay_no_evidence"
DATA = ROOT.parent / "datasets/evade-bench"
FIXED = ROOT / "training/evade_pc_opcd_fixed"
sys.path.insert(0, str(FIXED))
from pc_objectives import pgm_margin
from replay import metrics


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def read_shards(folder, prefix, n_shards, rows, expected_width):
    combined = {}
    for rank in range(n_shards):
        path = folder / f"{prefix}_{rank}.jsonl"
        part = [json.loads(line) for line in path.read_text().splitlines()]
        expected_ids = {row["id"] for row in rows[rank::n_shards]}
        ids = [row["id"] for row in part]
        if len(ids) != len(set(ids)) or set(ids) != expected_ids:
            raise RuntimeError(f"Shard coverage mismatch: {path}")
        if any(len(row["logits"]) != expected_width or
               not np.isfinite(np.asarray(row["logits"], dtype=np.float64)).all() for row in part):
            raise RuntimeError(f"Invalid logits: {path}")
        combined.update({row["id"]: np.asarray(row["logits"], dtype=np.float64) for row in part})
    if set(combined) != {row["id"] for row in rows}:
        raise RuntimeError(f"Combined cache does not cover {len(rows)} expected rows")
    return combined


def noisy_or_margin(rule_logits):
    # Equivalent to logit(1 - product_i(1 - sigmoid(z_i / 4))), evaluated
    # stably in log-survival space so near-one targets remain finite.
    log_survival = -np.logaddexp(0.0, rule_logits / 4.0).sum(axis=-1)
    return np.log(-np.expm1(log_survival)) - log_survival


def main():
    manifest = json.loads((DATA / "manifest.json").read_text())
    train_path, dev_path = DATA / "train.json", DATA / "dev_seen.json"
    for name, path in (("train", train_path), ("dev_seen", dev_path)):
        if digest(path) != manifest["splits"][name]["sha256"]:
            raise RuntimeError(f"Locked {name} split checksum changed")
    train = json.loads(train_path.read_text())
    dev = json.loads(dev_path.read_text())
    if len(train) != 7332 or len({r["id"] for r in train}) != 7332:
        raise RuntimeError("Expected 7,332 unique locked train rows")
    if len(dev) != 500 or len({r["id"] for r in dev}) != 500:
        raise RuntimeError("Expected 500 unique locked Dev rows")

    train_raw = read_shards(TRAIN_SOURCE, "no_evidence", 8, train, 25)
    dev_raw = read_shards(DEV_SOURCE, "no_evidence", 3, dev, 25)
    config = json.loads((ROOT / "results/evade_pc_opcd_v3_audit_fixed/frozen_training_config.json").read_text())
    weights = np.asarray(config["pgm_weights"], dtype=np.float64)
    if weights.shape != (24,) or not np.isfinite(weights).all():
        raise RuntimeError("Frozen R²-Guard weights must contain 24 finite values")

    train_matrix = np.stack([train_raw[row["id"]] for row in train])
    dev_matrix = np.stack([dev_raw[row["id"]] for row in dev])
    targets = {
        "noisy_or": (noisy_or_margin(train_matrix[:, 1:]), noisy_or_margin(dev_matrix[:, 1:])),
        "r2guard": (pgm_margin(train_matrix / 4.0, weights), pgm_margin(dev_matrix / 4.0, weights)),
    }
    metadata = dict(
        train_sha256=manifest["splits"]["train"]["sha256"],
        rule_sha256=config["rule_sha256"],
        teacher="Qwen3-VL-8B-Instruct",
        backend="bf16_tree_mask_shared_kv_25",
        evidence="",
        temperature=4.0,
        target_logits_are_final_at_temperature=True,
        source_train_shards=[str(TRAIN_SOURCE / f"no_evidence_{i}.jsonl") for i in range(8)],
        source_dev_shards=[str(DEV_SOURCE / f"no_evidence_{i}.jsonl") for i in range(3)],
    )
    dev_report = {"split": "dev_seen", "images": 500, "dev_sha256": manifest["splits"]["dev_seen"]["sha256"],
                  "temperature": 4.0, "methods": {}}
    labels = np.asarray([row["label"] for row in dev], dtype=np.int64)
    for name, (train_target, dev_target) in targets.items():
        if train_target.shape != (7332,) or dev_target.shape != (500,) or not (
                np.isfinite(train_target).all() and np.isfinite(dev_target).all()):
            raise RuntimeError(f"Invalid {name} target values")
        target_meta = dict(metadata, target_kind=name,
                           logits={row["id"]: float(value) for row, value in zip(train, train_target, strict=True)})
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        temp = folder / "rule_cache.tmp"
        temp.write_text(json.dumps(target_meta, allow_nan=False) + "\n")
        temp.replace(folder / "rule_cache.json")
        probabilities = expit(dev_target)
        dev_report["methods"][name] = dict(
            metrics=metrics(labels, probabilities),
            logit_quantiles={str(q): float(np.quantile(dev_target, q)) for q in (.1, .5, .9)},
            target_probability_mean=float(probabilities.mean()),
            target_probability_gt_0999_rate=float((probabilities > .999).mean()),
            target_probability_lt_0001_rate=float((probabilities < .001).mean()),
        )
    output = OUT / "target_preflight.json"
    output.write_text(json.dumps(dev_report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"train_images": 7332, "dev_images": 500,
                      "train_sha256": metadata["train_sha256"],
                      "dev_sha256": manifest["splits"]["dev_seen"]["sha256"],
                      "methods": dev_report["methods"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()

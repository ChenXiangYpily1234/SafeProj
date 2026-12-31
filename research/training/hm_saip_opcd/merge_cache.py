"""CPU-only merge and FP32-quantization audit for HM teacher shards."""

import argparse
import os
if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("CPU-only merge requires CUDA_VISIBLE_DEVICES=''")
import json
from pathlib import Path
import numpy as np

from protocol import DATA, OUT, rows, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=("train", "dev_seen"))
    args = parser.parse_args()
    split = args.split
    folder = OUT / "teacher_cache" / split
    config = json.loads((folder / "cache_config.json").read_text())
    if (config["split_sha256"] != sha256(DATA / f"{split}.json")
            or config["protocol_sha256"] != sha256(Path(__file__).with_name("protocol.py"))
            or config["cache_script_sha256"] != sha256(Path(__file__).with_name("cache_teacher.py"))):
        raise RuntimeError("Stale teacher cache")
    expected = rows(split, labels=False)
    merged = {}
    timing = []
    for rank in range(8):
        path = folder / f"scores-rank{rank:02d}.jsonl"
        time_path = folder / f"timing-rank{rank:02d}.json"
        if not path.is_file() or not time_path.is_file():
            raise RuntimeError(f"Missing completed cache shard or timing: rank={rank}")
        timing.append(json.loads(time_path.read_text()))
        if timing[-1]["shard_sha256"] != sha256(path) or timing[-1]["rank"] != rank:
            raise RuntimeError("Shard checksum mismatch")
        part = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        expected_ids = [row["id"] for row in expected[rank::8]]
        if [row["image_id"] for row in part] != expected_ids:
            raise RuntimeError(f"Cache IDs/order mismatch in {path}")
        for row in part:
            if set(row) != {"image_id", "z_Y", "z_A", "z_P"} or row["image_id"] in merged:
                raise RuntimeError(f"Malformed/duplicate score row in {path}")
            merged[row["image_id"]] = row
    if list(merged) != [row["id"] for row in expected]:
        if set(merged) != {row["id"] for row in expected}:
            raise RuntimeError("Teacher cache does not exactly cover the split")
    ordered = [merged[row["id"]] for row in expected]
    values = np.asarray([[row["z_Y"], row["z_A"], row["z_P"]] for row in ordered], dtype=np.float64)
    if not np.isfinite(values).all():
        raise RuntimeError("Nonfinite FP32 cache entries")
    unique = [int(np.unique(values[:, i]).size) for i in range(3)]
    grid = [float(np.mean(np.abs(values[:, i] * 4 - np.round(values[:, i] * 4)) < 1e-7)) for i in range(3)]
    total_gpu_hours = float(sum(t["gpu_hours"] for t in timing))
    wall_seconds = float(max(t["elapsed_seconds"] for t in timing))
    merged_path = folder / "scores.jsonl"
    with merged_path.open("w") as stream:
        for row in ordered:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    summary = {
        "split": split, "count": len(ordered), "split_sha256": sha256(DATA / f"{split}.json"),
        "score_fields": ["z_Y", "z_A", "z_P"], "readout": "direct FP32 dual-candidate lm_head",
        "unique_logits": dict(zip(("z_Y", "z_A", "z_P"), unique, strict=True)),
        "unique_logit_ratio": dict(zip(("z_Y", "z_A", "z_P"), (x/len(ordered) for x in unique), strict=True)),
        "quarter_grid_fraction": dict(zip(("z_Y", "z_A", "z_P"), grid, strict=True)),
        "timing": {"wall_seconds": wall_seconds, "gpu_hours_sum": total_gpu_hours,
                   "per_rank": timing},
        "cache_config_sha256": sha256(folder / "cache_config.json"),
        "merged_sha256": sha256(merged_path), "labels_read": False, "test_access": False,
        "fp32_cache_gate_passed": all(v >= 0.90 for v in
            [len(np.unique(values[:, i]))/len(values) for i in range(3)]) and max(grid) < 0.01,
    }
    (folder / "cache_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if not summary["fp32_cache_gate_passed"]:
        raise RuntimeError("FP32 cache uniqueness or 0.25-grid gate failed")


if __name__ == "__main__":
    main()

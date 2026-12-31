#!/usr/bin/env python3
"""Create train targets from an arbitrary number of cache shards."""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
PAIR = os.environ.get("EVADE_GRID_PAIR", "InternVL3_14B")
R = ROOT / "results/evade_cross_model" / PAIR
stage = os.environ.get("EVADE_TARGET_STAGE", "train")
d = R / ("cache_" + stage)
files = sorted(d.glob("[0-9]*.jsonl"), key=lambda p: int(p.stem))
if not files:
    raise SystemExit(f"no cache shards in {d}")
records = [json.loads(x) for p in files for x in p.read_text().splitlines() if x]
by_id = {str(x["id"]): np.asarray(x["z"], dtype=float) for x in records}
if len(by_id) != len(records):
    raise SystemExit("duplicate IDs in cache shards")
data_path = ROOT.parent / "datasets/evade-bench" / ("train.json" if stage == "train" else "dev_seen.json")
data = json.loads(data_path.read_text())
ids = [str(x["id"]) for x in data]
if set(ids) != set(by_id):
    raise SystemExit(f"cache/data ID mismatch {len(ids)} vs {len(by_id)}")
z = np.stack([by_id[i] for i in ids])
raw = expit(np.clip(z[:, 0] / 4, -40, 40))
saip = expit(np.clip(z[:, 3] / 4, -40, 40))
targets = {uid: [float(raw[i]), float(raw[i]), float(saip[i]), float(saip[i])] for i, uid in enumerate(ids)}
(R / "train_targets.json").write_text(json.dumps(targets, indent=0))
(R / "cache_train" / "target_build.json").write_text(json.dumps({"pair": PAIR, "stage": stage, "shards": [str(x) for x in files], "n": len(ids), "selected": "W50", "mean": float(np.mean(saip))}, indent=2))
print(json.dumps({"pair": PAIR, "stage": stage, "n": len(ids), "shards": len(files), "mean_target": float(np.mean(saip))}, indent=2))

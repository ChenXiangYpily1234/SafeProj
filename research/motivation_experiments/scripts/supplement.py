from bootstrap_analysis import *
from pathlib import Path
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import pandas as pd, json, pickle, gzip

O = Path("motivation_experiments")
R = O / "results"
db = pickle.load(open(O / "audit/cache.pkl", "rb"))
rows = []
raw = []
probes = []
h = sorted(
    [
        v
        for f in Path("results/round8_unified_maintable/PB512").glob("overall*.json")
        for v in json.load(open(f))
    ],
    key=lambda v: v["i"],
)
assert [v["i"] for v in h] == list(range(3400)) and all(
    v["cap"] == 512 and v["j"] == 0 for v in h
)
z = np.array([v["z"] for v in h])
q = expit(z / 3)
for (task, sp), (ids, g, y, x, pred, kw) in sorted(db.items()):
    for (rho, s), (v, th, path) in pred.items():
        rows.append(
            dict(
                task=task,
                split=sp,
                rho=rho,
                seed=s,
                n=len(v),
                brier=np.mean((v - y) ** 2),
                auc=roc_auc_score(y, v),
                ece=abs(
                    np.bincount(np.minimum((v * 15).astype(int), 14), weights=v - y)
                ).sum()
                / len(y),
            )
        )
    if sp == "test" and task.startswith("512/"):
        for s in (41, 42, 43):
            p = pred[0, s][0]
            a, b, c, d = (
                np.mean((q - y) ** 2),
                np.mean((p - q) ** 2),
                2 * np.mean((q - y) * (p - q)),
                np.mean((p - y) ** 2),
            )
            assert abs(a + b + c - d) < 1e-12
            raw.append(
                dict(task=task, seed=s, target=a, imitation=b, cross=c, student=d)
            )
        probes.extend(
            dict(
                task=task,
                sample_id=i,
                teacher_holistic_logit=v,
                teacher_holistic_probability=expit(v),
                raw_target=w,
            )
            for i, v, w in zip(ids, z, q)
        )
for name, vals in [
    ("strength_by_seed", rows),
    ("PB_raw_decomposition", raw),
    ("PB_teacher512", probes),
]:
    pd.DataFrame(vals).to_csv(R / (name + ".csv"), index=False)
src = R / "samples.csv.gz"
with gzip.open(R / "combined.tmp", "wt", compresslevel=2) as f:
    for i, chunk in enumerate(
        pd.read_csv(src, dtype=str, keep_default_na=False, chunksize=10000)
    ):
        for t in ("512/512", "512/128"):
            mask = (chunk.task == t) & (chunk.split == "test")
            if not mask.any():
                continue
            look = pd.DataFrame(probes).query("task==@t").set_index("sample_id")
            for k in [
                "teacher_holistic_logit",
                "teacher_holistic_probability",
                "raw_target",
            ]:
                chunk.loc[mask, k] = chunk.sample_id[mask].map(look[k]).astype(str)
            chunk.loc[mask, "teacher_source"] = "Round8 PB512 overall only"
        chunk.to_csv(f, index=False, header=i == 0)
(R / "combined.tmp").replace(src)

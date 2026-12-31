from pathlib import Path
import json, hashlib, pandas as pd, numpy as np, openpyxl, gzip
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

O = Path("motivation_experiments")
R = O / "results"
a = pd.read_csv(O / "audit/sample_alignment.csv")
assert a[a.seed.notna()].weights_present.all()
wb = openpyxl.load_workbook("new.xlsx", read_only=True, data_only=True)
ref = list(wb.worksheets[4].values)
df = pd.read_csv(R / "residual_decomposition.csv", na_values="Missing")
for key, m in [("S3", "raw"), ("S4", "full"), ("P21", "half")]:
    r = next(row for row in ref if row[2] == key and row[0] == "PB 512")
    for s in ["dev", "test"]:
        v = df.query(
            'task=="512/512" and split==@s and seed=="mean" and group=="all" and method==@m'
        ).iloc[0]
        if s == "dev":
            np.testing.assert_allclose(
                v[["target", "imitation", "cross", "student"]].astype(float),
                r[3:7],
                rtol=0,
                atol=1e-12,
            )
        else:
            np.testing.assert_allclose(
                v.student,
                next(row[6] for row in ref if row[3] == key and row[0] == "PB 512"),
                rtol=0,
                atol=1e-12,
            )
cases = json.load(open(R / "case_studies.json"))
for r in cases:
    p = Path(
        "../datasets",
        "hateful_memes" if r["task"] == "HM" else "evade-bench",
        r["image"],
    )
    Image.open(p).verify()
    r["image_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    for k in [
        "teacher_local_logits",
        "teacher_local_probabilities",
        "teacher_local_scaled",
    ]:
        r[k] = json.loads(r[k]) if isinstance(r[k], str) else r[k]
    for k in ["raw", "full", "half", "gated"]:
        r[k + "_decision"] = int(r[k + "_student_probability"] >= r[k + "_threshold"])
json.dump(cases, open(R / "case_studies.json", "w"), indent=2)
row = next(x for x in wb.worksheets[5].values if str(x[1]) == "30571")
h = [r for r in cases if r["sample_id"] == "30571"]
np.testing.assert_allclose(
    [
        h[0]["teacher_holistic_probability"],
        h[0]["local"],
        h[0]["projected_target"],
    ],
    [row[i] for i in [4, 6, 8]],
    atol=1e-9,
)
assert all(r["raw_decision"] and not r["full_decision"] for r in h)
paths = sorted(R.glob("*_*.csv.gz"))
cols = list(dict.fromkeys(k for p in paths for k in pd.read_csv(p, nrows=0).columns))
assoc = pd.read_csv(R / "association.csv")
bins = pd.read_csv(R / "conflict_severity_vs_error.csv", na_values="Missing")
checks = []
with gzip.open(R / "samples.csv.gz", "wt", compresslevel=2) as f:
    for j, p in enumerate(paths):
        x = pd.read_csv(p, dtype=str, keep_default_na=False)
        assert not x.duplicated(["sample_id", "seed"]).any()
        x.reindex(columns=cols, fill_value="Missing").to_csv(
            f, index=False, header=j == 0
        )
        t, s = x.task[0], x.split[0]
        checks.append(
            dict(
                task=t,
                split=s,
                n=x.sample_id.nunique(),
                rows=len(x),
                missing_gt=(x.ground_truth == "Missing").sum(),
                duplicates=0,
            )
        )
        if not len(assoc.query("task==@t and split==@s")):
            continue
        y = x.ground_truth.astype(float)
        d = x.d.astype(float)
        v = x.raw_student_probability.astype(float)
        loss = ((v - y) ** 2).groupby(x.sample_id, sort=False).mean()
        np.testing.assert_allclose(
            spearmanr(d.iloc[: len(loss)], loss)[0],
            assoc.query('task==@t and split==@s and outcome=="raw"').spearman.iloc[0],
        )
        for i, r in bins.query(
            'task==@t and split==@s and scheme=="fixed" and method=="raw"'
        ).iterrows():
            if pd.isna(r.auc):
                continue
            mask = np.searchsorted([0, 0.05, 0.1, 0.2, 0.4, 1], d) == r.bin
            np.testing.assert_allclose(
                r.auc,
                np.mean(
                    [
                        roc_auc_score(
                            y[mask & (x.seed == seed)], v[mask & (x.seed == seed)]
                        )
                        for seed in x.seed.unique()
                    ]
                ),
            )
pd.DataFrame(checks).to_csv(O / "audit/checks.csv", index=False)
print("Validated workbook, files, Spearman and fixed-bin AUROCs")

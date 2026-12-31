import json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from scipy.special import expit

R = Path("results/round8_unified_maintable")
gold = json.load(open("../datasets/hateful_memes/test_seen.json"))
ids = [r["id"] for r in gold]
y = np.array([r["label"] for r in gold])
rows = []
for s in (41, 42, 43):
    orders = []
    schedules = []
    for k in ["Raw", "SAIP", "Raw10", "SAIP10", "R8_HM_ShrinkSAIP_050"]:
        root = (
            Path("results/hm_direct_iv3_supplements")
            if k in ["Raw", "SAIP"]
            else (
                Path("results/acl_supplement_e01_e11/hm")
                if k.endswith("10")
                else R / "hm"
            )
        )
        d = root / f"{k}_{s}"
        log = list(map(json.loads, open(d / "full/log.jsonl")))
        lr = [v["lr"] for v in log]
        warm = int(np.argmax(lr)) + 1
        orders.append(json.load(open(d / "full/summary.json"))["order"])
        schedules.append(lr)
        files = (
            [d / "test/test_predictions.jsonl"]
            if (d / "test/test_predictions.jsonl").exists()
            else sorted((d / "test").glob("test_*.jsonl"))
        )
        pred = [a for f in files for a in map(json.loads, open(f))]
        lookup = {a["image_id"]: a for a in pred}
        assert (
            set(lookup) == set(ids)
            and len(pred) == len(ids)
            and all(lookup[i]["label"] == t for i, t in zip(ids, y))
        )
        p = expit([lookup[i]["logit_fp32"] for i in ids])
        rows.append(
            dict(
                method=k,
                seed=s,
                warmup=warm,
                updates=len(log),
                n=len(p),
                AUROC=roc_auc_score(y, p) * 100,
                Brier=((p - y) ** 2).mean(),
                case30571=p[ids.index("30571")],
                source=str(d),
            )
        )
    assert all(o == orders[0] for o in orders)
    assert schedules[0] == schedules[1] and schedules[2] == schedules[3] == schedules[4]
df = pd.DataFrame(rows)
print(df.groupby("method").mean(numeric_only=True))
df.to_csv("motivation_experiments/audit/hm_warmup.csv", index=False)
assert df.warmup.tolist() == [6, 6, 10, 10, 10] * 3
workbook = pd.read_excel("new.xlsx", sheet_name=5, header=None)
case = workbook.loc[workbook[1].astype(str) == "30571"].iloc[0]
np.testing.assert_allclose(
    df.query('method=="Raw"').case30571.mean(), float(case.iloc[9]), atol=1e-9
)
r = Path("motivation_experiments/results")
data = pd.read_csv(r / "strength_by_seed.csv").query("task=='HM' and split=='test'")
for method, rho in [("Raw10", 0), ("SAIP10", 1), ("R8_HM_ShrinkSAIP_050", 0.5)]:
    v = df[df.method == method].sort_values("seed")
    u = data[data.rho == rho].sort_values("seed")
    np.testing.assert_allclose(v.AUROC / 100, u.auc, atol=1e-12, rtol=0)
    np.testing.assert_allclose(v.Brier, u.brier, atol=1e-12, rtol=0)
    if rho != 0.5:
        cases = json.load(open(r / "case_studies.json"))
        np.testing.assert_allclose(
            v.case30571,
            [
                e["full_student_probability" if rho else "raw_student_probability"]
                for e in cases
                if e["sample_id"] == "30571"
            ],
        )
rr = pd.read_csv(r / "gate_stability.csv").query('task=="HM"').iloc[0]
assert rr.gate == 1
np.testing.assert_allclose(
    rr.regret,
    data.groupby("rho").brier.mean().loc[1] - data.groupby("rho").brier.mean().min(),
    atol=1e-12,
)

from pathlib import Path
import numpy as np, pandas as pd, json, sys, pickle, openpyxl, hashlib, re
from scipy.special import expit
from concurrent.futures import ThreadPoolExecutor

sys.path[:0] = ["training", "results/round7_shrinkage_closure"]
import saip_risk as core, targets as t

O = Path("motivation_experiments")
R = Path("results")
A = t.R
B = R / "round8_unified_maintable"
js = lambda p: json.loads(p.read_text())
lines = lambda p: list(map(json.loads, p.open()))
keys = {}
audit = []
db = {}


def align(rows, ids, key="id"):
    d = {r[key]: r for r in rows}
    assert len(d) == len(rows) == len(ids) and set(ids) == set(d)
    return [d[i] for i in ids]


def save(task, sp, ids, g, y, x, pred, **kw):
    assert len(set(ids)) == len(ids) == len(g) == len(y)
    for (m, s), (p, th, path) in pred.items():
        assert len(p) == len(y) and np.isfinite(p).all()
        audit.append(
            dict(
                task=task,
                split=sp,
                rho=m,
                seed=s,
                n=len(ids),
                unique=len(set(ids)),
                missing=0,
                threshold=th,
                checkpoint=path,
                alignment="index" if "/" in task else "id or history.py order",
            )
        )
    if not pred:
        audit.append(
            dict(
                task=task,
                split=sp,
                n=len(ids),
                unique=len(set(ids)),
                missing="Missing students",
            )
        )
    if x is not None:
        assert len(x) == len(ids) and all(np.isfinite(v).all() for v in x)
    db[task, sp] = (ids, g, np.array(y, float), x, pred, kw)
    print(task, sp, len(ids), len(pred), flush=True)


def loadv(d, sp, ids, y):
    f = d / (sp + "_predictions.jsonl")
    rows = (
        lines(f)
        if f.exists()
        else sum([lines(d / f"{sp}_{i}.jsonl") for i in range(8)], [])
    )
    a = align(rows, ids, "image_id" if "image_id" in rows[0] else "id")
    assert all(v.get("label", b) == b for v, b in zip(a, y))
    return np.array([v.get("logit_fp32", v.get("z")) for v in a])


def vision(task):
    hm = task == "HM"
    family = task not in ["HM", "EVADE"]
    ds = "hateful_memes" if hm else "evade-bench"
    d = B / task.lower()
    base = Path("../datasets") / ds
    for sp in ["dev", "test", "train"]:
        if family and sp == "train":
            continue
        gold = js(base / ("train.json" if sp == "train" else sp + "_seen.json"))
        ids = [r["id"] for r in gold]
        y = [r["label"] for r in gold]
        if family:
            x = None
            if sp == "dev":
                a = np.load(B / (task + "_dev.npz"))
                assert list(a["ids"]) == ids
                x = a["x"]
        elif sp == "dev":
            i, v, _, x = core.load(task, "Qwen3")
            assert i == ids and np.array_equal(v, y)
        elif sp == "test":
            rows = align(
                lines(
                    Path("diagnostics/paper_test_conflicts") / ds / "predictions.jsonl"
                ),
                ids,
            )
            assert [r["label"] for r in rows] == y
            x = np.array(
                [
                    [r["z_y"], *([r["z_rule"]] if hm else r["rule_logits"].values())]
                    for r in rows
                ]
            )
        elif hm:
            x = np.array(
                [
                    [r["z_Y"], r["z_P"]]
                    for r in align(
                        lines(R / "hm_singlep_opcd/cache/train/scores.jsonl"),
                        ids,
                        "image_id",
                    )
                ]
            )
        else:
            x = np.array(
                [
                    r["logits"]
                    for r in align(
                        sum(
                            [
                                lines(f)
                                for f in (R / "evade_offline_rule_seed42").glob(
                                    "no_evidence_?.jsonl"
                                )
                            ],
                            [],
                        ),
                        ids,
                    )
                ]
            )
        pred = {}
        if sp != "train":
            for rho, k in [
                (0, "Raw"),
                (1, "SAIP"),
                (0.5, "Shrink050"),
                (0.25, "025"),
                (0.75, "075"),
            ]:
                for seed in [41, 42, 43]:
                    name = f"{k}_{seed}"
                    if family:
                        if rho in [0.25, 0.75]:
                            continue
                        path = B / "family" / task / name
                        v = js(path / "frozen.json")
                        z = loadv(path, sp, ids, y)
                    elif rho in (0, 1):
                        if hm:
                            name = f"{k}10_{seed}"
                        v = next(
                            a
                            for a in t.read(B / "vision_full.csv")
                            if a["task"] == task and a["name"] == name
                        )
                        path = v["source"]
                        z = np.load(B / "history" / f"{task}_{name}.npz")[sp]
                        np.testing.assert_allclose(
                            z,
                            loadv(
                                Path(path if sp == "dev" else v["test_path"]),
                                sp,
                                ids,
                                y,
                            ),
                        )
                    else:
                        name = f"R8_{task}_ShrinkSAIP_{int(100*rho):03}_{seed}"
                        v = js(d / "frozen_dev_thresholds.json").get(name)
                        if not v:
                            continue
                        path = v["adapter"]
                        z = loadv(
                            (
                                (Path(path) if sp == "dev" else d / name / "test")
                                if hm
                                else d / name
                            ),
                            sp,
                            ids,
                            y,
                        )
                    p = expit(z.astype(float))
                    if sp == "dev":
                        assert abs(np.mean((p - y) ** 2) - float(v["dev"])) < 1e-7
                    pred[rho, seed] = (p, float(v["threshold"]), str(path))
        save(task, sp, ids, ids, y, x, pred, image=[r["image"] for r in gold])


def math():
    f = R / "math_prm800k_seed42/data"
    train = lines(f / "train.jsonl")
    ym = {r["id"]: r["label"] for r in lines(f / "annotations.jsonl")}
    ids, tr = t.read_train(t.P / "kd")
    ref = pd.read_csv(t.P / "E28_targets.csv")
    assert ids == list(ref.id)
    for sp in ["train", "dev"]:
        gold = lines(f / (sp + ".jsonl"))
        ii = [r["id"] for r in gold]
        rows = align(
            lines(R / "math_prm800k_3routes_eval/C_cache" / sp / "scores.jsonl"), ii
        )
        save(
            "legacy128/128",
            sp,
            ii,
            [v["group"] for v in gold],
            [ym.get(i, np.nan) for i in ii],
            [np.array([r["overall"], *r["steps"]]) for r in rows],
            {},
        )
    dev = t.read(R / "saip_round3/dev_index.csv")
    z = {}
    for sub in ["pilot", "new"]:
        z.update(t.data(R / "saip_round3" / sub))
    D = R / "math_track_c_final_closure/blind"
    man = js(D / "manifest.json")
    for file, key in [("inputs.jsonl", "sha"), ("labels.json", "labels")]:
        assert hashlib.sha256((D / file).read_bytes()).hexdigest() == man[key]
    pb = lines(D / "inputs.jsonl")[:3400]
    for h, l, a, b, c in [
        (128, 128, "S1", "S2", "P20"),
        (128, 512, "S1", "S5", "R7_P2_SAIP_128_512"),
        (512, 128, "S3", "S8", "R7_P2_SAIP_512_128"),
        (512, 512, "S3", "S4", "P21"),
    ]:
        task = f"{h}/{l}"
        p, u = tr[int(h == 512)][0], tr[int(l == 512)][1]
        np.testing.assert_allclose(t.solver(p, u)(), ref[b], atol=1e-12)
        save(
            task,
            "train",
            ids,
            [r["group"] for r in train],
            [ym.get(i, np.nan) for i in ids],
            [np.r_[v, w[np.isfinite(w)]] for v, w in zip(p, u)],
            {},
        )
        for sp in ["dev", "test"]:
            pred = {}
            for v in t.read(A / "freeze.csv"):
                if v["method"] not in (a, b, c):
                    continue
                m = [a, b, c].index(v["method"])
                path = A / ("Dev" if sp == "dev" else "PB") / (v["name"] + ".f32")
                pr = expit(np.fromfile(path, "f").astype(float))
                if sp == "dev":
                    assert (
                        abs(
                            np.mean(
                                (pr - np.array([int(r["label"]) for r in dev])) ** 2
                            )
                            - float(v["dev"])
                        )
                        < 1e-7
                    )
                pred[[0, 1, 0.5][m], int(v["seed"])] = (
                    pr,
                    float(v["threshold"]),
                    v["folder"],
                )
            if sp == "dev":
                save(
                    task,
                    sp,
                    [r["id"] for r in dev],
                    [r["group"] for r in dev],
                    [r["label"] for r in dev],
                    [
                        np.array(
                            [
                                z[i, j, l if j else h]["z"]
                                for j in range(int(r["steps"]) + 1)
                            ]
                        )
                        for i, r in enumerate(dev)
                    ],
                    pred,
                )
            else:
                save(
                    task,
                    sp,
                    [r["id"] for r in pb],
                    [
                        hashlib.sha256(
                            " ".join(r["problem"].split()).encode()
                        ).hexdigest()
                        for r in pb
                    ],
                    js(D / "labels.json")["pb"],
                    None,
                    pred,
                    steps=[len(r["steps"]) for r in pb],
                )


with ThreadPoolExecutor(6) as pool:
    jobs = [
        pool.submit(vision, k) for k in ["HM", "EVADE", "InternVL3", "Qwen25VL"]
    ] + [pool.submit(math)]
    for j in jobs:
        j.result()
pickle.dump(db, open(O / "audit/cache.pkl", "wb"))
for row in audit:
    if "checkpoint" in row:
        path = Path(row["checkpoint"])
        weights = list(path.glob("*.safetensors")) or list(
            (path / "train").glob("*.safetensors")
        )
        row["weights_present"] = bool(weights)
        row["weights_file"] = "|".join(map(str, weights))
        row["directory_present"] = path.is_dir()
pd.DataFrame(audit).sort_values(["task", "split", "rho", "seed"]).to_csv(
    O / "audit/sample_alignment.csv", index=False
)
with open(O / "audit/data_inventory.md", "w") as f:
    print("# Workbook inventory", file=f)
    for p in [
        *Path(".").glob("*.xlsx"),
        R / "paper_camera_ready_polish/paper_final.xlsx",
    ]:
        print(
            "-",
            p,
            ", ".join(openpyxl.load_workbook(p, read_only=True).sheetnames),
            file=f,
        )

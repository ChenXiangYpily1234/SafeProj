"""Read only archived Llama PB and PRM800K scores on CPU. Create a fresh audit JSON."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = ROOT / "results"
C = R / "math_track_c_final_closure"
B = C / "blind"
A = R / "acl_arr_rebuttal_exp"
L = A / "llama_family"
DEV = R / "math_prm800k_seed42/data"
SEEDS = (41, 42, 43)
METHODS = ("Raw", "ProductAND", "MinStep", "R2Guard", "SAIP_Unnorm")
TOL = 1e-12


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f]


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha(path, expected=None):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    check(expected is None or expected == digest, f"SHA mismatch at {path}")
    return digest


def compare(path, data, reference):
    errors = {k: abs(float(v) - float(reference[k])) for k, v in data.items()}
    check(all(e <= TOL for e in errors.values()), f"Metric mismatch at {path}: {errors}")
    return max(errors.values())


def verify_data():
    manifest = load(B / "manifest.json")
    source = ROOT / "diagnostics/math_verification_formal/evaluation.jsonl"
    idx = R / "saip_round3/dev_index.csv"
    idx4 = R / "saip_round4/dev_index.csv"
    checksums = {
        str(source): sha(source, manifest["inputs"][str(source)]),
        str(B / "inputs.jsonl"): sha(B / "inputs.jsonl", manifest["sha"]),
        str(B / "labels.json"): sha(B / "labels.json", manifest["labels"]),
        str(idx): sha(idx), str(idx4): sha(idx4, sha(idx)),
    }
    src = [x for x in lines(source) if x["split"] in ("gsm8k", "math", "olympiadbench", "omnimath")]
    x = lines(B / "inputs.jsonl")
    check(len(x) == 7400, "Expected PB 3400 followed by 4000 MATH candidates")
    x = x[:3400]
    y = np.asarray(load(B / "labels.json")["pb"], dtype=int)
    check(len(src) == len(y) == len({v["id"] for v in x}) == 3400, "PB length/ID mismatch")
    for i, row in enumerate(src):
        check(x[i] == {k: row[k] for k in ("id", "problem", "steps")} and y[i] == row["label"],
              f"Wrong PB row or label {i}")
    buckets = np.digitize([len(v["steps"]) for v in x], [6, 11])
    pb = dict(n=len(y), positive=int(y.sum()), negative=int((1-y).sum()),
              split_counts=dict(Counter(v["split"] for v in src)),
              step_bucket_counts=np.bincount(buckets).tolist(),
              selection="inputs.jsonl[:3400] with labels.json.pb, in original order")

    dmeta = load(DEV / "manifest.json")["sha256"]
    for f in ("dev.jsonl", "annotations.jsonl"):
        checksums[str(DEV / f)] = sha(DEV / f, dmeta[f])
    dev, index = lines(DEV / "dev.jsonl"), table(idx)
    ids = {v["id"] for v in dev}
    check(len(dev) == len(ids) == len(index) == 500, "Dev length/ID mismatch")
    ann = [a for a in lines(DEV / "annotations.jsonl") if a["id"] in ids]
    labels = {a["id"]: a for a in ann}
    check(len(ann) == len(labels) == 500, "Dev annotation mismatch")
    for i, (r, d) in enumerate(zip(index, dev)):
        a = labels[d["id"]]
        check(int(r["i"]) == i and r["id"] == d["id"] and r["group"] == d["group"]
              and int(r["steps"]) == len(d["steps"]) and int(r["first_error"]) == a["first_error"]
              and int(r["label"]) == a["label"] == int(a["first_error"] == -1), f"Dev index row {i}")
    dy = np.array([int(r["label"]) for r in index])
    d = dict(n=len(dy), positive=int(dy.sum()), questions=len({r["group"] for r in index}),
             steps=sum(int(r["steps"]) for r in index), index_matches_both_archives=True)
    check((d["positive"], d["questions"], d["steps"]) == (207, 197, 6350), "Dev fingerprint")
    return y, buckets, dy, pb, d, checksums


def read_scores(path, expected, n, rank_prefix):
    digest = sha(path, expected)
    z = np.fromfile(path, dtype="<f4")
    check(z.size == n and np.isfinite(z).all(), f"Invalid float32 vector {path}")
    for rank in range(8):
        shard = path.with_name(f"{rank_prefix}{rank}.f32")
        check(z[rank::8].tobytes() == shard.read_bytes(), f"Incorrect shard {shard}")
    return expit(z.astype(np.float64)), digest


def rank_metrics(y, p):
    # Group tied probabilities at a common threshold. Equal scores get half AUROC credit.
    order = np.argsort(-p, kind="stable")
    end = np.flatnonzero(np.r_[np.diff(p[order]) != 0, True])
    tp = y[order].cumsum()[end]
    fp = end + 1 - tp
    pos, neg = tp[-1], fp[-1]
    dp, dn = np.diff(tp, prepend=0), np.diff(fp, prepend=0)
    return dict(auroc=float(np.dot(tp - 0.5*dp, dn)/(pos*neg)),
                ap=float(np.dot(dp, tp/(tp+fp))/pos),
                recall_at_5pct_fpr=float(tp[fp <= neg*0.05].max(initial=0)/pos),
                recall_at_10pct_fpr=float(tp[fp <= neg*0.10].max(initial=0)/pos))


def macro_f1(y, p, t):
    pred = p >= t
    tp = np.sum(pred & (y == 1))
    tn = np.sum(~pred & (y == 0))
    err = len(y) - tp - tn
    return float(tp/max(1, 2*tp + err) + tn/max(1, 2*tn + err))


def pb_metrics(y, p, t, buckets):
    out = rank_metrics(y, p)
    out.update(macro_f1_at_0_5=macro_f1(y, p, 0.5), macro_f1_at_tstar=macro_f1(y, p, t),
               brier=float(np.mean((p-y)**2)),
               ece_15_equal_width=float(np.abs(np.bincount(np.minimum(14, (15*p).astype(int)),
                                                          weights=p-y)).sum()/len(y)))
    for k, name in enumerate(("auc_1_5", "auc_6_10", "auc_11plus")):
        mask = buckets == k
        out[name] = rank_metrics(y[mask], p[mask])["auroc"]
    return out


def audit():
    y, buckets, dy, pb, dev, hashes = verify_data()
    done = load(L / "blind/complete.json")
    models = load(L / "math_models.json")
    scores, main, curves = [table(L / f) for f in ("scores.csv", "main.csv", "curves.csv")]
    refs = {f"KD_{r['method']}_{r['seed']}": r for r in scores}
    summaries = {r["method"]: r for r in main}
    expected = {f"KD_{m}_{s}" for m in METHODS for s in SEEDS}
    check(set(models) == set(done) == set(refs) == expected and len(scores) == 15, "Seed set mismatch")
    check(set(summaries) == set(METHODS) and len(main) == 5, "Method set mismatch")
    pair = load(A / "gate/scan.json")["pair"]
    for path in (L / "math_models.json", L / "blind/complete.json", L / "scores.csv", L / "main.csv",
                 L / "curves.csv", A / "gate/scan.json", L / "stats.py", C / "code/blindstats.py",
                 C / "code/paired_eval.py", ROOT / "training/hm_saip_opcd/metrics.py"):
        hashes[str(path)] = sha(path)
    anchors, seed_error, main_error = {}, 0., 0.
    for method in METHODS:
        seeds = {}
        for seed in SEEDS:
            name = f"KD_{method}_{seed}"
            row, model = refs[name], models[name]
            folder = L / "blind" / name
            info = load(folder / "metrics.json")
            sha(folder / "metrics.json", done[name])
            check(info["name"] == name and info["pb"]["n"] == int(row["n"]) == len(y), name)
            p, digest = read_scores(folder / "scores.f32", info["sha"], len(y), "rank")
            cp = Path(model["folder"])
            check(load(cp / "adapter_config.json")["base_model_name_or_path"] == pair[1]["path"], name)
            check(load(cp / "weights.json")["adapter"] == model["adapter_sha"], f"Adapter record {name}")
            options = [r for r in curves if r["name"] == name]
            check(sorted(int(v["step"]) for v in options) == [62,124,186,248], name)
            best = min(options, key=lambda r: (float(r["brier"]), int(r["step"])))
            check(best["folder"] == str(cp) and best["selected"] == "True" and
                  int(best["step"]) == int(row["step"]) == model["step"], f"Checkpoint selection {name}")
            dp, ddigest = read_scores(cp / "dev.f32", load(cp / "dev.json")["sha"], len(dy), "score")
            candidates = np.unique(np.r_[0., dp, 0.5, 1.])
            t = float(max(candidates, key=lambda x: (macro_f1(dy, dp, x), -x)))
            db = float(np.mean((dp-dy)**2))
            for ref in (best, model):
                compare(cp, dict(threshold=t, brier=db, n=len(dy)), ref)
            metrics = pb_metrics(y, p, t, buckets)
            seed_error = max(seed_error, compare(name, dict(**metrics, threshold=t), row))
            seeds[str(seed)] = dict(**metrics, n=len(y), threshold=t, step=model["step"],
                                    scores_path=str(folder/"scores.f32"), sha256=digest,
                                    dev_scores_path=str(cp/"dev.f32"), dev_sha256=ddigest, dev_brier=db)
        stats = {}
        for key in metrics:
            values = [v[key] for v in seeds.values()]
            stats[key + "_mean"] = float(np.mean(values))
            stats[key + "_std"] = float(np.std(values, ddof=1))
        main_error = max(main_error, compare(method, stats, summaries[method]))
        anchors[method] = dict(**stats, per_seed=seeds, latex=f"{100*stats['auroc_mean']:.2f} & {stats['brier_mean']:.4f}")
    check(anchors["Raw"]["latex"] == "74.39 & 0.3301" and anchors["SAIP_Unnorm"]["latex"] == "77.03 & 0.1953",
          "Paper anchor mismatch")
    return dict(anchors=anchors, status="COMPUTED_FROM_SAVED_SCORES", verification="PASS",
                protocol=dict(seeds=SEEDS, ddof=1, n=len(y), auroc_scale="0 to 1", pb=pb, dev=dev,
                              probabilities="expit(float64(float32(Yes minus No logit)))",
                              calibration="No Platt or temperature scaling in archived blind evaluation",
                              threshold="PRM Dev macro F1 optimum, lowest threshold on ties",
                              checkpoint="Minimum PRM Dev Brier, earliest step on ties"),
                checks=dict(pb_score_sha256=15, pb_metadata_sha256=15, pb_shards=120,
                            dev_score_sha256=15, dev_shards=120, metrics_per_seed=len(metrics),
                            max_abs_error_scores_csv=seed_error, max_abs_error_main_csv=main_error,
                            tolerance=TOL, adapter_validation="Metadata comparison only, no model loads"),
                input_sha256=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "anchors.json")
    args = parser.parse_args()
    report = audit()
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as f:
        f.write(text)
    print(args.output, report["checks"])
    for method, values in report["anchors"].items():
        print(method, values["latex"])

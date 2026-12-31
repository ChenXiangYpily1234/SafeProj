#!/usr/bin/env python3
"""Figure 1. CPU-only audit of the frozen exported scores. No experiment code imports.
Run with CUDA_VISIBLE_DEVICES="" python -B results/fig1_conflict_audit/compute_conflict_stats.py
--check performs the full calculation and byte-compares existing deliverables without writing.
"""
import os, sys, io, csv, json, math, hashlib, gzip, re, zlib
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise SystemExit('Requires enabled assertions and CUDA_VISIBLE_DEVICES=""')
sys.dont_write_bytecode = True
O = Path(__file__).resolve().parent
R, ROOT = O.parent, O.parents[1]
assert O.name == "fig1_conflict_audit" and R.name == "results"
for k in ("TMPDIR", "TEMP", "TMP"):
    os.environ[k] = str(O)
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

U = R / "round8_unified_maintable"
V = R / "round7_shrinkage_closure"
M = ROOT / "motivation_experiments/results"
D = R / "pb512_risk_decomposition"
B = R / "math_track_c_final_closure/blind"
C = R / "saip_round3"
H = "HM"
E = "EVADE"
P = "PB 512/512"
Q = "HM Qwen3.5"
S = "PB 128/128"
X = "PB 128/512"
SEEDS = (41, 42, 43)
TEACH = {
    H: ("HM_Qwen3", 0.2348, 0.2194),
    E: ("EVADE_Qwen3", 0.2532, 0.2242),
    P: ("512/512", 0.1472, 0.1209),
    Q: ("HM_Qwen35", 0.2040, 0.2199),
    S: ("128/128", 0.3173, 0.2470),
    X: ("128/512", 0.3173, 0.1346),
}
# Each tuple is (archive key, Table 2 Brier, AUROC in percent).
STUD = {
    H: [("Raw10", 0.2259, 72.58), ("M03", 0.2421, 73.62), ("SAIP10", 0.2190, 75.52)],
    E: [("Raw", 0.2508, 60.03), ("NoisyOR", 0.2174, 64.52), ("SAIP", 0.2238, 63.32)],
    P: [("S3", 0.1230, 91.25), ("R8_Math512_ProductAND", 0.1632, 89.97), ("P21", 0.1224, 91.54)],
}
FROZEN = {H: (0.3042, 72.54), E: (0.2781, 65.89), P: (0.1050, 95.97)}
N = {H: 1000, E: 2000, P: 3400}
METHODS = ["Raw KD", "Rigid AND/OR", "SafeProj"]
catalog = {}
audits = []
pairs = []
rows = []
thresholds = {}
crosschecks = []
gold = {}


def fpath(p):
    return p if p.is_absolute() else ROOT / p


def read(p):
    return json.loads(p.read_bytes())


def csvrows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def jsonl(p):
    with p.open(encoding="utf-8") as f:
        return list(map(json.loads, f))


def hashed(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def register(key, paths, fields):
    paths = [paths] if isinstance(paths, Path) else list(paths)
    assert paths and len(paths) == len(set(paths)), key
    for p in paths:
        assert p.is_absolute() and p.is_file(), p
    spec = dict(files=[str(p) for p in paths], fields=fields)
    if key in catalog:
        assert catalog[key] == spec
    else:
        catalog[key] = spec
    return key


def close(x, y, eps=1e-12):
    np.testing.assert_allclose(x, y, atol=eps, rtol=0, equal_nan=False)


def finite(*vectors):
    nan_count = sum(int(np.isnan(v).sum()) for v in vectors)
    assert nan_count == 0 and all(np.isfinite(v).all() for v in vectors), "NaN/Inf"
    return nan_count


def prob(*vectors):
    finite(*vectors)
    assert all(v.ndim == 1 and v.min() >= 0 and v.max() <= 1 for v in vectors)


def aligned(samples, ids, key):
    d = {r[key]: r for r in samples}
    assert len(samples) == len(d) == len(ids) and d.keys() == set(ids)
    return [d[i] for i in ids]


def one(it):
    (v,) = it
    return v


def risk(y, p):
    return float(np.mean((p - y) ** 2))


def auc(y, p):
    return float(roc_auc_score(y, p) * 100.0)


def tstar(y, p):
    # training/hm_saip_opcd/metrics.py::best_dev_threshold, including lowest tie.
    prob(p)
    candidates = np.unique(np.r_[0.0, p, 0.5, 1.0])

    def score(t):
        pred = p >= t
        tp = int(np.sum(pred & (y == 1)))
        tn = int(np.sum((~pred) & (y == 0)))
        err = len(y) - tp - tn
        return tp / max(2 * tp + err, 1) + tn / max(2 * tn + err, 1)

    return float(max(candidates, key=lambda t: (score(t), -t)))


def paper():
    # The local PDF uses PDFLaTeX TJ text streams. Match by row values, not page indices.
    pdf = ROOT / "main.pdf"
    register(
        "paper",
        [
            pdf,
            ROOT / "main_tables.tex",
            R / "round10_review_response/gates.csv",
            U / "summary.csv",
            U / "metrics.csv",
        ],
        "Table 2 test AUROC/Brier, Dev R0/R1 for SAIP, seed rows and sample SD",
    )
    chunks = []
    data = pdf.read_bytes()
    for m in re.finditer(rb"\bstream\r?\n", data):
        try:
            s = zlib.decompress(data[m.end() :])
        except zlib.error:
            continue
        if b"0.3173" in s or b"0.2259" in s:
            chunks.append("".join(x.decode("latin1") for x in re.findall(rb"\(([^()]{1,140})\)", s)))
    cache = one(s for s in chunks if "0.3173" in s and "0.2040" in s)
    test = one(s for s in chunks if "0.2259" in s and "0.2421" in s)
    assert "Table6:" in cache and "Table2:" in test
    for key, (name, rv, qv) in TEACH.items():
        assert f"{rv:.4f}{qv:.4f}" in cache, (key, rv, qv)
    for ds in STUD:
        for k, b, a in STUD[ds] + [("Frozen", *FROZEN[ds])]:
            assert f"{a:.2f}{b:.4f}" in test, (ds, k, b, a)
    return {
        "pdf": str(pdf),
        "sha256": hashed(pdf),
        "student_table": 2,
        "dev_cache_table": 6,
        "requested_teacher_table_number": 15,
        "note": "The local main.pdf labels the Dev cache risk table 6. Values checked in its PDF text streams.",
    }


def load_gold():
    for ds, folder in [(H, "hateful_memes"), (E, "evade-bench")]:
        for sp in ("dev", "test"):
            f = ROOT.parent / "datasets" / folder / (sp + "_seen.json")
            data = read(f)
            gold[ds, sp] = (
                [r["id"] for r in data],
                np.array([r["label"] for r in data], int),
                register(ds + "_" + sp + "_gold", f, "id, label in dataset order"),
            )
    idx = csvrows(C / "dev_index.csv")
    prm = R / "math_prm800k_seed42/data"
    dev = jsonl(prm / "dev.jsonl")
    ann = {r["id"]: r for r in jsonl(prm / "annotations.jsonl")}
    assert len(dev) == len(idx) == 500 and len(set(r["group"] for r in idx)) == 197
    for j, (r, item) in enumerate(zip(idx, dev)):
        assert int(r["i"]) == j and r["id"] == item["id"] and int(r["steps"]) == len(item["steps"])
        assert r["group"] == item["group"] and int(r["label"]) == ann[r["id"]]["label"] == int(
            int(r["first_error"]) == -1
        )
    gold[P, "dev"] = (
        [r["id"] for r in idx],
        np.array([int(r["label"]) for r in idx]),
        register(
            "PRM_dev_gold",
            [C / "dev_index.csv", prm / "dev.jsonl", prm / "annotations.jsonl"],
            "i, id, group, steps, label, first_error",
        ),
    )
    meta = read(B / "manifest.json")
    assert hashed(B / "inputs.jsonl") == meta["sha"] and hashed(B / "labels.json") == meta["labels"]
    all_rows = jsonl(B / "inputs.jsonl")
    assert len(all_rows) == 7400
    data = all_rows[:3400]
    y = np.array(read(B / "labels.json")["pb"], int)
    source = ROOT / "diagnostics/math_verification_formal/evaluation.jsonl"
    assert hashed(source) == meta["inputs"][str(source)]
    original = [r for r in jsonl(source) if r["split"] in ("gsm8k", "math", "olympiadbench", "omnimath")]
    assert len(data) == len(original) == len(y) == 3400 and sum(y) == 1179
    for j, r in enumerate(original):
        assert data[j] == {k: r[k] for k in ("id", "problem", "steps")} and r["label"] == y[j]
    gold[P, "test"] = (
        [r["id"] for r in data],
        y,
        register(
            "PB_test_gold",
            [B / "inputs.jsonl", B / "labels.json", B / "manifest.json", source],
            "first 3400 inputs, labels.pb, checked against original split/id/problem/steps/label",
        ),
    )
    for (ds, sp), (ids, y, _) in gold.items():
        assert len(ids) == len(y) == len(set(ids)) == (500 if sp == "dev" else N[ds])
        assert set(y) == {0, 1}
        finite(y)
    assert int(gold[E, "dev"][1].sum()) == 352 and int(gold[E, "test"][1].sum()) == 1456
    return idx, data


def visual_history(ds, tag):
    v = one(r for r in csvrows(U / "vision_full.csv") if r["task"] == ds and r["name"] == tag)
    path = U / "history" / f"{ds}_{tag}.npz"
    key = register(f"{ds}_{tag}", path, "dev, test logits ordered by gold id via history.py/extra_history.py")
    sources = [key]
    out = {}
    with np.load(path, allow_pickle=False) as ar:
        for sp in ["dev", "test"]:
            ids, y, g = gold[ds, sp]
            root = fpath(Path(v["source" if sp == "dev" else "test_path"]))
            full = root / (sp + "_predictions.jsonl")
            files = [full] if full.exists() else [root / f"{sp}_{i}.jsonl" for i in range(8)]
            sources.append(
                register(f"{ds}_{tag}_{sp}_origin", files, "image_id or id, label, logit_fp32 or z")
            )
            src = [a for f in files for a in jsonl(f)]
            orig = aligned(src, ids, "image_id" if "image_id" in src[0] else "id")
            assert all(r.get("label", t) == t for r, t in zip(orig, y))
            z = np.array([r.get("logit_fp32", r.get("z")) for r in orig], float)
            finite(z)
            assert np.array_equal(ar[sp], z), (ds, tag, sp)
            out[sp] = z
    return out, sources, float(v["threshold"])


def pb_student(tag):
    root = U if tag.startswith("R8_") else V
    assert hashed(root / "freeze.csv") == (root / "dev.lock").read_text().strip()
    v = one(r for r in csvrows(root / "freeze.csv") if r["name"] == tag)
    p = root / "PB" / (tag + ".f32")
    d = root / "Dev" / (tag + ".f32")
    d0 = fpath(Path(v["folder"])) / "dev.f32"
    assert hashed(d) == hashed(d0) == read(d0.parent / "dev.json")["sha"]
    refs = [
        register(
            tag,
            [p, d, d0, d0.parent / "dev.json", root / "freeze.csv", root / "dev.lock"],
            "test and Dev float32 logits in blind order, checkpoint Dev copy, frozen thresholds",
        )
    ]
    return (
        {sp: np.fromfile(f, dtype="<f4").astype(float) for sp, f in [("test", p), ("dev", d)]},
        refs,
        float(v["threshold"]),
    )


def pb_dev_logits(idx):
    db = {}
    paths = []
    for group in ["pilot", "new"]:
        files = sorted((C / group).glob("*.json"))
        paths.extend(files)
        for file in files:
            for r in read(file):
                if r["cap"] not in (128, 512):
                    continue
                k = (r["i"], r["j"], r["cap"])
                assert k not in db
                db[k] = r["z"]
    assert len(db) == 2 * (500 + 6350)
    src = register("PB_dev_logits", paths, "i, j=0 overall or 1..steps, cap=128/512, z")
    out = {}
    for key, h, l in [(P, 512, 512), (S, 128, 128), (X, 128, 512)]:
        z = np.array([db[i, 0, h] for i in range(500)])
        a = [np.array([db[i, j, l] for j in range(1, int(r["steps"]) + 1)]) for i, r in enumerate(idx)]
        assert sum(map(len, a)) == 6350
        out[key] = (z, a, [src])
    return out


def pb_test_logits(data):
    ids, y, _ = gold[P, "test"]
    targets = csvrows(D / "targets.csv")
    with np.load(D / "frozen.npz", allow_pickle=False) as ar:
        assert ids == ar["ids"].tolist() and np.array_equal(y, ar["y"]) and len(set(ar["groups"])) == 2842
        G = ar["G"]
        z = ar["z"]
        assert len(targets) == len(z) == 3400 and all(
            r["sample_id"] == ids[i]
            and r["problem_id"] == ar["groups"][i]
            and int(r["i"]) == i
            and int(r["G"]) == G[i] == len(data[i]["steps"])
            and float(r["z_Y"]) == z[i]
            for i, r in enumerate(targets)
        )
    overall = sorted((U / "PB512").glob("overall*.json"))
    base = [r for path in overall for r in read(path)]
    assert len(base) == 3400 and sorted(r["i"] for r in base) == list(range(3400))
    assert all(r["cap"] == 512 and r["j"] == 0 and r["z"] == z[r["i"]] for r in base)
    meta = csvrows(D / "shard_manifest.csv")
    assert len(meta) == 275

    def each(r):
        f = D / "shards" / r["file"]
        b = f.read_bytes()
        assert hashlib.sha256(b).hexdigest() == r["sha256"]
        v = json.loads(b)["rows"]
        assert len(v) == int(r["steps"])
        return v

    slots = {}
    with ThreadPoolExecutor(6) as pool:
        for block in pool.map(each, meta):
            for r in block:
                i, j = r["i"], r["g"]
                assert (i, j) not in slots and 0 <= i < len(ids) and 1 <= j <= G[i] and r["j"] == j
                assert r["cap"] == 512 and r["sample_id"] == ids[i] and r["G"] == G[i]
                slots[i, j] = r["z"]
    assert len(slots) == sum(G) == 25697
    a = [np.array([slots[i, j] for j in range(1, n + 1)]) for i, n in enumerate(G)]
    refs = [
        register(
            "PB512_test",
            [D / "targets.csv", D / "frozen.npz", D / "summary.csv", D / "shard_manifest.csv"],
            "i,sample_id,G,z_Y,q_raw,q_full, ids,y,groups; target risks; SHA-256 by shard",
        ),
        register("PB512_overall", overall, "i, cap=512, j=0, z"),
        register(
            "PB512_steps", [D / "shards" / r["file"] for r in meta], "rows[].i, sample_id, g, G, cap, z"
        ),
    ]
    return z, a, refs


def vision_teacher(ds, sp):
    ids, y, _ = gold[H if ds == Q else ds, sp]
    if sp == "test":
        name = "evade-bench" if ds == E else "hateful_memes"
        path = ROOT / "diagnostics/paper_test_conflicts" / name
        manifest = read(path / "manifest.json")
        assert manifest["n"] == len(ids)
        r = aligned(jsonl(path / "predictions.jsonl"), ids, "id")
        assert all(i["label"] == v and i["valid"] and i["evidence"] for i, v in zip(r, y))
        z = np.array([d["z_y"] for d in r])
        if ds == E:
            names = "ABCDEFGHIJKLMNOPQRSTUVWX"
            assert all(set(v["rule_logits"]) == set(names) for v in r)
            a = [[i["rule_logits"][k] for k in names] for i in r]
        else:
            a = [[i["z_rule"]] for i in r]
        refs = [
            register(
                ds + "_evidence_replay",
                [path / "predictions.jsonl", path / "manifest.json"],
                "id, label, z_y, "
                + ("rule_logits A-X" if ds == E else "z_rule")
                + "; independent evidence-replay protocol",
            )
        ]
        return z, np.asarray(a, dtype=float), refs
    if ds == H:
        f = R / "hm_singlep_opcd/cache/dev_seen/scores.jsonl"
        r = aligned(jsonl(f), ids, "image_id")
        x = [[d["z_Y"], d["z_P"]] for d in r]
        ref = register("HM_dev_single", f, "image_id, z_Y, z_P")
    elif ds == Q:
        files = [R / f"hm_cross_model_lora/Qwen35/dev{i}.json" for i in range(8)]
        r = aligned([v for f in files for v in read(f)], ids, 0)
        assert all(v[1] == t for v, t in zip(r, y))
        x = [v[2:4] for v in r]
        ref = register("HM_Qwen35_dev", files, "[0:4] id,label,z_Y,z_P")
    else:
        d = R / "evade_reviewer_supplements/task4_fp32_dev_cache"
        files = [d / f"{i}.jsonl" for i in range(8)]
        x = [v["logits"] for v in aligned([r for f in files for r in jsonl(f)], ids, "id")]
        ref = register("EVADE_dev_OR", files, "id, logits[0] overall and logits[1:25] rules")
    x = np.array(x, float)
    assert x.shape == (500, 25 if ds == E else 2)
    return x[:, 0], x[:, 1:], [ref]


def project(holistic, rules, or_task, alpha):
    # Unnormalized SAIP. For OR, the largest witness always participates.
    ordered = np.sort(rules)
    if or_task:
        ordered = ordered[::-1]
    v, w = holistic, 1 - alpha
    for j, x in enumerate(ordered):
        if (or_task and j > 0 and x <= v) or (not or_task and x >= v):
            break
        v = (w * v + alpha * x) / (w + alpha)
        w += alpha
    # Independent check using all weighted prefix means.
    base = int(or_task)
    means = ((1 - alpha) * holistic + alpha * np.r_[0.0, ordered.cumsum()]) / (
        1 - alpha + alpha * np.arange(len(ordered) + 1)
    )
    alt = means[base:].max() if or_task else means.min()
    assert abs(alt - v) < 1e-11
    return v


def verify_export(ds, sp, ids, y, z, a, q0, q1):
    # The motivation exports repeat teacher targets once per student seed.
    stem = ds if ds in (H, E) else TEACH[ds][0].replace("/", "_")
    f = M / f"{stem}_{sp}.csv.gz"
    ref = register(
        stem + "_" + sp + "_targets",
        f,
        "sample_id,ground_truth,seed,teacher_holistic_logit,teacher_local_logits,teacher_local_scaled,raw_target,projected_target,d",
    )
    ix = {s: i for i, s in enumerate(ids)}
    seen = set()
    t = 4 if ds in (H, E) else 3
    with gzip.open(f, "rt", newline="") as fp:
        for r in csv.DictReader(fp):
            i = ix[r["sample_id"]]
            key = (i, int(r["seed"]))
            assert key not in seen and key[1] in SEEDS and float(r["ground_truth"]) == y[i]
            seen.add(key)
            assert (
                abs(float(r["raw_target"]) - q0[i]) < 1e-12
                and abs(float(r["projected_target"]) - q1[i]) < 1e-12
            )
            assert abs(float(r["teacher_holistic_logit"]) - z[i]) < 1e-12
            assert r["teacher_source"] == ("direct" if sp == "dev" else "evidence replay")
            if key[1] == 41:
                assert np.array_equal(json.loads(r["teacher_local_logits"]), a[i])
                assert np.max(abs(np.array(json.loads(r["teacher_local_scaled"])) - expit(a[i] / t))) < 1e-12
                dif = expit(z[i]) - expit(max(a[i]) if ds == E else min(a[i]))
                assert abs(float(r["d"]) - (abs(dif) if ds == E else max(0, dif))) < 1e-12
    assert len(seen) == len(ids) * 3
    return ref


def refcheck(label, b, ref, scope="comparable"):
    if ref is None:
        return "NO_REFERENCE"
    mismatch = abs(b - ref) > 0.002
    status = (
        ("MISMATCH_GT_0.002" if mismatch else "PASS")
        if scope == "comparable"
        else ("DIFFERENT_TRACK_GT_0.002" if mismatch else "DIFFERENT_TRACK")
    )
    if scope != "comparable" or mismatch:
        msg = dict(label=label, computed=b, reference=ref, delta=b - ref, status=status)
        crosschecks.append(msg)
        print("FLAG", msg)
    return status


def audit_pair(
    ds, sp, typ, track, pair, y, p, r, refs, reference, base_ref, rule_ref, temperature, seed=None
):
    assert len(p) == len(r) == len(y)
    prob(p, r)
    b, c = risk(y, p), risk(y, r)
    flags = [
        refcheck(ds + " " + track + " " + pair + " " + side, v, x)
        for side, v, x in [("overall", b, base_ref), ("rule", c, rule_ref)]
    ]
    print(
        f"{ds} {sp} {typ} {track} {pair} seed={seed} N={len(y)} NaN_count=0 "
        f"Brier(overall)={b:.10f} ref={base_ref} Brier(rule)={c:.10f} ref={rule_ref} {reference} {flags} sources={refs}"
    )
    a = dict(
        benchmark=ds,
        split=sp,
        source_type=typ,
        track=track,
        comparison=pair,
        seed=seed,
        N=len(y),
        positive=int(y.sum()),
        NaN_count=0,
        temperature=temperature,
        Brier_overall=b,
        Brier_rule=c,
        Delta_Brier=c - b,
        AUROC_overall_pct=auc(y, p),
        AUROC_rule_pct=auc(y, r),
        Brier_overall_ref=base_ref,
        Brier_rule_ref=rule_ref,
        reference=reference,
        check_overall=flags[0],
        check_rule=flags[1],
        source_keys="|".join(refs),
    )
    assert not any(k.startswith("MISMATCH") for k in flags), a
    pairs.append(a)
    return a


def pct(mask):
    return float(100 * mask.sum() / len(mask))


def triage(base, y, p, r, t_left, t_right, violation=None, transferred=False):
    diff = (r - y) ** 2 - (p - y) ** 2
    modes = [("fixed_0.5", 0.5, 0.5), ("dev_shared", t_left, t_left), ("dev_per_method", t_left, t_right)]
    out = []
    for mode, tl, tr in modes:
        h, g = p >= tl, r >= tr
        same = h == g
        rescue = (~same) & (g == y)
        hurt = (~same) & (h == y)
        n = int((~same).sum())
        win = 100 * int(rescue.sum()) / n if n else None
        assert np.all(same.astype(int) + rescue + hurt == 1)
        assert abs(pct(same) + pct(rescue) + pct(hurt) - 100) < 1e-6
        out.append(
            dict(
                base,
                metric_type="binary",
                threshold_mode=mode,
                threshold_overall=tl,
                threshold_rule=tr,
                threshold_source=(
                    "fixed"
                    if mode == "fixed_0.5"
                    else "direct_dev_transferred_to_replay" if transferred else "dev_only"
                ),
                Agree=pct(same),
                Rules_Rescue_Overall=pct(rescue),
                Noisy_Rules_Hurt_Overall=pct(hurt),
                Agree_n=int(same.sum()),
                Rules_Rescue_Overall_n=int(rescue.sum()),
                Noisy_Rules_Hurt_Overall_n=int(hurt.sum()),
                Conflict_n=n,
                Rules_Win_Rate_On_Conflict=win,
            )
        )
    for delta in (0.10, 0.20):
        gap = np.abs(r - p)
        close_mask = gap < delta
        lower = (gap >= delta) & (diff < 0)
        higher = (gap >= delta) & (diff > 0)
        assert np.all(close_mask.astype(int) + lower + higher == 1)
        assert abs(pct(close_mask) + pct(lower) + pct(higher) - 100) < 1e-6
        bc, bl, bh = [float(diff[m].sum() / len(y)) for m in (close_mask, lower, higher)]
        assert bl <= 0 and bh >= 0
        close(bc + bl + bh, base["Delta_Brier"])
        d = dict(
            base,
            metric_type="continuous",
            delta=delta,
            Close_Agree=pct(close_mask),
            Rules_Lower_Error=pct(lower),
            Noisy_Rules_Raise_Error=pct(higher),
            Close_Agree_n=int(close_mask.sum()),
            Rules_Lower_Error_n=int(lower.sum()),
            Noisy_Rules_Raise_Error_n=int(higher.sum()),
            Brier_contribution_close=bc,
            Brier_contribution_lower=bl,
            Brier_contribution_raise=bh,
        )
        if violation is not None:
            # Strict > for logical violations, >= for continuous conflict.
            v = violation > delta
            d.update(
                Logical_Violation_Rate=pct(v),
                Logical_Violation_n=int(v.sum()),
                Logical_Violation_fraction=float(v.mean()),
            )
        out.append(d)
    rows.extend(out)
    return out


def teacher_case(ds, sp, x, gate_rows):
    parent = H if ds == Q else P if ds in (S, X) else ds
    ids, y, gold_key = gold[parent, sp]
    z, a, refs = x
    refs = refs + [gold_key]
    or_task = ds == E
    T = 3 if parent == P else 4
    alpha = 0.85 if parent == H else 0.75
    assert len(z) == len(a) == len(ids)
    assert all(len(v) > 0 for v in a)
    finite(z, np.concatenate(a))
    m = np.array([(max(v) if or_task else min(v)) for v in a])
    projected = np.array([project(h, v, or_task, alpha) for h, v in zip(z, a)])
    q0, g, q1 = expit(z / T), expit(m / T), expit(projected / T)
    prob(q0, g, q1)
    if not or_task:
        assert np.all(q1 <= q0 + 1e-13)
    replay = sp == "test" and parent in (H, E)
    track = "evidence_replay" if replay else ("retrospective_512" if sp == "test" else "direct_dev")
    if sp == "dev":
        key, b0, b1 = TEACH[ds]
        chk = one(d for d in gate_rows if d["task"] == key and d["method"] == "SAIP")
        close([risk(y, q0), risk(y, q1), np.mean((q1 - q0) ** 2)], [float(chk[k]) for k in ["R0", "R1", "D"]])
        reference = "Dev SAIP R0/R1, main.pdf Table 6 and gates.csv"
        if ds == S:
            assert (
                refcheck("PB 128/128 R1 vs supplied 0.1346 (belongs to 128/512)", risk(y, q1), 0.1346)
                == "MISMATCH_GT_0.002"
            )
    elif parent == P:
        ref = one(v for v in csvrows(D / "summary.csv") if v["term"] == "target")
        b0, b1 = float(ref["Raw"]), float(ref["Full"])
        close([risk(y, q0), risk(y, q1)], [b0, b1])
        target = csvrows(D / "targets.csv")
        for v, k in [(q0, "q_raw"), (q1, "q_full")]:
            close(v, [float(r[k]) for r in target])
        reference = "PB 512/512 retrospective target row, summary.csv"
    else:
        b0 = b1 = None
        reference = "Evidence replay only, no comparable paper risk"
    if ds != Q and (sp == "dev" or replay):
        refs.append(verify_export(ds, sp, ids, y, z, a, q0, q1))
    if ds == E and sp == "dev":
        f = R / "evade_reviewer_supplements/task4_fp32_dev_cache/replay.json"
        dr = read(f)["FP32"]["metrics"]
        refs.append(register("EVADE_FP32_ref", f, "FP32.metrics.Raw, Max, W75"))
        close([risk(y, p) for p in [q0, g, q1]], [dr[k]["brier"] for k in ["Raw", "Max", "W75"]])
    # Keep the descriptive T=1 scale separate from the Table 6 target scale.
    options = [
        ("q0_vs_g", q0, g, T, b0, dr["Max"]["brier"] if ds == E and sp == "dev" else None),
        ("q0_vs_q1", q0, q1, T, b0, b1),
        ("unscaled_overall_vs_g", expit(z), expit(m), 1, None, None),
    ]
    for pair, p, r, temp, ref0, ref1 in options:
        if sp == "dev":
            thresholds[ds, pair] = (tstar(y, p), tstar(y, r))
        names = reference
        if pair == "q0_vs_g":
            names = "R0 only; no paper g risk" if b0 is not None else "No paper g or replay R0 risk"
            if ds == E and sp == "dev":
                names = "R0 and cache FP32.Max (g)"
        if temp == 1:
            names = "Unscaled diagnostic, distinct from target risks"
        base = audit_pair(ds, sp, "teacher_cache", track, pair, y, p, r, refs, names, ref0, ref1, temp)
        violation = None if pair == "q0_vs_q1" else (np.abs(p - r) if or_task else p - r)
        triage(base, y, p, r, *thresholds[ds, pair], violation=violation, transferred=replay)
    return z


def rigid_target(ds, sp, x, terms):
    # This comparator tracks the actual Table 2 baseline's training target.
    ids, y, lab = gold[ds, sp]
    z, a, refs = x
    refs = refs + [lab]
    T = 3 if ds == P else 4
    if ds == H:
        if sp != "dev":
            return
        f = R / "hm_8row_seed42/teacher_cache/dev_seen/scores.jsonl"
        data = aligned(jsonl(f), ids, "image_id")
        assert np.array_equal([v["z_Y"] for v in data], z)
        v = np.array([[i["z_A"], i["z_P"]] for i in data])
        finite(v)
        r = expit(v / T).prod(axis=1)
        refs.append(register("HM_M03_atoms", f, "image_id,z_Y,z_A,z_P; distinct two-probe M03 cache"))
    elif ds == E:
        eps = np.finfo(float).eps
        ln_none = np.log1p(-np.clip(expit(a), eps, 1 - eps)).sum(1)
        r = expit((np.log(-np.expm1(ln_none)) - ln_none) / T)
    else:
        r = np.array([expit(v / T).prod() for v in a])
    p = expit(z / T)
    if sp == "dev":
        key = STUD[ds][1][0]
        tag = "Math" if ds == P else ds
        vals = [
            float(v["teacher"])
            for v in terms
            if v["task"] == tag and v["name"] in {key + "_" + str(s) for s in SEEDS}
        ]
        assert len(vals) == 3
        close(vals, [risk(y, r)] * 3)
        b0, b1 = TEACH[ds][1], vals[0]
        thresholds[ds, "rigid"] = (tstar(y, p), tstar(y, r))
        refs.append("terms")
        track = "rigid_target_dev"
    else:
        b0, b1 = (
            (float(one(s for s in csvrows(D / "summary.csv") if s["term"] == "target")["Raw"]), None)
            if ds == P
            else (None, None)
        )
        track = "rigid_target_retrospective" if ds == P else "rigid_target_replay"
    base = audit_pair(
        ds,
        sp,
        "teacher_cache",
        track,
        "q0_vs_rigid_target",
        y,
        p,
        r,
        refs,
        "R0 and terms.csv teacher" if sp == "dev" else "Supplemental only; no rigid test target reference",
        b0,
        b1,
        T,
    )
    triage(base, y, p, r, *thresholds[ds, "rigid"], transferred=sp == "test" and ds == E)


def student_suite(ds, frozen_test):
    ids, y, testref = gold[ds, "test"]
    _, dy, devref = gold[ds, "dev"]
    task, split = ("Math", "PB") if ds == P else (ds, "test")
    tests = {r["name"]: r for r in csvrows(U / "metrics.csv") if r["task"] == task and r["split"] == split}
    means = {r["method"]: r for r in csvrows(U / "summary.csv") if r["task"] == task and r["split"] == split}
    frozen_name = "Teacher512" if ds == P else "Teacher"
    if ds == P:
        test_z = frozen_test
        sources = ["PB512_overall"]
    else:
        a, sources, _ = visual_history(ds, "Teacher")
        test_z = a["test"]
    assert len(test_z) == len(ids)
    finite(test_z)
    f = expit(test_z)
    prob(f)
    br, au = risk(y, f), auc(y, f)
    b0, au0 = FROZEN[ds]
    close([br, au], [float(tests[frozen_name]["Brier"]), 100 * float(tests[frozen_name]["AUROC"])])
    assert f"{br:.4f}" == f"{b0:.4f}" and f"{au:.2f}" == f"{au0:.2f}"
    print(
        f"{ds} Table 2 Frozen (T=1) N={len(y)} NaN_count=0 Brier={br:.9f} ref={b0} AUROC={au:.6f} ref={au0} paths={sources}"
    )
    audits.append(
        dict(
            benchmark=ds,
            method="Frozen teacher",
            tag=frozen_name,
            N=len(y),
            NaN_count=0,
            Brier=br,
            Brier_ref=b0,
            AUROC_pct=au,
            AUROC_ref=au0,
            source_keys=sources + [testref],
            status="PASS",
        )
    )
    if ds != P:
        assert not np.array_equal(test_z, frozen_test)
        refcheck(
            ds + " replay overall T=1 versus Table 2 frozen T=1", risk(y, expit(frozen_test)), b0, "different"
        )
    refcheck(
        ds + " T-scaled test target versus Table 2 T=1 frozen (not comparable)",
        risk(y, expit(frozen_test / (3 if ds == P else 4))),
        b0,
        "different",
    )
    if ds == H:
        path = R / "hm_3epoch_3seed_testseen/blind/teacher"
        meta = read(path / "test_metrics.json")
        assert meta["with_rules"] and not meta["use_evidence"] and meta["split"] == "test_seen"
        data = aligned(jsonl(path / "test_predictions.jsonl"), ids, "image_id")
        assert all(v["label"] == b and not v["evidence_text"] for v, b in zip(data, y))
        zs = np.array([v["logit_fp32"] for v in data])
        finite(zs)
        close(risk(y, expit(zs)), meta["metrics"]["brier"])
        src = register(
            "HM_overall_only",
            [path / "test_predictions.jsonl", path / "test_metrics.json"],
            "image_id,label,logit_fp32 for OVERALL_PROMPT. No independent P branch.",
        )
        audits.append(
            dict(
                benchmark=ds,
                method="HM overall only",
                tag="OVERALL_PROMPT",
                N=len(y),
                NaN_count=0,
                Brier=risk(y, expit(zs / 4)),
                AUROC_pct=auc(y, expit(zs / 4)),
                status="NO_MATCHED_RULES",
                source_keys=[src, testref],
            )
        )
        refcheck("HM OVERALL_PROMPT T=1 versus Table 2 BASE_PROMPT", risk(y, expit(zs)), b0, "different")
    results = {}
    for role, (key, bref, aref) in zip(METHODS, STUD[ds]):
        by_seed = {}
        stats = []
        for seed in SEEDS:
            name = f"{key}_{seed}"
            a, sources, t = pb_student(name) if ds == P else visual_history(ds, name)
            assert a["test"].shape == y.shape and a["dev"].shape == dy.shape
            finite(a["dev"], a["test"])
            dp, p = expit(a["dev"]), expit(a["test"])
            prob(dp, p)
            close(t, tstar(dy, dp))
            logged = tests[name]
            assert int(logged["n"]) == len(y)
            b, u = risk(y, p), auc(y, p)
            close([b, u], [float(logged["Brier"]), 100 * float(logged["AUROC"])])
            pred = p >= t
            tp, tn = int((pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
            e = len(y) - tp - tn
            close(tp / (2 * tp + e) + tn / (2 * tn + e), float(logged["F1_dev"]))
            sources = sources + [testref, devref]
            results[role, seed] = (p, t, sources)
            by_seed[seed] = dict(
                Brier=b,
                AUROC_pct=u,
                Dev_tstar=t,
                source_keys=sources,
                stored_Brier=float(logged["Brier"]),
                stored_AUROC_pct=100 * float(logged["AUROC"]),
            )
            stats.append([b, u])
        b, u = np.mean(stats, axis=0).tolist()
        sb, su = np.std(stats, axis=0, ddof=1).tolist()
        v = means[key]
        close(
            [b, u, sb, su],
            [float(v["Brier"]), 100 * float(v["AUROC"]), float(v["Brier_SD"]), 100 * float(v["AUROC_SD"])],
        )
        flag = refcheck(ds + " " + role, b, bref)
        print(
            f"{ds} Table 2 {role} {key} N={len(y)} NaN_count=0 Brier={b:.8f}±{sb:.8f} ref={bref:.4f} AUROC={u:.6f}±{su:.6f} ref={aref:.2f} {flag}"
        )
        assert flag == "PASS" and f"{b:.4f}" == f"{bref:.4f}" and f"{u:.2f}" == f"{aref:.2f}"
        audits.append(
            dict(
                benchmark=ds,
                method=role,
                tag=key,
                N=len(y),
                NaN_count=0,
                Brier=b,
                Brier_SD=sb,
                Brier_ref=bref,
                AUROC_pct=u,
                AUROC_SD=su,
                AUROC_ref=aref,
                per_seed=by_seed,
                status=flag,
            )
        )
    for j, role in enumerate(METHODS[1:], start=1):
        rowsets = []
        for seed in SEEDS:
            p, tl, src1 = results["Raw KD", seed]
            r, tr, src2 = results[role, seed]
            refs = list(dict.fromkeys(src1 + src2))
            b0, b1 = [float(tests[STUD[ds][k][0] + "_" + str(seed)]["Brier"]) for k in [0, j]]
            base = audit_pair(
                ds,
                "test",
                "student_test",
                "main_table_2",
                ("Raw_KD_vs_Rigid" if j == 1 else "Raw_KD_vs_SafeProj"),
                y,
                p,
                r,
                refs,
                "metrics.csv per seed; Table 2 for mean",
                b0,
                b1,
                1,
                seed,
            )
            rowsets.append(triage(base, y, p, r, tl, tr))
        for triple in zip(*rowsets):
            first = triple[0]
            mean = dict(
                first,
                seed="mean",
                reference="Table 2, three-seed mean",
                Brier_overall_ref=STUD[ds][0][1],
                Brier_rule_ref=STUD[ds][j][1],
            )
            mean["source_keys"] = "|".join(
                dict.fromkeys(k for x in triple for k in x["source_keys"].split("|"))
            )
            for k, val in first.items():
                if k in {
                    "seed",
                    "N",
                    "positive",
                    "NaN_count",
                    "temperature",
                    "delta",
                    "Brier_overall_ref",
                    "Brier_rule_ref",
                }:
                    continue
                if not isinstance(val, (int, float)) and k != "Rules_Win_Rate_On_Conflict":
                    continue
                vals = [d[k] for d in triple]
                complete = all(v is not None for v in vals)
                mean[k] = float(np.mean(vals)) if complete else None
                mean[k + "_SD"] = float(np.std(vals, ddof=1)) if complete else None
            for side in ["overall", "rule"]:
                mean["check_" + side] = refcheck(
                    ds + " " + role + " " + side, mean["Brier_" + side], mean["Brier_" + side + "_ref"]
                )
                assert mean["check_" + side] == "PASS"
            if mean.get("threshold_mode") == "fixed_0.5":
                print(
                    f"{ds} {mean['comparison']} 3-seed N={len(y)} NaN_count=0 Table 2 Brier(overall)={mean['Brier_overall']:.8f} ref={mean['Brier_overall_ref']:.4f} Brier(rule)={mean['Brier_rule']:.8f} ref={mean['Brier_rule_ref']:.4f}"
                )
            rows.append(mean)


def check_partial():
    gaps = [
        dict(
            benchmark=H,
            split="test_seen",
            status="OVERALL_ONLY_DIRECT",
            N=1000,
            source="HM_overall_only",
            alternative="HM_evidence_replay",
            reason="No same-prompt FP32 atomic P found. Do not attach replay P to the direct verdict.",
        ),
        dict(
            benchmark=E,
            split="test",
            status="NO_DIRECT_25_PROBE_CACHE",
            N=2000,
            source="EVADE_Teacher",
            alternative="EVADE_evidence_replay",
            reason="The Table 2 single score uses another prompt. Replay contains evidence for the overall verdict and independent serial A-X prompts.",
        ),
        dict(
            benchmark=Q,
            split="test_seen",
            N=1000,
            status="NO_MATCHED_TEACHER_PAIR",
            reason="No allocation of student predictions as teacher scores.",
        ),
    ]
    for ds in [S, X]:
        f = M / (TEACH[ds][0].replace("/", "_") + "_test.csv.gz")
        ref = register(
            ds + "_incomplete", f, "raw_target, projected_target are Missing; student columns excluded"
        )
        pbids, y, _ = gold[P, "test"]
        label = dict(zip(pbids, y))
        seen = set()
        with gzip.open(f, "rt", newline="") as fp:
            for r in csv.DictReader(fp):
                sig = (r["sample_id"], int(r["seed"]))
                assert sig not in seen and sig[1] in SEEDS and label[sig[0]] == float(r["ground_truth"])
                assert r["raw_target"] == r["projected_target"] == "Missing"
                seen.add(sig)
        assert len(seen) == 10200
        gaps.append(
            dict(
                benchmark=ds,
                split="test",
                N=3400,
                status="NO_MATCHED_TEACHER_PAIR",
                source=ref,
                reason="All 10,200 repeated target pairs missing. No verified 128-budget holistic and local cache pair.",
            )
        )
    for gap in gaps:
        print("COVERAGE", gap)
    return gaps


def postcheck():
    binary = ["Agree", "Rules_Rescue_Overall", "Noisy_Rules_Hurt_Overall"]
    continuous = ["Close_Agree", "Rules_Lower_Error", "Noisy_Rules_Raise_Error"]
    keyed = set()
    parts = Counter()
    err = 0.0
    for d in rows:
        k = tuple(
            d.get(i)
            for i in ["benchmark", "split", "source_type", "comparison", "seed", "threshold_mode", "delta"]
        )
        assert k not in keyed, k
        keyed.add(k)
        parent = {S: P, X: P, Q: H}.get(d["benchmark"], d["benchmark"])
        assert d["N"] == (500 if d["split"] == "dev" else N[parent]) and d["NaN_count"] == 0
        if d["comparison"] == "q0_vs_q1" and d["split"] == "dev":
            for side in ["overall", "rule"]:
                assert f"{d['Brier_'+side]:.4f}" == f"{d['Brier_'+side+'_ref']:.4f}"
        assert all(math.isfinite(v) for v in d.values() if isinstance(v, float))
        assert set(d["source_keys"].split("|")) <= catalog.keys()
        cols = binary if d["metric_type"] == "binary" else continuous
        error = abs(sum(d[k] for k in cols) - 100.0)
        assert error < 1e-6
        err = max(error, err)
        for c in cols:
            close(d[c], 100 * d[c + "_n"] / d["N"])
        if cols == continuous:
            close(sum(d["Brier_contribution_" + k] for k in ["close", "lower", "raise"]), d["Delta_Brier"])
        elif d["seed"] != "mean":
            if d["Conflict_n"]:
                close(d["Rules_Win_Rate_On_Conflict"], 100 * d["Rules_Rescue_Overall_n"] / d["Conflict_n"])
            else:
                assert d["Rules_Win_Rate_On_Conflict"] is None
        parts[d["metric_type"]] += 1
    assert sum(r["method"] in METHODS for r in audits) == 9
    assert len(rows) == 280 and len(pairs) == 50 and parts == {"binary": 168, "continuous": 112}
    print(
        f'PASS binary partitions={parts["binary"]} continuous partitions={parts["continuous"]} max |sum-100|={err:.3g} <1e-6'
    )
    print(
        "PASS all continuous Brier contributions total to Brier(rule) minus Brier(overall), tolerance 1e-12"
    )
    print("PASS all selected inputs and probabilities finite, 3 benchmarks x 3 students x 3 seeds verified.")
    return dict(
        partitions=dict(parts),
        max_error_pct=err,
        student_methods=9,
        student_predictions=27,
        NaN_count=0,
        checks="All probabilities in [0,1], unique IDs and matching labels, SHA checks, both partitions and additive contributions passed.",
    )


def selected(ds, sp, pair, mode):
    seed = "mean" if pair.startswith("Raw_KD") else None
    return one(
        v
        for v in rows
        if v["seed"] == seed
        and v["benchmark"] == ds
        and v["split"] == sp
        and v["comparison"] == pair
        and v.get("threshold_mode", v.get("delta")) == mode
    )


def fmt(r, k, n=2):
    if r[k] is None:
        return "—"
    v = f"{r[k]:.{n}f}"
    if k + "_SD" in r:
        v += f' ± {r[k+"_SD"]:.{n}f}'
    return v


def table(header, body):
    return "\n".join(
        ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
        + ["| " + " | ".join(map(str, row)) + " |" for row in body]
    )


def report():
    keys = [
        (H, "dev"),
        (E, "dev"),
        (P, "dev"),
        (P, "test"),
        (Q, "dev"),
        (S, "dev"),
        (X, "dev"),
        (H, "test"),
        (E, "test"),
    ]

    def name(ds, sp):
        return ds + " " + ("test 回放" if sp == "test" and ds in [H, E] else sp)

    data = []
    for ds, sp in keys:
        a, b = [selected(ds, sp, "q0_vs_g", d) for d in [0.10, 0.20]]
        u, v = [selected(ds, sp, "unscaled_overall_vs_g", d) for d in [0.10, 0.20]]
        q = selected(ds, sp, "q0_vs_q1", 0.1)
        data.append(
            [
                name(ds, sp),
                a["N"],
                fmt(a, "Brier_overall", 4),
                fmt(a, "Brier_rule", 4),
                fmt(q, "Brier_rule", 4),
                *[fmt(j, "Logical_Violation_Rate") for j in (a, b, u, v)],
            ]
        )
    logical = table(
        ["教师与样本", "N", "R₀", "Brier(g)", "R₁", "目标 >.10", "目标 >.20", "T=1 >.10", "T=1 >.20"], data
    )
    data = []
    for a in audits:
        if a["method"] not in METHODS:
            continue
        data.append(
            [
                a["benchmark"] + " " + a["method"],
                a["tag"],
                a["N"],
                fmt(a, "Brier", 4),
                fmt(a, "Brier_ref", 4),
                fmt(a, "AUROC_pct") + " ± " + fmt(a, "AUROC_SD"),
                fmt(a, "AUROC_ref"),
            ]
        )
    student = table(["学生", "归档名", "N", "Brier ± SD", "表 2", "AUROC ± SD", "表 2"], data)
    bt = []
    for ds, sp in keys:
        bt.append(
            [
                name(ds, sp),
                *[
                    fmt(selected(ds, sp, "q0_vs_q1", "fixed_0.5"), k)
                    for k in [
                        "Agree",
                        "Rules_Rescue_Overall",
                        "Noisy_Rules_Hurt_Overall",
                        "Rules_Win_Rate_On_Conflict",
                    ]
                ],
                *[
                    fmt(selected(ds, sp, "q0_vs_q1", 0.1), k, 5)
                    for k in [
                        "Brier_contribution_lower",
                        "Brier_contribution_raise",
                        "Brier_contribution_close",
                        "Delta_Brier",
                    ]
                ],
            ]
        )
    proj = table(
        [
            "q₀ → q₁",
            "一致 %",
            "纠正 %",
            "新增错误 %",
            "分歧胜率 %",
            "降低贡献",
            "升高贡献",
            "接近贡献",
            "总 ΔBrier",
        ],
        bt,
    )
    tg = []
    for ds, sp, c in [(E, "dev", "q0_vs_g"), (E, "test", "q0_vs_g"), (E, "test", "Raw_KD_vs_Rigid")]:
        for mode, tag in [("fixed_0.5", "0.5"), ("dev_shared", "共用 t*"), ("dev_per_method", "各自 t*")]:
            d = selected(ds, sp, c, mode)
            tg.append(
                [
                    ("学生 test" if c.startswith("Raw") else ("教师 Dev" if sp == "dev" else "教师回放 test"))
                    + " · "
                    + tag,
                    fmt(d, "threshold_overall", 4),
                    fmt(d, "threshold_rule", 4),
                    *[
                        fmt(d, k)
                        for k in [
                            "Agree",
                            "Rules_Rescue_Overall",
                            "Noisy_Rules_Hurt_Overall",
                            "Rules_Win_Rate_On_Conflict",
                        ]
                    ],
                ]
            )
    tuned = table(["EVADE", "整体阈值", "规则阈值", "一致 %", "纠正 %", "新增错误 %", "分歧胜率 %"], tg)
    compact = []
    for ds, sp, c in [(d, s, "q0_vs_g") for d, s in keys] + [(d, "test", "Raw_KD_vs_Rigid") for d in STUD]:
        b = selected(ds, sp, c, "fixed_0.5")
        u = selected(ds, sp, c, 0.1)
        title = "学生 " + ds + " test" if c.startswith("Raw") else "教师 " + name(ds, sp)
        compact.append(
            [
                title,
                b["N"],
                *[
                    fmt(b, k)
                    for k in [
                        "Agree",
                        "Rules_Rescue_Overall",
                        "Noisy_Rules_Hurt_Overall",
                        "Rules_Win_Rate_On_Conflict",
                    ]
                ],
                *[fmt(u, k) for k in ["Close_Agree", "Rules_Lower_Error", "Noisy_Rules_Raise_Error"]],
            ]
        )
    final = table(["比较", "N", "一致", "纠正", "新增错误", "分歧胜率", "接近", "降误差", "升误差"], compact)

    costs = []
    for ds, sp, pair in [(d, s, "q0_vs_g") for d, s in keys] + [(d, "test", "Raw_KD_vs_Rigid") for d in STUD]:
        label = ("学生 " if pair.startswith("Raw") else "教师 ") + name(ds, sp)
        costs.append(
            [
                label,
                *[
                    fmt(selected(ds, sp, pair, delta), field, 5)
                    for delta in [0.1, 0.2]
                    for field in ["Brier_contribution_lower", "Brier_contribution_raise"]
                ],
                fmt(selected(ds, sp, pair, 0.1), "Delta_Brier", 5),
            ]
        )
    contrib = table(
        ["整体 → 规则", "降低 δ=.10", "升高 δ=.10", "降低 δ=.20", "升高 δ=.20", "总 ΔBrier"], costs
    )
    flags_table = table(
        ["对照", "实算", "对照值", "实算减对照", "标记"],
        [
            [v["label"], f"{v['computed']:.6f}", f"{v['reference']:.4f}", f"{v['delta']:+.6f}", v["status"]]
            for v in crosschecks
        ],
    )
    export = ROOT / "motivation_experiments/results"
    doc = f"""# Figure 1 逐样本冲突审计

**适用范围**　跨基准教师比较建议使用前三行的开发集。三组无证据教师开发集、PB 512/512 回溯测试和九组 Table 2 学生均核验通过。HM 与 EVADE 测试只找到带证据的完整教师配对，图中需标注回放。三种子学生行来自测试集，不能直接解释为教师规则的因果效果。

## 1　教师分数与逻辑违规率

本地 main.pdf 的开发集风险表标题为 Table 6。未在该版本定位到请求所称 Table 15。按模型、预算和风险值逐行核对，并以 Round 10 的 gates.csv 复核未舍入风险。**PB 128/128 的 R₁ 为 0.2470**，与给定的 0.1346 相差 0.1124，超过 0.002。后者精确对应 PB 128/512，两行分别保留。HM Qwen3.5 的盲投影使风险上升，实际门控会回退到 q₀。

{logical}

风险均按目标温度计算。最后四列为百分数，前两列使用蒸馏目标温度，后两列使用历史动机图的未缩温概率。HM 用整体减 P，EVADE 用整体与最大规则的绝对差，PB 用整体减最弱步骤，逻辑违规均严格大于 δ。g 取 P、max 或 min。HM 的必要条件和 PB 的最弱步骤只给出上界，因此有分类分歧也可能没有单向逻辑违规。

- 视觉 T=4，数学 T=3。q₀ 与原子概率均为 sigmoid(z/T)。q₁ 是无门控投影，整体权重 1−α，每个激活规则权重 α。HM α=0.85，EVADE 和 PB α=0.75。EVADE 至少纳入最大见证。用两种独立的加权解法和存档目标交叉验证。
- PB 的开发集为 PRM800K 500 条、197 题、6,350 步。测试是 ProcessBench 3,400 条、2,842 题、25,697 步。PB 512/512 测试的整体来自原盲评，局部为事后补齐的 275 个分片。所有分片通过 SHA-256 及样本与步骤索引检查。其 q₀、q₁ 风险使用同一批测试目标核验。
- HM 与 EVADE 历史测试回放使用学生证据。HM 两路均有证据，EVADE 整体使用证据、规则逐条独立打分。按对应回放 logits 重算 q₁，未套用历史 EVADE α=0.85 的 q_star。两份回放均不具备无证据测试的可比性。HM 单独的无证据整体文件缺少同模板 P。EVADE 直接评分模板与 25 探针模板也不同，不跨文件拼接。
- HM Qwen3.5 测试未定位同协议成对教师缓存。PB 128/128 与 128/512 的历史测试导出各有 10,200 行，两个教师目标字段全为 Missing。均不以其他预算或学生分数代替。
- Table 2 的 Frozen teacher 是 T=1 的独立参考。HM、EVADE、PB 的 Brier 分别复现为 0.3042、0.2781、0.1050。其与其他协议或温度的差值超过 0.002 时，JSON 的 crosschecks 中单独标记。未公布的 g 风险没有可比锚点，保留空值。

## 2　Table 2 学生测试复核

{student}

种子 41、42、43 逐一配对，先算每个种子的结果，再算均值和样本 SD，ddof=1。AUROC 为百分数。视觉历史 NPZ 同原始逐 ID 分数逐项比较，PB 按冻结输入顺序读取 float32 logits。各项均对照 metrics.csv、summary.csv 和论文展示精度。HM 选 10 步预热的 Raw10 与 SAIP10。PB 的门控学生是 P21，未使用 S4 或连续门控预测。

## 3　盲投影的纠正与代价

二值阈值为 0.5。连续分组取 δ=0.10。每一项贡献为该组的 Brier 损失差总和除以全部 N。降低、升高和接近三项相加还原总差。表内独立舍入。

{proj}

### 规则分歧对 Brier 的贡献

下表的教师比较为 q₀ → g，学生比较为 Raw KD → Rigid AND/OR。两档 δ 下分别列出降误差与升误差样本的贡献。总差也包含接近组的贡献，详见 CSV 的 Brier_contribution_close。所有分组都用全体样本数 N 作分母。

{contrib}

## 4　EVADE 的开发集阈值

开发集 352/500 为正，测试集 1,456/2,000 为正。按归档的宏 F1 选最优阈值，并列取最小值。共用 t* 只在开发集整体分数上选取，两边共用。各自 t* 分别在两套开发集分数上选取。测试标签从未参与选阈值。回放没有匹配的开发集，迁移直接评分开发集阈值只供敏感性分析。教师开发集上的 t* 属于同集描述。

{tuned}

## 5　风险差异与协议边界

{flags_table}

MISMATCH 表示用户提供的参照与同预算复算结果冲突。DIFFERENT_TRACK 表示温度、提示或证据输入存在差异，仅用来防止误用。所有同协议的论文锚点均在论文精度下复现。

## 6　来源和复算

- 原论文为 {ROOT/'main.pdf'}，开发集风险为 {R/'round10_review_response/gates.csv'}。主表映射和阈值见 {U/'vision_full.csv'}、{U/'freeze.csv'} 和 {V/'freeze.csv'}。
- HM 单规则开发缓存为 {R/'hm_singlep_opcd/cache/dev_seen/scores.jsonl'}，EVADE 为 {R/'evade_reviewer_supplements/task4_fp32_dev_cache'}。HM Qwen3.5 取 {R/'hm_cross_model_lora/Qwen35'} 下 dev0–7。历史视觉测试回放见 {ROOT/'diagnostics/paper_test_conflicts'}。按样本和种子交叉核对 {export}。
- PRM800K 缓存为 {C} 下的 pilot 和 new。PB 测试取 {D/'targets.csv'}、同目录 frozen.npz 和 shards，另以 {U/'PB512'} 核对整体 logits。
- conflict_summary.json 的 sources 列明完整绝对路径、字段和哈希。CSV 和 JSON 中的 source_keys 使用竖线连接，对应 sources 的键。学生 seed=mean 行为三种子均值，带 _SD 的列为样本标准差。无分歧时条件胜率为空。百分数以全部样本为分母，仅分歧胜率以分歧样本为分母。得分相同按 AUROC 半分处理。
- q0_vs_g 比较逻辑代表值，q0_vs_q1 比较盲投影。另列 q0_vs_rigid_target，在开发集复核实际刚性训练目标，测试集回放或事后计算仅供诊断。M03 用独立双属性缓存的 A×P，其整体 logits 已与 HM 单规则开发集逐行比对。NoisyOR 先合并未缩温概率再缩放 logit，ProductAND 将缩温后的各步概率相乘。学生 Raw_KD_vs_Rigid 使用真实对应模型，Raw_KD_vs_SafeProj 作为对照。
- 二值分组使用 ≥t。连续分组把绝对差 <δ 归为接近，其余按平方误差是否降低划分。两个 δ 均为 0.10 和 0.20。所有三分组总和误差小于 1e−6 个百分点。Brier 贡献加总误差小于 1e−12。数值字段留空表示不适用、无参考值或分母为零。
- 复核命令为 CUDA_VISIBLE_DEVICES="" python -B {O/'compute_conflict_stats.py'} --check 。脚本只读取已有导出。首次生成使用独占创建，复核按字节比较，不覆盖已有文件。

## Figure 1 紧凑表

教师比较 q₀ 与 g。学生比较 Raw KD 与 Rigid AND/OR。N 后的前四列使用 t=0.5，后三列使用 δ=0.10。单位为 %，学生显示均值 ± SD。两行回放应单列。

{final}
"""
    return doc, final


def main():
    if sys.argv[1:] not in ([], ["--check"]):
        raise SystemExit("Usage: compute_conflict_stats.py [--check]")
    print('CPU-only, CUDA_VISIBLE_DEVICES=""')
    pdf = paper()
    idx, data = load_gold()
    cache = pb_dev_logits(idx)
    gates = csvrows(R / "round10_review_response/gates.csv")
    terms = csvrows(U / "terms.csv")
    register("terms", U / "terms.csv", "teacher Dev Brier by method")
    for ds in TEACH:
        x = cache[ds] if ds in cache else vision_teacher(ds, "dev")
        teacher_case(ds, "dev", x, gates)
        if ds in STUD:
            rigid_target(ds, "dev", x, terms)
            test_x = pb_test_logits(data) if ds == P else vision_teacher(ds, "test")
            z = teacher_case(ds, "test", test_x, gates)
            rigid_target(ds, "test", test_x, terms)
            student_suite(ds, z)
    print("Validated", len(rows), "metric records before output.")
    gaps = check_partial()
    checks = postcheck()
    register(
        "source_implementations",
        [
            ROOT / "training/saip_risk.py",
            ROOT / "training/hm_saip_opcd/metrics.py",
            U / "vision_full.csv",
            U / "history.py",
            U / "extra_history.py",
            U / "analysis8.py",
            V / "targets.py",
            D / "base.py",
            ROOT / "motivation_experiments/scripts/run_motivation_analysis.py",
            R / "paper_final_polish/part3_case_studies/cases.json",
        ],
        "Projection and F1 conventions, archive mappings, teacher and test replay provenance",
    )
    files = sorted(set(f for s in catalog.values() for f in s["files"]))
    with ThreadPoolExecutor(6) as pool:
        hashes = dict(zip(files, pool.map(hashed, map(Path, files))))
    for key, source in catalog.items():
        source["sha256"] = [hashes[f] for f in source["files"]]
        for f in source["files"]:
            print("SOURCE", key, f, source["fields"])
    print("PASS", len(files), "unique source files. All absolute paths checked.")
    doc, final = report()
    assert doc.endswith(final + "\n")
    payload = dict(
        paper=pdf,
        coverage_gaps=gaps,
        checks=checks,
        conventions=dict(
            device="CPU",
            seeds=list(SEEDS),
            sd_ddof=1,
            thresholds=["fixed_0.5", "dev_shared", "dev_per_method"],
            dev_objective="macro F1, lowest threshold on ties",
            deltas=[0.1, 0.2],
            units="AUROC, partitions, conditional win rate and logical violation rate are percentages. Logical_Violation_fraction is in [0,1]. Brier contributions divide by all N.",
            conflict="Binary threshold >= t. Continuous conflicts use >= delta. Logical violations use > delta.",
            student="Metrics paired per seed, then mean and sample standard deviation. Undefined ratios are null.",
            g="P for HM, maximum for EVADE, minimum for PB. Actual rigid training target recorded separately.",
            projection="Blind unnormalized active-set projection of logits before sigmoid(z/T). alpha=.85 HM, .75 EVADE and PB.",
            flag_tolerance=0.002,
        ),
        sources=catalog,
        score_audit=audits,
        comparisons=pairs,
        crosschecks=crosschecks,
        rows=rows,
    )
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=list(dict.fromkeys(k for d in rows for k in d)), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    outputs = {
        "REPORT.md": doc.encode(),
        "conflict_summary.csv": buf.getvalue().encode(),
        "conflict_summary.json": (
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode(),
    }
    checking = "--check" in sys.argv or any((O / f).exists() or (O / f).is_symlink() for f in outputs)
    if not checking:
        for f, blob in outputs.items():
            with (O / f).open("xb") as stream:
                stream.write(blob)
    for f, blob in outputs.items():
        path = O / f
        assert path.is_file() and not path.is_symlink() and path.read_bytes() == blob, (
            "Missing or different output. Existing files left intact.",
            str(path),
        )
        print("VERIFIED" if checking else "CREATED", path, len(blob), "bytes")
    assert (
        len(csvrows(O / "conflict_summary.csv"))
        == len(read(O / "conflict_summary.json")["rows"])
        == len(rows)
    )
    rendered = (O / "REPORT.md").read_text(encoding="utf-8").rstrip().rsplit("\n\n", 1)[-1]
    assert rendered == final
    print(rendered)


if __name__ == "__main__":
    main()

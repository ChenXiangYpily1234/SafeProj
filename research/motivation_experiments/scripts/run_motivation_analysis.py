from bootstrap_analysis import *
import pandas as pd, json, pickle, sys
from pathlib import Path
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from multiprocessing import Pool

sys.path.insert(0, "training")
import saip_risk as core

np.seterr(invalid="ignore", divide="ignore")
O = Path("motivation_experiments")
R = O / "results"
B = Path("results/round8_unified_maintable")
db = pickle.load(open(O / "audit/cache.pkl", "rb"))


def run(task):
    math = "/" in task
    ev = not math and task != "HM"
    family = task in ["InternVL3", "Qwen25VL"]
    out = {}
    cases = []
    gate = None

    def add(file, **kw):
        r = dict(task=task, split=sp, **kw)
        out.setdefault(file, []).append(r)
        return r

    for sp in ["dev", "test", "train"]:
        if (task, sp) not in db:
            continue
        ids, g, y, x, pred, kw = db[task, sp]
        N = len(y)
        allmask = np.ones(N, bool)
        nan = np.full(N, np.nan)
        W = weights(y, g, math)
        L = (
            np.array([len(v) - 1 for v in x])
            if x is not None
            else np.array(kw.get("steps", nan))
        )
        ds = (
            ("ProcessBench" if sp == "test" else "PRM800K")
            if math
            else ("EVADE" if ev else "HM")
        )
        frame = pd.DataFrame(
            dict(
                task=task,
                dataset=ds,
                split=sp,
                sample_id=ids,
                problem_id=g,
                ground_truth=y,
                num_steps=L if math else nan,
                num_rules=L if not math else nan,
                teacher_model=(
                    task if family else ("Qwen3-8B" if math else "Qwen3-VL-8B")
                ),
                student_model=(
                    task if family else ("Qwen3-4B" if math else "Qwen3-VL-2B")
                ),
                holistic_budget=(
                    task.replace("legacy", "").split("/")[0] if math else None
                ),
                local_budget=task.split("/")[1] if math else None,
                **kw
            )
        )
        masks = {"all": allmask}
        if math:
            masks.update(short=L <= 5, medium=(L > 5) & (L <= 10), long=L > 10)
            if sp == "test":
                domains = np.array([i.split(":")[0] for i in ids])
                masks.update({k: domains == k for k in set(domains)})
        q = u = d = p = nan
        if x is not None:
            z = np.array([v[0] for v in x])
            p = expit(z)
            local = expit([(max if ev else min)(v[1:]) for v in x])
            d = abs(p - local) if ev else np.maximum(p - local, 0)
            T = 3 if math else 4
            q = expit(z / T)
            full = (
                np.load(B / (task + "_dev.npz"))["SAIP"]
                if family
                else core.features("PRM" if math else task, x)[0]["SAIP"]
            )
            u = full - q
            conf = np.maximum(p, 1 - p)
            frame["teacher_source"] = (
                "evidence replay"
                if sp == "test"
                else ("normalized probes" if family else "direct")
            )
            frame["teacher_holistic_logit"] = z
            frame["teacher_holistic_probability"] = p
            frame["local"] = local
            frame["d"] = d
            for k, fn in [
                ("logits", lambda b: b),
                ("probabilities", expit),
                ("scaled", lambda b: expit(b / T)),
            ]:
                frame["teacher_local_" + k] = [
                    json.dumps(fn(np.asarray(v[1:])).tolist()) for v in x
                ]
            frame["d_up"] = np.maximum(local - p, 0) if ev else 0
            frame["d_down"] = np.maximum(p - local, 0)
            for label, m in {**masks, "positive": y == 1, "negative": y == 0}.items():
                if not m.any():
                    continue
                r = add(
                    "teacher_conflict_distribution",
                    group=label,
                    n=m.sum(),
                    labels=np.isfinite(y[m]).sum(),
                )
                a = d[m]
                w = W[:, m]
                stats(
                    r,
                    w,
                    mean=a,
                    correction=abs(u[m]),
                    down=p[m] > local[m],
                    up=(p[m] < local[m]) & ev,
                    **{
                        "gt" + str(t): a > t
                        for t in [0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
                    }
                )
                order = a.argsort()
                v = a[order]
                quant = []
                for j in range(0, len(w), 256):
                    cc = w[j : j + 256, order].cumsum(1, dtype=np.int32)
                    quant.append(
                        [
                            v[(cc < cc[:, -1:] * h).sum(1).clip(max=len(v) - 1)]
                            for h in [0.5, 0.75, 0.9, 0.95]
                        ]
                    )
                for k, b in zip(
                    ["median", "p75", "p90", "p95"], np.concatenate(quant, 1)
                ):
                    ci(r, k, b)
            if sp == "dev" and pred:
                a, b = (W @ np.c_[(y - q) * u, u * u]).T
                zz = np.where(b > 0, a / b, 0)
                sel = np.where(zz <= 0.25, 0, np.where(zz >= 0.75, 1, 0.5))
                gate = sel[0]
                gr = add(
                    "gate_stability",
                    n=N,
                    groups=len(set(g)),
                    A=a[0] / N,
                    D=b[0] / N,
                    gate=gate,
                    mean_z=zz[1:].mean(),
                    distance=min(abs(zz[0] - 0.25), abs(zz[0] - 0.75)),
                    **{
                        k: (sel[1:] == t).mean()
                        for k, t in zip(["raw", "half", "full"], [0, 0.5, 1])
                    }
                )
                ci(gr, "z", zz)
            masks.update(
                conflict=d > 0,
                consistent=d == 0,
                high=conf >= 0.9,
                low=conf < 0.9,
                high_wrong=(conf >= 0.9) & ((p >= 0.5) != y),
                low_wrong=(conf < 0.9) & ((p >= 0.5) != y),
                holistic_only=((p >= 0.5) == y) & ((local >= 0.5) != y),
                local_only=((p >= 0.5) != y) & ((local >= 0.5) == y),
            )
        if gate is None:
            gate = np.nan
        methods = dict(raw=0, full=1, half=0.5, gated=gate)
        for k, m in methods.items():
            frame["projected_target" if k == "full" else k + "_target"] = q + m * u
        frames = []
        for seed in ([41, 42, 43] if pred else [None]):
            f = frame.copy()
            f["seed"] = seed
            for k, m in methods.items():
                pr, th, path = pred.get((m, seed), (nan, None, None))
                f[k + "_student_probability"] = pr
                f[k + "_threshold"] = th
                f[k + "_checkpoint"] = path
            f["gain"] = (f.raw_student_probability - y) ** 2 - (
                f.full_student_probability - y
            ) ** 2
            frames.append(f)
        f = pd.concat(frames)
        f.to_csv(
            R / (task.replace("/", "_") + "_" + sp + ".csv.gz"),
            index=False,
            na_rep="Missing",
            compression={"method": "gzip", "compresslevel": 1},
        )
        if not pred:
            continue

        def comp(m, s):
            a = q + m * u
            v = pred[m, s][0]
            return np.c_[
                (a - y) ** 2, (v - a) ** 2, 2 * (a - y) * (v - a), (v - y) ** 2
            ]

        risks = {}
        for m in [0, 0.25, 0.5, 0.75, 1]:
            seeds = [s for j, s in pred if j == m]
            r = add(
                "strength",
                rho=m,
                seeds=len(seeds),
                target=np.mean((q + m * u - y) ** 2),
            )
            if not seeds:
                continue
            ps = [pred[m, s][0] for s in seeds]
            loss = np.array([(v - y) ** 2 for v in ps])
            r.update(
                student=loss.mean(),
                sd=loss.mean(1).std(ddof=1) if len(seeds) > 1 else None,
                auc=np.mean([roc_auc_score(y, v) for v in ps]),
                ece=np.mean(
                    [
                        abs(
                            np.bincount(
                                np.minimum((v * 15).astype(int), 14), weights=v - y
                            )
                        ).sum()
                        / N
                        for v in ps
                    ]
                ),
            )
            risks[m] = r["student"]
        if sp == "test":
            gr.update(
                test=risks[gate],
                regret=risks[gate] - min(risks[j] for j in [0, 0.5, 1]),
            )
        for alt in (0, 1):
            a = np.mean(
                [
                    (pred[0.5, s][0] - y) ** 2 - (pred[alt, s][0] - y) ** 2
                    for s in [41, 42, 43]
                ],
                0,
            )
            r = add("half_comparison", baseline=alt, n=N)
            stats(r, W, delta=a)
        for k, m in methods.items():
            aa = np.array([comp(m, s) for s in [41, 42, 43]])
            bb = np.array([comp(0, s) for s in [41, 42, 43]])
            if x is not None:
                assert np.max(abs(aa[:, :, :3].sum(2) - aa[:, :, 3])) < 1e-12
            for label, mask in masks.items():
                if not mask.any():
                    continue
                for i, seed in enumerate([41, 42, 43, "mean"]):
                    a, b = [(v[i] if i < 3 else v.mean(0))[mask] for v in (aa, bb)]
                    delta = (a - b).mean(0)
                    r = add(
                        "residual_decomposition",
                        group=label,
                        method=k,
                        rho=m,
                        seed=seed,
                        n=len(a),
                        reversal=(
                            bool(delta[0] < 0 and delta[1] < 0 and delta[3] > 0)
                            if x is not None
                            else None
                        ),
                    )
                    for j, name in enumerate(
                        ["target", "imitation", "cross", "student"]
                    ):
                        r[name] = a[:, j].mean()
                        r["delta_" + name] = delta[j]
                        if i == 3 and label == "all" and np.isfinite(delta[j]):
                            v = W @ (a - b)[:, j] / W.sum(1)
                            ci(r, "delta_" + name, v)
                            if m and j == 3:
                                r["p"] = min(
                                    1,
                                    2
                                    * (1 + min((v[1:] <= 0).sum(), (v[1:] >= 0).sum()))
                                    / 10001,
                                )
            if k == "raw":
                continue
            for seed in [41, 42, 43]:
                v, t, _ = pred[0, seed]
                b, h, _ = pred[m, seed]
                ok = (v >= t) == y
                ok2 = (b >= h) == y
                gain = (v - y) ** 2 - (b - y) ** 2
                for label, mask in masks.items():
                    if not mask.any():
                        continue
                    a = gain[mask]
                    i, j = ok[mask], ok2[mask]
                    r = add(
                        "correction_benefit",
                        method=k,
                        seed=seed,
                        group=label,
                        n=len(a),
                        improved=sum(a > 0),
                        degraded=sum(a < 0),
                        same=sum(a == 0),
                        fraction=(a > 0).mean(),
                        gain=a.mean(),
                        median=np.median(a),
                        harm=-a[a < 0].mean() if min(a) < 0 else None,
                        benefit=a[a > 0].mean() if max(a) > 0 else None,
                        fixed=sum(~i & j),
                        introduced=sum(i & ~j),
                        both_right=sum(i & j),
                        both_wrong=sum(~i & ~j),
                    )
                    if label == "all":
                        stats(
                            r,
                            W,
                            gain=gain,
                            fixed_rate=~ok & ok2,
                            introduced_rate=ok & ~ok2,
                        )
        if x is None:
            continue
        if sp == "test":
            a = frames[1]
            ok = lambda k: (a[k + "_student_probability"] >= a[k + "_threshold"]) == y
            i, j, h = map(ok, ["raw", "full", "half"])
            for cat, mask in dict(
                fixed=~i & j,
                introduced=i & ~j,
                half_only=~i & ~j & h,
                flat=(d > 0) & (abs(a.gain) < 0.005),
            ).items():
                b = a[mask]
                if len(b):
                    cases.append(
                        dict(
                            category=cat,
                            eligible=len(b),
                            **json.loads(
                                b.iloc[
                                    (b.gain - b.gain.median()).abs().argmin()
                                ].to_json(double_precision=15)
                            )
                        )
                    )
            for row in json.loads(
                f[f.sample_id.isin(["30571", "28716", "2006805"])].to_json(
                    orient="records", double_precision=15
                )
            ):
                cases.append(dict(category="requested", **row))
        probs = {
            k: np.array([pred[m, s][0] for s in (41, 42, 43)])
            for k, m in methods.items()
        }
        err = {k: ((v - y) ** 2).mean(0) for k, v in probs.items()}
        ys = dict(raw=err["raw"], teacher=(p - y) ** 2, gain=err["raw"] - err["full"])
        results = assoc(
            W, d, list(ys.values()), np.c_[conf, y, L] if math else np.c_[conf, y]
        )
        for name, (v, b) in zip(ys, results):
            r = add(
                "association",
                outcome=name,
                n=N,
                p=min(1, 2 * (1 + min((v[1:] <= 0).sum(), (v[1:] >= 0).sum())) / 10001),
            )
            ci(r, "spearman", v)
            ci(r, "adjusted_slope", b)
        for scheme, bins in [
            ("fixed", np.searchsorted([0, 0.05, 0.1, 0.2, 0.4, 1], d)),
            ("quantile", pd.qcut(d, 6, labels=False, duplicates="drop")),
        ]:
            for index in range(6 if scheme == "fixed" else int(max(bins)) + 1):
                mask = bins == index
                t = y[mask]
                w = W[:, mask]
                if len(t):
                    a = ys["gain"][mask]
                    r = add("paired_gain", scheme=scheme, bin=index, n=len(t))
                    stats(r, w, gain=a)
                for k, v in dict(teacher=p[None, :], **probs).items():
                    r = add(
                        "conflict_severity_vs_error",
                        scheme=scheme,
                        bin=index,
                        method=k,
                        n=len(t),
                        positive=sum(t),
                        negative=len(t) - sum(t),
                    )
                    if not len(t):
                        continue
                    v = v[:, mask]
                    th = (
                        [0.5]
                        if k == "teacher"
                        else [pred[methods[k], s][1] for s in (41, 42, 43)]
                    )
                    wrong = (v >= np.array(th)[:, None]) != t
                    stats(
                        r,
                        w,
                        brier=((v - t) ** 2).mean(0),
                        accuracy=1 - wrong.mean(0),
                        mae=abs(v - t).mean(0),
                        severity=d[mask],
                    )
                    for val, key in [(0, "fpr"), (1, "fnr")]:
                        if (t == val).any():
                            stats(
                                r, w[:, t == val], **{key: wrong[:, t == val].mean(0)}
                            )
                    if len(set(t)) == 2:
                        ci(r, "auc", np.mean([auc(w, t, b) for b in v], 0))
        print(task, sp, flush=True)
    return out, cases


if __name__ == "__main__":
    with Pool(8) as pool:
        res = pool.map(run, sorted(set(t for t, s in db)))
    for key in set(k for o, c in res for k in o):
        df = pd.DataFrame([r for o, c in res for r in o.get(key, [])])
        if "p" in df:
            v = df.p.dropna().sort_values()
            df["holm"] = (v * np.arange(len(v), 0, -1)).cummax().clip(upper=1)
        df.to_csv(R / (key + ".csv"), index=False, na_rep="Missing")
    json.dump(
        [r for o, c in res for r in c], open(R / "case_studies.json", "w"), indent=2
    )

"""Offline EVADE Dev replay. All scores come from the frozen 500-image audit."""
import csv
import json
import math
from hashlib import sha256

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from check_hybrid import OUT
from pc_objectives import strict_or
from protocol import RULE_IDS, dataset
from replay import metrics

SOURCE = OUT / "dev_500" / "scores.jsonl"
OUTPUT = OUT / "dev_cpu_replay"
BETAS = (.5, 1, 2, 4, 5.6667, 8)
ALPHAS = (.25, .5, .75, .9)
SEED = 42


def write_csv(name, rows):
    with (OUTPUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(name, contents):
    (OUTPUT / name).write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")


def scores():
    raw = SOURCE.read_bytes()
    records = [json.loads(line) for line in raw.splitlines()]
    manifest, splits = dataset()
    rows = splits["dev_seen"]
    indexed = {r["id"]: r for r in records}
    assert len(records) == len(indexed) == len(rows) == 500
    assert set(indexed) == {row["id"] for row in rows}
    margins = np.array([indexed[r["id"]]["logits"] for r in rows], dtype=float)
    labels = np.array([[r["label"], *[rule in r["all_in_one_options"] for rule in RULE_IDS]] for r in rows], dtype=int)
    assert margins.shape == (500, 4, 25) and np.isfinite(margins).all()
    assert np.array_equal(labels[:, 0], labels[:, 1:].max(-1))
    return rows, margins, labels, sha256(raw).hexdigest(), manifest["splits"]["dev_seen"]["sha256"]


def pooled_fit(margins, labels):
    x = margins.reshape(-1)
    y = np.broadcast_to(labels[:, None, :], margins.shape).reshape(-1)
    def objective(params):
        slope, bias = params
        z = slope * x + bias
        residual = expit(z) - y
        loss = (np.logaddexp(0, z) - y * z).mean()
        return loss, np.array([(residual * x).mean(), residual.mean()])
    opt = minimize(objective, [1., 0.], method="L-BFGS-B", jac=True, bounds=[(1e-6, None), (None, None)],
                   options=dict(ftol=1e-13, gtol=1e-9))
    if not opt.success or not np.isfinite(opt.x).all():
        raise ValueError(f"Calibrator fit failed: {opt.message}")
    return opt.x.tolist()


def oof(margins, labels, ids):
    rules, overall = np.empty_like(margins), np.empty_like(margins)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds, seen = [], []
    for i, (train, holdout) in enumerate(splitter.split(margins, labels[:, 0]), 1):
        assert not np.intersect1d(train, holdout).size
        rule_a, rule_b = pooled_fit(margins[train, :, 1:], labels[train, 1:])
        overall_a, overall_b = pooled_fit(margins[train, :, :1], labels[train, :1])
        rules[holdout] = margins[holdout]
        rules[holdout, :, 1:] = rule_a * margins[holdout, :, 1:] + rule_b
        overall[holdout] = rules[holdout]
        overall[holdout, :, 0] = overall_a * margins[holdout, :, 0] + overall_b
        seen.extend(holdout.tolist())
        folds.append(dict(fold=i, train_images=len(train), holdout_images=len(holdout), rule_slope=rule_a,
                          rule_temperature=1/rule_a, rule_bias=rule_b, overall_slope=overall_a,
                          overall_bias=overall_b, holdout_ids=[ids[j] for j in holdout]))
    assert sorted(seen) == list(range(len(ids)))
    return rules, overall, folds


def project(z, beta):
    q = expit(z)
    r = np.array([strict_or(row, beta)[0] for row in z.reshape(-1, 25)]).reshape(z.shape)
    lower = q[..., 0] < q[..., 1:].max(-1)
    upper = q[..., 0] > q[..., 1:].sum(-1)
    if not np.all(r[..., 1:].max(-1) <= r[..., 0] + 1e-12) or not np.all(
            r[..., 0] <= r[..., 1:].sum(-1) + 1e-12):
        raise ValueError("Infeasible strict OR output")
    assert not np.any(lower & upper)
    np.testing.assert_allclose(q[~(lower | upper)], r[~(lower | upper)], atol=1e-12, rtol=0)
    return r[..., 0], lower, upper


def replay(variant, z, labels):
    q = expit(z)
    y = labels[:, 0]
    p, rules = q[..., 0], q[..., 1:]
    mx, mz = rules.max(-1), z[..., 1:].max(-1)
    candidates = {"Raw overall": p, "Max Rule": mx,
                  "Noisy-OR": -np.expm1(-np.logaddexp(0, z[..., 1:]).sum(-1))}
    for alpha in ALPHAS:
        candidates[f"Probability mixing α={alpha:g}"] = (1-alpha)*p + alpha*mx
        candidates[f"Logit mixing α={alpha:g}"] = expit((1-alpha)*z[..., 0] + alpha*mz)
        candidates[f"Original Max-OR α={alpha:g}"] = expit(z[..., 0] - alpha*np.maximum(z[..., 0]-mz, 0))
    diagnostic = []
    for beta in BETAS:
        r, lower, upper = project(z, beta)
        candidates[f"Strict OR β={beta:g}"] = r
        delta, conflict = np.abs(r-p), lower | upper
        diagnostic.append(dict(variant=variant, beta=beta, lower_rate=float(lower.mean()),
                               upper_rate=float(upper.mean()), total_rate=float(conflict.mean()),
                               sum_ge_one_rate=float((rules.sum(-1) >= 1).mean()), shift_p50=float(np.median(delta)),
                               shift_p90=float(np.quantile(delta, .9)),
                               triggered_shift_p50=float(np.median(delta[conflict])) if conflict.any() else 0.,
                               upper_shift_p50=float(np.median(delta[upper])) if upper.any() else 0.,
                               weak_repair=bool(conflict.mean() < .05 or not conflict.any()
                                                or np.median(delta[conflict]) < .05)))
    baseline = metrics(y, mx.mean(-1))
    results = [dict(variant=variant, method=name, **metrics(y, value.mean(-1))) for name, value in candidates.items()]
    for row in results:
        row["delta_auroc_vs_max"] = row["auroc"] - baseline["auroc"]
        row["delta_recall5_vs_max"] = row["recall_at_5pct_fpr"] - baseline["recall_at_5pct_fpr"]
        row["delta_recall10_vs_max"] = row["recall_at_10pct_fpr"] - baseline["recall_at_10pct_fpr"]
    return results, diagnostic


def tail(raw, variants, labels):
    raw_tail = raw[labels[:, 0] == 0, :, 0].reshape(-1)
    n = math.ceil(.1 * raw_tail.size)
    cutoff = np.sort(raw_tail)[-n]
    above = raw_tail > cutoff
    ties = raw_tail == cutoff
    weight = above.astype(float) + ties * ((n-above.sum())/ties.sum())
    assert abs(weight.sum()-n) < 1e-12
    rows = []
    for name, logits in variants.items():
        z = logits[labels[:, 0] == 0].reshape(-1, 25)
        q = expit(z)
        p, mx, total = q[:, 0], q[:, 1:].max(-1), q[:, 1:].sum(-1)
        r, lower, upper = project(z, 4.)
        w = lambda value: float(np.average(value, weights=weight))
        delta = np.abs(r-p)
        upper_w = weight * upper
        rows.append(dict(variant=name, negative_rollouts=raw_tail.size, selected_weight=n, cutoff_raw_z=float(cutoff),
                         count_at_cutoff=int(ties.sum()), raw_qy_mean=w(expit(raw_tail)), qy_mean=w(p),
                         rule_max_mean=w(mx), rule_sum_mean=w(total), sum_ge_one_rate=w(total >= 1),
                         lower_rate=w(lower), upper_rate=w(upper), already_feasible_rate=w(~(lower | upper)),
                         shift_abs_mean=w(delta), projected_qy_mean=w(r),
                         upper_triggered_shift_abs_mean=float(np.average(delta, weights=upper_w))
                         if upper_w.sum() else None,
                         qy_minus_max_mean=w(p-mx)))
    return rows


def paired_bootstrap(raw, full, y):
    cases = []
    for name, z in (("raw", raw), ("oof_both", full)):
        q = expit(z)
        p, mx, mz = q[..., 0], q[..., 1:].max(-1), z[..., 1:].max(-1)
        base = mx.mean(-1)
        if name == "raw":
            candidates = {"Probability mixing α=0.5": .5*p+.5*mx,
                          "Probability mixing α=0.9": .1*p+.9*mx,
                          "Logit mixing α=0.9": expit(.1*z[..., 0]+.9*mz),
                          "Original Max-OR α=0.9": expit(z[..., 0]-.9*np.maximum(z[..., 0]-mz, 0))}
        else:
            candidates = {"Probability mixing α=0.5": .5*p+.5*mx,
                          "Strict OR β=2": project(z, 2.)[0]}
        cases.extend((name, method, probs.mean(-1), base) for method, probs in candidates.items())
    rng = np.random.default_rng(SEED)
    by_class = [np.flatnonzero(y == value) for value in (0, 1)]
    indices = np.concatenate([rng.choice(ix, (2000, ix.size), replace=True) for ix in by_class], axis=1)

    def ranking(labels, probabilities):
        fpr, tpr, _ = roc_curve(labels, probabilities, drop_intermediate=False)
        return np.r_[roc_auc_score(labels, probabilities), np.interp([.05, .1], fpr, tpr)]

    rows = []
    for variant, method, candidate, baseline in cases:
        estimates = ranking(y, candidate) - ranking(y, baseline)
        diffs = np.array([ranking(y[ix], candidate[ix])-ranking(y[ix], baseline[ix]) for ix in indices])
        lo, hi = np.quantile(diffs, [.025, .975], axis=0)
        for j, metric in enumerate(("AUROC", "Recall@5% FPR", "Recall@10% FPR")):
            rows.append(dict(variant=variant, method=method, baseline="Max Rule", metric=metric,
                             delta=estimates[j], ci_low=lo[j], ci_high=hi[j], replicates=len(indices)))
    return rows


def main():
    OUTPUT.mkdir(exist_ok=True)
    rows, raw, labels, digest, manifest_digest = scores()
    rules, full, folds = oof(raw, labels, [r["id"] for r in rows])
    neg = labels[:, 0] == 0
    noise = []
    for i, name in enumerate(RULE_IDS, 1):
        item = {"rule": name, "positive_dev_images": int(labels[:, i].sum())}
        for variant, logits in (("raw", raw), ("oof_rule", rules)):
            vals = expit(logits[neg, :, i])
            item.update({variant+"_negative_mean":float(vals.mean()),variant+"_negative_p90":float(np.quantile(vals,.9))})
        noise.append(item)
    variants = dict(raw=raw, oof_rules_raw_overall=rules, oof_rules_oof_overall=full)
    result, diag = [], []
    for name, z in variants.items():
        table, repairs = replay(name, z, labels)
        result.extend(table)
        diag.extend(repairs)
    write_csv("replay_summary.csv", result)
    write_csv("projection_diagnostics.csv", diag)
    write_csv("rule_background.csv", noise)
    write_csv("negative_tail.csv", tail(raw, variants, labels))
    write_csv("calibration_folds.csv", [{k:v for k,v in row.items() if k != "holdout_ids"} for row in folds])
    write_json("calibration_manifest.json", dict(source_sha256=digest, dev_sha256=manifest_digest, seed=SEED,
               images=len(rows), negative_images=int(neg.sum()), rollouts=4, folds=folds,
               calibrator="positive-slope pooled Platt across rules, with separate overall Platt sensitivity",
               alignment="one fold per image, shared across all rollouts and labels", mixture_alpha=list(ALPHAS),
               metric_unit="average rollout probabilities per image",
               negative_tail_cutoff="top ceil(10%); equal fractional allocation among ties"))
    with (OUTPUT / "oof_scores.jsonl").open("w") as f:
        for i, row in enumerate(rows):
            f.write(json.dumps(dict(id=row["id"], logits=full[i].tolist())) + "\n")
    write_csv("paired_bootstrap.csv", paired_bootstrap(raw, full, labels[:, 0]))
    print(f"Dev {len(rows)} images, {int(neg.sum())} negatives, {len(result)} replay comparisons.")


if __name__ == "__main__":
    main()

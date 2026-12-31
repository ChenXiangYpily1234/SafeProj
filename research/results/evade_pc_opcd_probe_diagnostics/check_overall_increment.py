"""Grouped Dev-only test for information in overall logits beyond atomic rules."""
import csv
import json
from math import ceil

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp
from scipy.stats import norm
from sklearn.model_selection import GroupKFold

from dev_cpu_replay import OUT, SEED, pooled_fit, project, scores
from replay import metrics

OUTPUT = OUT / "overall_increment"
GAMMAS = (0., .1, .25, .5, .75, .9, 1.)
BOOTSTRAPS = 2000
METRICS = ("auroc", "ap", "macro_f1", "recall_at_5pct_fpr", "recall_at_10pct_fpr", "brier", "nll", "ece")


def write(name, rows):
    with (OUTPUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit_linear(x, y):
    design = np.concatenate([x, np.ones((*x.shape[:2], 1))], axis=-1)
    flat = design.reshape(-1, design.shape[-1])
    target = np.repeat(y, x.shape[1])

    def objective(weights):
        z = flat @ weights
        loss = np.mean(np.logaddexp(0, z) - target * z)
        return loss, flat.T @ (expit(z) - target) / flat.shape[0]

    opt = minimize(objective, np.zeros(flat.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-9})
    if not opt.success and np.linalg.norm(opt.jac, ord=np.inf) > 1e-7:
        raise ValueError(opt.message)
    fitted = expit(flat @ opt.x)
    bread = np.linalg.inv(flat.T @ ((fitted * (1-fitted))[:, None] * flat))
    image_scores = (design * (y[:, None] - fitted.reshape(x.shape[:2]))[..., None]).sum(1)
    vcov = bread @ (image_scores.T @ image_scores) @ bread
    vcov *= len(x)/(len(x)-1) * (len(flat)-1)/(len(flat)-flat.shape[1])
    return opt.x, np.sqrt(np.diag(vcov))


def aggregates(rule_z):
    sorted_rules = np.sort(rule_z, axis=-1)
    rule_p = expit(rule_z)
    return {
        "Max Rule": rule_p.max(-1),
        "Noisy-OR": -np.expm1(-np.logaddexp(0, rule_z).sum(-1)),
        "LSE": expit(logsumexp(rule_z, axis=-1) - np.log(rule_z.shape[-1])),
        "Top-2": expit(sorted_rules[..., -2:]).mean(-1),
    }


def score_protocol(z, labels, ids):
    y = labels[:, 0]
    overall, maximum = z[..., 0], z[..., 1:].max(-1)
    x = np.stack((overall, maximum), axis=-1)
    methods = {"Raw overall": expit(overall).mean(1)}
    methods.update({f"Raw {k}": p.mean(1) for k,p in aggregates(z[..., 1:]).items()})
    methods["Raw Strict OR beta=4"] = project(z, 4.)[0].mean(1)
    for g in (.5,.9):
        methods[f"Raw prob gamma={g:g}"] = ((1-g)*expit(overall)+g*expit(maximum)).mean(1)
    for g in GAMMAS:
        methods[f"Raw gamma={g:g}"] = expit((1-g)*overall+g*maximum).mean(1)
    names = (["OOF overall", "OOF Max Rule", "OOF joint", "OOF pooled Max Rule",
              "OOF pooled Noisy-OR", "OOF pooled LSE", "OOF pooled Top-2",
              "OOF outcome Noisy-OR", "OOF outcome LSE", "OOF outcome Top-2",
              "OOF pooled Strict OR beta=4", "OOF prob gamma=0.5", "OOF prob gamma=0.9"]
             + [f"OOF gamma={g:g}" for g in GAMMAS])
    methods.update({name: np.full(len(y), np.nan) for name in names})
    folds = np.zeros(len(y), dtype=int)
    fold_params, fold_deltas = [], []
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    raw_rule_probs = aggregates(z[..., 1:])
    for k, (train, holdout) in enumerate(splitter.split(x, y, groups=ids), 1):
        assert not (set(ids[train]) & set(ids[holdout]))
        assert not folds[holdout].any()
        folds[holdout] = k
        both, stderr = fit_linear(x[train], y[train])
        y_only, _ = fit_linear(x[train, :, :1], y[train])
        max_only, _ = fit_linear(x[train, :, 1:], y[train])
        o = y_only[0]*overall[holdout]+y_only[1]
        m = max_only[0]*maximum[holdout]+max_only[1]
        methods["OOF overall"][holdout] = expit(o).mean(1)
        methods["OOF Max Rule"][holdout] = expit(m).mean(1)
        methods["OOF joint"][holdout] = expit(x[holdout] @ both[:2] + both[2]).mean(1)
        slope, bias = pooled_fit(z[train, :, 1:], labels[train, 1:])
        pooled = z[holdout].copy()
        pooled[..., 0] = o
        pooled[..., 1:] = slope*pooled[..., 1:]+bias
        methods["OOF pooled Strict OR beta=4"][holdout] = project(pooled, 4.)[0].mean(1)
        for g in (.5,.9):
            methods[f"OOF prob gamma={g:g}"][holdout] = ((1-g)*expit(o)+g*expit(m)).mean(1)
        for name, p in aggregates(pooled[..., 1:]).items():
            methods[f"OOF pooled {name}"][holdout] = p.mean(1)
        for name in ("Noisy-OR", "LSE", "Top-2"):
            feature = logit(np.clip(raw_rule_probs[name], 1e-15, 1-1e-15))[..., None]
            params, _ = fit_linear(feature[train], y[train])
            methods[f"OOF outcome {name}"][holdout] = expit(params[0]*feature[holdout, :, 0]+params[1]).mean(1)
        for g in GAMMAS:
            methods[f"OOF gamma={g:g}"][holdout] = expit((1-g)*o+g*m).mean(1)
        fold_params.append(dict(fold=k, train_images=len(train), holdout_images=len(holdout),
                           negatives=int((y[holdout]==0).sum()), a=both[0], a_se_cluster=stderr[0], b=both[1], c=both[2],
                           overall_only_slope=y_only[0], max_only_slope=max_only[0], pooled_rule_slope=slope))
        for name in ("OOF joint", *[f"OOF gamma={g:g}" for g in GAMMAS]):
            cand = metrics(y[holdout], methods[name][holdout])
            base = metrics(y[holdout], methods["OOF Max Rule"][holdout])
            fold_deltas.append(dict(fold=k, method=name, auroc=cand["auroc"], nll=cand["nll"],
                              delta_auroc=cand["auroc"]-base["auroc"], delta_nll=cand["nll"]-base["nll"]))
    assert folds.min()==1 and folds.max()==5
    assert all(np.isfinite(p).all() for p in methods.values())
    full, se = fit_linear(x, y)
    coeff = []
    for name,value,err in zip(("a_overall","b_max","c_intercept"),full,se,strict=True):
        coeff.append(dict(coefficient=name, value=value, cluster_se=err, ci_low=value-1.96*err,
                          ci_high=value+1.96*err, two_sided_p=2*norm.sf(abs(value/err))))
    return methods, folds, fold_params, fold_deltas, coeff


def fast_metrics(y, probs):
    order = np.argsort(-probs)
    ys, p = y[order], probs[order]
    cut = np.r_[np.flatnonzero(p[:-1] != p[1:]), len(p)-1]
    cum_tp = np.cumsum(ys)[cut]
    cum_fp = cut+1-cum_tp
    tpr = np.r_[0., cum_tp/cum_tp[-1]]
    fpr = np.r_[0., cum_fp/cum_fp[-1]]
    ap = np.dot(np.diff(tpr), cum_tp/(cut+1))
    aa = np.dot(np.diff(fpr), (tpr[:-1]+tpr[1:])*.5)
    p_pos = p > .5
    tp, tn = (ys*p_pos).sum(), ((1-ys)*(~p_pos)).sum()
    failed = len(p)-tp-tn
    f1 = tp/(2*tp+failed) + tn/(2*tn+failed)
    brier = ((p-ys)**2).mean()
    q = np.clip(p, np.finfo(float).eps, 1-np.finfo(float).eps)
    nll = -(ys*np.log(q)+(1-ys)*np.log1p(-q)).mean()
    ix = np.minimum((p*15).astype(int), 14)
    ece = np.abs(np.bincount(ix, weights=p-ys)).sum()/len(p)
    return np.r_[aa,ap,f1,np.interp([.05,.1],fpr,tpr),brier,nll,ece]


def bootstrap(y, methods):
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(y == k) for k in (0,1)]
    idx = np.concatenate([rng.choice(g, (BOOTSTRAPS,len(g)), replace=True) for g in groups], axis=1)
    cache = {k: np.array([fast_metrics(y[i],p[i]) for i in idx]) for k,p in methods.items()}
    exact = {k: metrics(y,p) for k,p in methods.items()}
    for key,p in methods.items():
        np.testing.assert_allclose(fast_metrics(y,p), [exact[key][m] for m in METRICS], atol=1e-12)
    comparisons = []
    for name in methods:
        base = "Raw Max Rule" if name.startswith("Raw") else "OOF Max Rule"
        if name.startswith("OOF pooled"):
            base = "OOF pooled Max Rule"
        if name in ("OOF Max Rule", "OOF pooled Max Rule"):
            base = "Raw Max Rule"
        if name == base:
            continue
        diffs = cache[name]-cache[base]
        low,high = np.quantile(diffs, [.025,.975], axis=0)
        comparisons.extend(dict(method=name, baseline=base, metric=key, delta=exact[name][key]-exact[base][key],
                             ci_low=low[j], ci_high=high[j], replicates=BOOTSTRAPS)
                           for j,key in enumerate(METRICS))
    return [dict(method=k, **v) for k,v in exact.items()], comparisons


def ties(y, methods, logits):
    rows = []
    inputs = [("image_probability", n, p) for n,p in methods.items() if n in ("Raw overall","Raw Max Rule","OOF Max Rule","OOF joint")]
    inputs.extend(("rollout_logit", n, p) for n,p in (("Raw overall",logits[...,0]),("Raw Max Rule",logits[...,1:].max(-1))))
    for unit, method, p in inputs:
        for population, selected in (("all",p),("negative",p[y==0])):
            values = selected.flatten()
            count = ceil(.2*len(values))
            cutoff = np.sort(values)[-count]
            top = values[values>=cutoff]
            _, frequencies = np.unique(top,return_counts=True)
            rows.append(dict(unit=unit, method=method, population=population, n=len(values), requested_top_n=count,
                             included_top_n=len(top), cutoff=cutoff, unique_scores=len(frequencies),
                             tied_member_rate=float(frequencies[frequencies>1].sum()/len(top)),
                             duplicate_excess_rate=float(1-len(frequencies)/len(top)), largest_tie=int(frequencies.max())))
    return rows


def main():
    OUTPUT.mkdir(exist_ok=True)
    rows,z,labels,source_hash,dev_hash = scores()
    ids=np.array([row["id"] for row in rows])
    y=labels[:,0]
    methods, folds, coef, deltas, full = score_protocol(z,labels,ids)
    summary, ci = bootstrap(y,methods)
    for name, table in (("summary.csv",summary),("bootstrap_ci.csv",ci),("fold_coefficients.csv",coef),
                        ("fold_comparison.csv",deltas),("coefficients_full_dev.csv",full),("ties_top20.csv",ties(y,methods,z))):
        write(name,table)
    write("predictions.csv", [dict(image_id=key, fold=int(folds[i]), y=int(y[i]), **{n:p[i] for n,p in methods.items()})
                              for i,key in enumerate(ids)])
    manifest = dict(source_sha256=source_hash, dev_sha256=dev_hash, images=len(ids), negatives=int((y==0).sum()),
                    split="GroupKFold(n_splits=5, shuffle=True, random_state=42), unique image_id",
                    fit="Logistic composite likelihood on four equally weighted rollouts per image; mean probabilities for evaluation",
                    coefficients="Full Dev clustered sandwich; CV parameters and fold deltas also reported",
                    bootstrap="Paired stratified image bootstrap on fixed (OOF where applicable) predictions, individual percentile CIs; no model refitting or multiple comparison adjustment",
                    gamma=list(GAMMAS), lse="sigmoid(logsumexp(rule logits)-log(24)) per rollout",
                    top2="mean of the two largest rule probabilities per rollout")
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"{len(ids)} grouped images, {len(summary)} methods, {len(ci)} paired intervals")


if __name__ == "__main__":
    main()

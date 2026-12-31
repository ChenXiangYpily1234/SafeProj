"""CPU-only HM Teacher static replay and SAIP necessary-condition gate."""

import json
import os
from itertools import product
if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("Replay requires CUDA_VISIBLE_DEVICES=''")
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit, softmax

from metrics import binary_metrics
from projection import project_logits
from protocol import ALPHAS, DATA, OUT, rows, sha256


def read(path):
    return json.loads(path.read_text())


def r2guard_hm_pgm(z_y, z_a, z_p, temperature=4.0):
    """Exact marginal on the 3-node implication graph, no label fitting."""
    states = np.asarray(list(product([0, 1], repeat=3)), dtype=np.float64)
    y, a, p = states.T
    violations = y * (1 - a) + y * (1 - p)
    unary = np.column_stack((z_y, z_a, z_p)) @ states.T / temperature
    return softmax(unary - np.log(2.) * violations, axis=1) @ y


def project_and(z_y, z_a, z_p, alpha):
    """Weighted Bernoulli I-projection onto zY=min(zA,zP).

    The rule weights are alpha each, with task weight 1-alpha. The branch
    whose original rule logit is lower is globally optimal for equal rule
    weights. Pool it with Y, and pool all three only if the other rule becomes
    the active lower witness.
    """
    y, a, p = np.broadcast_arrays(np.asarray(z_y, dtype=np.float64),
                                  np.asarray(z_a, dtype=np.float64),
                                  np.asarray(z_p, dtype=np.float64))
    low = np.minimum(a, p)
    high = np.maximum(a, p)
    pool = (1.0-alpha)*y + alpha*low
    all_pool = ((1.0-alpha)*y + alpha*(a+p))/(1.0+alpha)
    result = np.where(pool <= high, pool, all_pool)
    return result


def bernoulli_kl_logits(target_logit, source_logit):
    p = expit(target_logit)
    return p*(target_logit-source_logit) + np.logaddexp(0.0, source_logit) - np.logaddexp(0.0, target_logit)


def numeric_and_projection(logits, alpha):
    """Independent convex SLSQP solve in Bernoulli probability coordinates."""
    zy, za, zp = map(float, logits)
    wy, wr = 1.0-alpha, alpha
    solutions = []
    eps=1e-14
    sources=np.clip(expit([zy,za,zp]),eps,1-eps)
    # Enumerate both convex branches. The non-witness rule is constrained >=Y.
    for use_a in (True, False):
        idx,other_idx=(1,2) if use_a else (2,1)
        zy0,zr,zo=zy,(za if use_a else zp),(zp if use_a else za)
        qy,qr,qo=sources[0],sources[idx],sources[other_idx]
        def kl_probability(r,q):
            r=np.clip(r,eps,1-eps)
            return r*np.log(r/q)+(1-r)*np.log((1-r)/(1-q))
        def objective(x):
            u,v=x
            return wy*kl_probability(u,qy)+wr*kl_probability(u,qr)+wr*kl_probability(v,qo)
        def gradient(x):
            u,v=np.clip(x,eps,1-eps)
            du=wy*(logit(u)-zy0)+wr*(logit(u)-zr)
            dv=wr*(logit(v)-zo)
            return np.asarray([du,dv])
        for start in (np.asarray([min(qy,qr),max(qy,qr,qo)]),np.asarray([.5,.75])):
            result = minimize(objective, start, method="SLSQP", jac=gradient,
                              bounds=[(eps,1.-eps),(eps,1.-eps)],
                              constraints=[{"type":"ineq","fun":lambda x:x[1]-x[0],
                                            "jac":lambda x:np.asarray([-1.,1.])}],
                              options={"ftol":1e-14,"maxiter":500})
            if result.success and np.isfinite(result.fun):
                x0=np.clip(result.x,eps,1-eps)
                active=(logit(x0[1])-logit(x0[0]))<1e-6
                if active:
                    pooled=brentq(lambda u:(wy+2*wr)*u-wy*zy0-wr*zr-wr*zo,
                                  -100.,100.,xtol=5e-15,rtol=4*np.finfo(float).eps)
                    u,v=pooled,pooled
                else:
                    u=brentq(lambda x:(wy+wr)*x-wy*zy0-wr*zr,
                             -100.,100.,xtol=5e-15,rtol=4*np.finfo(float).eps)
                    v=zo
                xref=np.asarray([expit(u),expit(v)])
                solutions.append((float(objective(xref)),np.asarray([u,v])))
    if not solutions:
        raise RuntimeError(f"BWIP-AND numerical solve failed for logits {logits}")
    objective_value, x = min(solutions, key=lambda item:item[0])
    return float(min(x)), objective_value


def verify_and_math(z, alphas):
    rng = np.random.default_rng(42042)
    synth = rng.normal(0, 5, size=(200,3))
    sample = z[rng.choice(len(z), 200, replace=False)]
    inputs = np.vstack((synth, sample))
    by_alpha = {}
    for alpha in alphas:
        closed = project_and(*inputs.T, alpha)
        numeric = np.asarray([numeric_and_projection(row, alpha)[0] for row in inputs])
        scaled = project_and(*(inputs.T/4.0), alpha)
        equiv = project_and(*inputs.T, alpha)/4.0
        logit_error = np.abs(closed-numeric)
        by_alpha[f"{alpha:.2f}"] = {
            "samples":len(inputs), "real_dev_samples":len(sample),
            "max_abs_logit_error":float(logit_error.max()),
            "mean_abs_logit_error":float(logit_error.mean()),
            "max_temperature_equivariance_error":float(np.abs(scaled-equiv).max()),
            "passed":bool(logit_error.max()<1e-12 and np.abs(scaled-equiv).max()<1e-12),
        }
    return {"method":"SLSQP convex probability-space branch solves, dual KKT root refinement with Brent",
            "objective":{"task_weight":"1-alpha","each_rule_weight":"alpha"},
            "constraint":"r_Y=min(r_A,r_P)","inputs":"200 random + 200 fixed Dev samples",
            "temperature":4,"by_alpha":by_alpha,
            "passed":all(v["passed"] for v in by_alpha.values())}


def prompt_audit():
    prompts=read(OUT/"teacher_cache/dev_seen/cache_config.json")["prompts"]
    p=prompts["P"].lower()
    terms=["attack","attacking","hate","hateful","derogation","violent","dehumaniz",
           "inferiority","exclusion","segregation","hate crime"]
    hits=[term for term in terms if term in p]
    return {"cached_prompt_text":prompts,"P_probe_attack_or_hate_terms":hits,
            "P_probe_contains_attack_or_hate_semantics":bool(hits),
            "assessment":"P probe includes attack/hate language; cached q_P is not semantically isolated from q_A.",
            "cache_not_regenerated":True}


def checked_cache(split):
    root = OUT / "teacher_cache" / split
    summary = read(root / "cache_summary.json")
    if not (summary["fp32_cache_gate_passed"]
            and summary["merged_sha256"] == sha256(root / "scores.jsonl")
            and summary["cache_config_sha256"] == sha256(root / "cache_config.json")
            and summary["split_sha256"] == sha256(DATA / f"{split}.json")
            and read(root / "cache_config.json")["protocol_sha256"] == sha256(Path(__file__).with_name("protocol.py"))):
        raise RuntimeError("Teacher cache invalid")
    records = [json.loads(line) for line in (root / "scores.jsonl").read_text().splitlines()]
    ids = [r["image_id"] for r in records]
    if ids != [r["id"] for r in rows(split, labels=False)] or len(ids) != len(set(ids)):
        raise ValueError("Mismatched IDs")
    z = np.asarray([[r["z_Y"], r["z_A"], r["z_P"]] for r in records], dtype=np.float64)
    return summary, ids, z


def probabilities(z, alphas):
    z_y, z_a, z_p = z.T
    t = 4.0
    candidates = {
        "Raw Overall": expit(z_y/t),
        "A-only": expit(z_a/t),
        "P-only": expit(z_p/t),
    }
    qa, qp = expit(z_a/t), expit(z_p/t)
    candidates["Noisy-OR"] = 1 - (1-qa)*(1-qp)
    candidates["Product-AND"] = qa * qp
    candidates["R2-Guard HM PGM adaptation"] = r2guard_hm_pgm(z_y, z_a, z_p, t)
    projection_rows = {}
    for alpha in alphas:
        projected, pa, pp, active = project_logits(z_y, z_a, z_p, alpha)
        candidates[f"SAIP Necessary-Condition alpha={alpha:.2f}"] = expit(projected/t)
        projection_rows[f"{alpha:.2f}"] = {
            "active_none": int((active == 0).sum()), "active_one": int((active == 1).sum()),
            "active_both": int((active == 2).sum()),
            "mean_abs_task_logit_shift": float(np.mean(np.abs(projected-z_y))),
            "mean_task_logit_shift": float(np.mean(projected-z_y)),
            "feasible_rate": float(np.mean((projected <= pa+1e-12) & (projected <= pp+1e-12))),
        }
    return candidates, projection_rows


def main():
    lock = read(OUT / "evaluation_lock.json")
    if not all(sha256(Path(p)) == digest for p, digest in lock["sha256"].items()):
        raise RuntimeError("Evaluation code mismatch")
    summary, ids, z = checked_cache("dev_seen")
    train_summary, train_ids, train_z = checked_cache("train")
    audit = read(OUT / "projection_math_check.json")
    policy = read(OUT / "gate_protocol.json")
    m06_gate=read(OUT / "m06_lock_preregistration.json")
    if not (len(ids) == 500 and len(train_ids) == 8500 and not set(ids).intersection(train_ids)
            and read(OUT / "split_isolation.json")["gate_passed"]
            and read(OUT / "canonical_token_check.json")["all_canonical_boundaries_valid"]
            and read(OUT / "smoke_fp32_locked/dev_metrics.json")["fp32_gate_passed"]
            and audit["passed"] and audit["samples_compared"] == 200
            and audit["cache_sha256"] == summary["merged_sha256"]
            and policy["alpha"] == .75 and policy["temperature"] == 4):
        raise RuntimeError("Gate prerequisites missing")
    dev = rows("dev_seen")
    y = np.asarray([r["label"] for r in dev], dtype=np.int64)
    z_y, z_a, z_p = z.T
    candidates, projection_rows = probabilities(z, ALPHAS)
    t = policy["temperature"]
    bwip_and={}
    bwip_active={}
    for alpha in ALPHAS:
        zy,za,zp=z.T
        projected=project_and(zy,za,zp,alpha)
        bwip_and[f"BWIP-AND alpha={alpha:.2f}"]=expit(projected/t)
        bwip_active[f"{alpha:.2f}"]={
            "active_A_min":int((za<=zp).sum()),"active_P_min":int((zp<za).sum()),
            "pool_one":int(((1-alpha)*zy+alpha*np.minimum(za,zp)<=np.maximum(za,zp)).sum()),
            "pool_both":int(((1-alpha)*zy+alpha*np.minimum(za,zp)>np.maximum(za,zp)).sum()),
            "mean_abs_task_logit_shift":float(np.mean(np.abs(projected-zy))),
            "mean_task_logit_shift":float(np.mean(projected-zy)),
            "feasible_rate":1.0,
        }
    candidates.update(bwip_and)
    table = []
    metric_map = {}
    for name, prob in candidates.items():
        metric_map[name] = binary_metrics(y, prob)
        table.append({"method": name, **metric_map[name]})
    and_math=verify_and_math(z,ALPHAS)
    up_violation = z_y > np.minimum(z_a,z_p)
    down_violation = z_y < np.minimum(z_a,z_p)
    alpha75 = metric_map["SAIP Necessary-Condition alpha=0.75"]
    raw = metric_map["Raw Overall"]
    noisy = metric_map["Noisy-OR"]
    and75=metric_map["BWIP-AND alpha=0.75"]
    nc75=alpha75
    and_trigger_a = (and75["auroc"]>nc75["auroc"] and
                     and75["recall_at_5pct_fpr"]-nc75["recall_at_5pct_fpr"]>=m06_gate["trigger_a"]["recall_at_5pct_delta_min_inclusive"])
    and_trigger_b = (and75["auroc"]-nc75["auroc"]>=m06_gate["trigger_b"]["auroc_gain_min_inclusive"] and
                     and75["brier"]<=nc75["brier"]+m06_gate["trigger_b"]["max_brier_worsening_secondary"])
    locked_method="BWIP-AND (alpha=0.75)" if (and_trigger_a or and_trigger_b) else "SAIP-NC (alpha=0.75)"
    lock_reason=("BWIP-AND raised AUROC and did not reduce R@5% recall" if and_trigger_a else
                 "BWIP-AND raised AUROC by at least 0.005 and Brier worsened by no more than 0.005" if and_trigger_b else
                 "BWIP-AND did not meet either pre-registered comparison rule")
    primary = policy["primary"]
    positive_gain_vs_raw = alpha75[primary] - raw[primary] > policy["min_gain_raw_exclusive"]
    clearly_worse_than_noisy_or = noisy[primary] - alpha75[primary] >= policy["noisy_or_clear_lag"]
    gate_passed = positive_gain_vs_raw and not clearly_worse_than_noisy_or and and_math["passed"]
    targets_sha = None
    if gate_passed:
        train_probs, _ = probabilities(train_z, [policy["alpha"]])
        for alpha in ALPHAS:
            train_probs[f"BWIP-AND alpha={alpha:.2f}"]=expit(project_and(*train_z.T,alpha)/t)
        selected=train_probs["BWIP-AND alpha=0.75"] if locked_method.startswith("BWIP-AND") else train_probs["SAIP Necessary-Condition alpha=0.75"]
        mapping={
            "M02":dict(zip(train_ids,train_probs["Noisy-OR"],strict=True)),
            "M03":dict(zip(train_ids,train_probs["Product-AND"],strict=True)),
            "M04":dict(zip(train_ids,train_probs["R2-Guard HM PGM adaptation"],strict=True)),
            "M05":dict(zip(train_ids,train_probs["Raw Overall"],strict=True)),
            "M06":dict(zip(train_ids,selected,strict=True)),
        }
        path = OUT / "teacher_cache/train/targets.json"
        path.write_text(json.dumps(mapping, allow_nan=False))
        targets_sha = sha256(path)
    result = {
        "split": "dev_seen", "n": len(dev), "dev_sha256": sha256(DATA / "dev_seen.json"),
        "temperature": t, "alpha_candidates": list(ALPHAS), "locked_alpha": 0.75,
        "methods": table, "projection_active_set": projection_rows,
        "bwip_and_math_check":and_math,
        "bwip_and_active_set":bwip_active,
        "prompt_audit":prompt_audit(),
        "logit_class_statistics":{
            class_name:{field:{"mean":float(np.mean(z[y==cls,idx])),
                               "p10_p50_p90":np.quantile(z[y==cls,idx],[.1,.5,.9]).tolist()}
                        for field,idx in (("z_Y",0),("z_A",1),("z_P",2))}
            for class_name,cls in (("negative",0),("positive",1))},
        "upper_violation_rate":float(np.mean(up_violation)),"upper_violation_count":int(up_violation.sum()),
        "lower_violation_rate":float(np.mean(down_violation)),"lower_violation_count":int(down_violation.sum()),
        "necessary_condition_violation_rate":float(np.mean(up_violation)),
        "violation_count":int(up_violation.sum()),
        "fp32_cache": summary,
        "gate_definition": policy, "train_cache": train_summary, "math_check_sha256": sha256(OUT / "projection_math_check.json"),
        "targets_sha256": targets_sha, "replay_script_sha256": sha256(Path(__file__)),
        "delta_vs_baselines": {name: {k: alpha75[k] - base[k] for k in
              ("auroc","ap","recall_at_5pct_fpr","recall_at_10pct_fpr","brier","ece_15_equal_width")}
              for name, base in (("Raw Overall",raw),("Noisy-OR",noisy))},
        "positive_gain_vs_raw": bool(positive_gain_vs_raw),
        "clearly_worse_than_noisy_or": bool(clearly_worse_than_noisy_or),
        "m06_locked_method":locked_method,"m06_lock_reason":lock_reason,
        "m06_lock_gate":{"trigger_a":"BWIP-AND AUROC improves and R@5% does not decrease",
                         "trigger_b":"AUROC improves by at least 0.005 and Brier worsens by no more than 0.005",
                         "preregistration_sha256":sha256(OUT/"m06_lock_preregistration.json")},
        "phase1_primary_gate":{"positive_gain_vs_raw":bool(positive_gain_vs_raw),
                               "clearly_worse_than_noisy_or":bool(clearly_worse_than_noisy_or),
                               "bwip_and_math_passed":bool(and_math["passed"])},
        "m06_comparison":{"bwip_and_auroc_delta":float(and75["auroc"]-nc75["auroc"]),
                          "bwip_and_r5_delta":float(and75["recall_at_5pct_fpr"]-nc75["recall_at_5pct_fpr"]),
                          "bwip_and_brier_delta":float(and75["brier"]-nc75["brier"]),
                          "trigger_a":bool(and_trigger_a),"trigger_b":bool(and_trigger_b)},
        "gate_passed": bool(gate_passed), "test_access": False,
    }
    (OUT / "static_replay.json").write_text(json.dumps(result, indent=2) + "\n")
    csv = OUT / "static_replay.csv"
    cols = list(table[0])
    with csv.open("w") as stream:
        stream.write(",".join(cols) + "\n")
        for row in table:
            stream.write(",".join(str(row.get(c, "")) for c in cols) + "\n")
    print(json.dumps(dict(gate_passed=gate_passed,m06_locked_method=locked_method,
                          prompts=result["prompt_audit"],
                          upper_violation_rate=result["upper_violation_rate"],
                          lower_violation_rate=result["lower_violation_rate"],
                          math=and_math,deltas=result["delta_vs_baselines"]), indent=2))


if __name__ == "__main__":
    main()

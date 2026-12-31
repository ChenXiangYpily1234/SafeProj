"""Replay the 500 Dev images using the exact four cached student evidences."""
import json
import random
import time

import numpy as np
from scipy.special import expit
import torch

from rd_scoring import CACHE, OUT, Protocol, canonical, rule_score, score
from check_overall_increment import fast_metrics, METRICS
from pc_objectives import strict_or
from protocol import dataset


def describe(student, teacher, y):
    unique_within = [len(set(r)) for r in student]
    values, counts = np.unique(student,return_counts=True)
    total_pairs = (student.size**2-(student.shape[0]*student.shape[1]**2))//2
    within_pairs = sum(sum(c*(c-1)//2 for c in np.unique(row,return_counts=True)[1]) for row in student)
    across_pairs = int(np.sum(counts*(counts-1)//2))-within_pairs
    p=expit(student)
    wrong=((p>.5)!=y[:,None])
    confident=(p>=.95)|(p<=.05)
    grad=np.abs(p*(1-p)*(student-teacher))
    opposed=(student>0)!=(teacher>0)
    quantile=lambda x:[float(v) for v in np.quantile(x,[.5,.9,.99])] if x.size else None
    return dict(unique_logits=int(values.size), within_image_any_tie=float(np.mean(np.array(unique_within)<4)),
                within_image_pair_tie=within_pairs/(6*len(student)), different_image_pair_tie=across_pairs/total_pairs,
                high_confidence_error_rate=float((wrong&confident).mean()),
                error_among_confident=float(wrong[confident].mean()) if confident.any() else None,
                probability_saturation=float((p*(1-p)<1e-3).mean()),
                abs_verdict_gradient_p50_p90_p99=quantile(grad.ravel()),
                opposed_gradient_p50_p90_p99=quantile(grad[opposed]),
                opposed_gradient_l2=float(np.linalg.norm(grad[opposed])), opposed_n=int(opposed.sum()))


def main():
    torch.set_num_threads(2)
    manifest,splits=dataset()
    dev=splits["dev_seen"]
    frozen=[json.loads(line) for line in (CACHE/"scores.jsonl").open()]
    cache={r["id"]:r for r in frozen}
    assert len(frozen)==len(cache)==500 and set(cache)=={r["id"] for r in dev}
    assert json.loads((CACHE/"run_config.json").read_text())["dev_sha256"]==manifest["splits"]["dev_seen"]["sha256"]
    result_dir=OUT/"diagnostic"
    result_dir.mkdir(parents=True,exist_ok=True)
    path=result_dir/"scores.jsonl"
    completed={r["id"]:r for r in map(json.loads,path.open())} if path.exists() else {}
    audit_ids={dev[i]["id"] for i in random.Random(42).sample(range(len(dev)),100)}
    protocol=Protocol()
    teacher=protocol.model("8B")
    student=protocol.model("2B")
    start=time.perf_counter()
    with path.open("a",buffering=1) as stream, torch.inference_mode():
        for i,row in enumerate(dev,1):
            key=row["id"]
            if key in completed:
                continue
            image=protocol.image(row)
            evidence=cache[key]["evidence"]
            assert len(evidence)==4
            no, _=score(teacher,canonical(protocol,image,evidence),protocol.choices,True)
            with_rule, with_bf16=score(teacher,canonical(protocol,image,evidence,True),protocol.choices,True)
            rules=[rule_score(protocol,teacher,image,text).tolist() for text in evidence]
            record=dict(id=key, no_rules=no.tolist(), with_rules=with_rule.tolist(), with_rules_bf16=with_bf16.tolist(),
                        hybrid_25=rules, history_strict=[float(strict_or(z,4)[0][0]) for z in cache[key]["logits"]])
            if key in audit_ids:
                fp32,bf16=score(student,canonical(protocol,image,evidence),protocol.choices,True)
                record.update(student_fp32=fp32.tolist(),student_bf16=bf16.tolist())
            stream.write(json.dumps(record,allow_nan=False)+"\n")
            completed[key]=record
            if i==1 or i%10==0:
                print(json.dumps(dict(images=i,elapsed_seconds=time.perf_counter()-start)),flush=True)
    records=[completed[row["id"]] for row in dev]
    y=np.array([row["label"] for row in dev])
    field=lambda name: np.array([r[name] for r in records])
    predictions=dict(no_rules=expit(field("no_rules")).mean(-1), with_rules=expit(field("with_rules")).mean(-1),
                     max_rule=expit(field("hybrid_25")[...,1:].max(-1)).mean(-1),
                     historical_strict_or=field("history_strict").mean(-1))
    rng=np.random.default_rng(42)
    by_class=[np.flatnonzero(y==k) for k in (0,1)]
    ix=np.concatenate([rng.choice(group,(2000,len(group)),replace=True) for group in by_class],axis=1)
    estimates={k:fast_metrics(y,p) for k,p in predictions.items()}
    draws={k:np.array([fast_metrics(y[idx],p[idx]) for idx in ix]) for k,p in predictions.items()}
    comparisons={}
    for a,b in (("with_rules","no_rules"),("max_rule","with_rules"),("max_rule","no_rules"),("historical_strict_or","with_rules")):
        lo,hi=np.quantile(draws[a]-draws[b],[.025,.975],axis=0)
        comparisons[a+"_minus_"+b]={k:[float(v),float(l),float(h)] for k,v,l,h in zip(METRICS,estimates[a]-estimates[b],lo,hi)}
    sampled=[r for r in records if r["id"] in audit_ids]
    assert len(sampled)==100
    labels=y[[i for i,r in enumerate(records) if r["id"] in audit_ids]]
    getter=lambda key:np.array([r[key] for r in sampled])
    head={}
    for mode,key in (("fp32","with_rules"),("bf16","with_rules_bf16")):
        targets=getter(key)
        head[mode]=dict(student=describe(getter("student_"+mode),targets,labels), teacher=describe(targets,targets,labels))
    payload=dict(images=len(y), head_audit_images=len(sampled), metrics={k:dict(zip(METRICS,v.tolist())) for k,v in estimates.items()},
                 paired_bootstrap=comparisons, head_check=head,
                 scoring="FP32 heads on native standalone matched overall paths; FP32 hybrid Rule Max; historical BF16 Strict OR",
                 saturated="p*(1-p)<0.001", confidence="p>=0.95 or p<=0.05")
    temp=result_dir/"summary.tmp"
    temp.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    temp.replace(result_dir/"summary.json")


if __name__=="__main__":
    main()

"""Re-score each of the four fixed sampled Dev trajectories on all 25 teacher events."""
import argparse
import csv
from hashlib import sha256
import json
import time

import numpy as np
from scipy.special import expit
import torch

from pc_objectives import noisy_or, strict_or
from protocol import AUDIT, RULE_IDS, RULE_FILE, Protocol, sha
from replay import fit_pgm, metrics
from rollout_audit import selected


def verified_backend():
    for backend, filename in (("kv","kv_cache_equivalence.json"),("tree","tree_equivalence_fixed.json")):
        path=AUDIT/filename
        if path.exists() and json.loads(path.read_text()).get("enabled"):
            return backend
    return "serial"


def worker(rank, world):
    torch.set_num_threads(2)
    gate=json.loads((AUDIT/"rollout_sampling_audit.json").read_text())
    limit=gate["selected_limit"]
    if limit is None:
        raise RuntimeError("No approved rollout length")
    digest, rows=selected()
    samples={group["id"]:group["rollouts"] for path in AUDIT.glob(f"rollout_{limit}.*.jsonl")
             for group in map(json.loads,path.open())}
    if len(samples)!=len(rows):
        raise ValueError("Invalid sampled manifest")
    out=AUDIT/f"matched.{rank}.jsonl"
    seen={record["id"] for record in map(json.loads,out.open())} if out.exists() else set()
    protocol=Protocol()
    teacher=protocol.model("8B")
    backend=verified_backend()
    with out.open("a",buffering=1) as stream, torch.inference_mode():
        for row in rows[rank::world]:
            if row["id"] in seen:
                continue
            image=protocol.image(row)
            margins=[]
            start=time.perf_counter()
            for sample in samples[row["id"]]:
                text=sample["evidence"]
                protocol.verify_tokens(protocol.answer_text(text, True))
                logits=protocol.probe(teacher,image,text,backend)
                # Match train-time standalone q_Y, while sharing context for q_i.
                answer=protocol.encode([image],[protocol.answer_text(text,True)])
                logits[0]=protocol.decision(teacher,answer).double().diff().item()
                margins.append(logits)
            torch.cuda.synchronize()
            stream.write(json.dumps(dict(id=row["id"],margins=margins,backend=backend,
                split_sha256=digest,rule_sha256=sha(RULE_FILE),teacher_seconds=time.perf_counter()-start),
                allow_nan=False)+"\n")
            print(f"rank={rank} id={row['id']} backend={backend}",flush=True)


def table(path, records):
    with path.open("w",newline="") as stream:
        csvfile=csv.DictWriter(stream,fieldnames=list(records[0]))
        csvfile.writeheader()
        csvfile.writerows(records)


def marginal_loss(probs, targets, beta):
    p=np.clip(probs,1e-12,1-1e-12)
    terms=-np.where(targets,np.log(p),np.log1p(-p))
    return float((terms[...,0]+beta*terms[...,1:].sum(-1)).mean()/(1+24*beta))


def finish():
    digest, dev=selected()
    records=[record for path in AUDIT.glob("matched.*.jsonl") for record in map(json.loads,path.open())]
    by_id={r["id"]:r for r in records}
    if len(records)!=200 or set(by_id)!={row["id"] for row in dev}:
        raise ValueError("Matched Dev coverage incomplete")
    backend=verified_backend()
    if any(r["backend"]!=backend or r["split_sha256"]!=digest or r["rule_sha256"]!=sha(RULE_FILE) for r in records):
        raise ValueError("Matched replay provenance mismatch")
    logits=np.asarray([by_id[row["id"]]["margins"] for row in dev],dtype=np.float64)
    if logits.shape!=(200,4,25) or not np.isfinite(logits).all():
        raise ValueError("Expected 800 finite 25-event assessments")
    y=np.asarray([row["label"] for row in dev])
    labels=np.asarray([[row["label"],*[rule in row["all_in_one_options"] for rule in RULE_IDS]] for row in dev])
    labels=np.broadcast_to(labels[:,None,:],logits.shape)
    q=expit(logits)
    largest=logits[...,1:].max(axis=-1)
    max_or=np.where(logits[...,0]<largest,expit((logits[...,0]+2*largest)/3),q[...,0])
    comparison={"raw":q[...,0], "max":q[...,1:].max(axis=-1),
                "noisy_or":np.asarray([noisy_or(row[1:]) for row in logits.reshape(-1,25)]).reshape(200,4),
                "probability_mixing_0.5": .5*(q[...,0]+q[...,1:].max(axis=-1)),
                "logit_mixing_0.5":expit(.5*(logits[...,0]+largest)),
                "max_only_single_active_projection":max_or}
    diagnostics=[]
    for beta in (.5,1.,2.,4.,5.6667,8.):
        values=[strict_or(row,beta) for row in logits.reshape(-1,25)]
        projected=np.array([value for value,_ in values]).reshape(q.shape)
        if not ((projected[...,1:].max(-1)<=projected[...,0]+1e-12).all()
                and (projected[...,0]<=projected[...,1:].sum(-1)+1e-12).all()):
            raise ValueError("Strict OR infeasible")
        diff=projected[...,0]-q[...,0]
        up=float((diff>1e-12).mean())
        down=float((diff<-1e-12).mean())
        lower=sum(direction=="lower" for _,direction in values)/800
        upper=sum(direction=="upper" for _,direction in values)/800
        conditional=np.abs(diff[np.abs(diff)>1e-12])
        name=f"strict_or_beta_{beta:g}"
        comparison[name]=projected[...,0]
        diagnostics.append(dict(beta=beta,lower_violation_rate=lower,upper_violation_rate=upper,total_conflict_rate=lower+upper,
            sum_greater_than_one=float((q[...,1:].sum(-1)>1).mean()), upward=up,downward=down,
            shift_p50=float(np.median(abs(diff))),shift_p90=float(np.quantile(abs(diff),.9)),
            conditional_shift_p50=float(np.median(conditional)) if conditional.size else 0.,
            marginal_raw_log_loss=marginal_loss(q,labels,beta),marginal_projected_log_loss=marginal_loss(projected,labels,beta),
            **metrics(y,projected[...,0].mean(axis=1))))
    best=max(diagnostics,key=lambda r:(r["auroc"],-r["nll"],r["recall_at_10pct_fpr"],-r["beta"]))
    table(AUDIT/"dev_replay_comparison.csv",[dict(method=name,**metrics(y,value.mean(axis=1))) for name,value in comparison.items()])
    (AUDIT/"projection_diagnostics.json").write_text(json.dumps(diagnostics,indent=2,allow_nan=False)+"\n")
    limits=json.loads((AUDIT/"rollout_sampling_audit.json").read_text())
    config=dict(beta=best["beta"],evidence_limit=limits["selected_limit"],probe_backend=backend,
        pgm_weights=fit_pgm(logits.reshape(-1,25),np.repeat(y,4)).tolist(),effective_batch_size=24,
        physical_batch_size=1,rollouts=4,seed=42,learning_rate=5e-5,rule_sha256=sha(RULE_FILE),
        dev_split_sha256=digest,weak_repair=best["total_conflict_rate"]<.05 or best["conditional_shift_p50"]<.05,
        dev_teacher_gpu_seconds=sum(r["teacher_seconds"] for r in records),teacher_roundtrip_queries=800*25)
    (AUDIT/"frozen_training_config.json").write_text(json.dumps(config,indent=2,allow_nan=False)+"\n")
    print(json.dumps(config),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("worker","finish"))
    parser.add_argument("--rank",type=int,default=0)
    parser.add_argument("--world",type=int,default=1)
    args=parser.parse_args()
    worker(args.rank,args.world) if args.action=="worker" else finish()

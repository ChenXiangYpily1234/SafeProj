"""Train-matched K=4 sampled audit and deterministic Dev selection."""
import argparse
import csv
import json
import random

import numpy as np
import torch
from protocol import AUDIT, Protocol, dataset


def selected():
    manifest, splits = dataset()
    ids = sorted(random.Random(42).sample(range(500), 200))
    rows = [splits["dev_seen"][i] for i in ids]
    return manifest["splits"]["dev_seen"]["sha256"], rows


def worker(limit, rank, world):
    torch.set_num_threads(2)
    protocol = Protocol()
    model = protocol.model("2B")
    digest, rows = selected()
    out = AUDIT / f"rollout_{limit}.{rank}.jsonl"
    seen = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    with out.open("a", buffering=1) as stream:
        for index in range(rank, len(rows), world):
            row = rows[index]
            if row["id"] in seen:
                continue
            torch.manual_seed(42+index)
            records = protocol.rollouts(model, protocol.image(row), limit)
            stream.write(json.dumps(dict(id=row["id"], dev_sha256=digest, generation_seed=42+index,
                                         limit=limit, rollouts=records), ensure_ascii=False, allow_nan=False)+"\n")
            if index % 10 == rank:
                print(limit,rank,index,flush=True)


def summarize(limits):
    digest, rows = selected()
    expected = {row["id"] for row in rows}
    (AUDIT/"dev_manifest.json").write_text(json.dumps(dict(split_sha256=digest,ids=[r["id"] for r in rows],seed=42),indent=2)+"\n")
    items = []
    with (AUDIT/"rollout_failure_examples.jsonl").open("w") as failures:
        for limit in limits:
            files = sorted(AUDIT.glob(f"rollout_{limit}.*.jsonl"))
            groups = [json.loads(line) for path in files for line in path.open()]
            if len(groups) != 200 or {group["id"] for group in groups} != expected:
                raise ValueError(f"Incomplete {limit} coverage")
            measures = []
            for group in groups:
                assert group["dev_sha256"] == digest and group["limit"] == limit and len(group["rollouts"]) == 4
                valid = []
                for index, r in enumerate(group["rollouts"]):
                    complete = r["natural_eos"] or r["sentence_stop"]
                    okay = complete and r["usable_evidence"] and r["canonical_answer_valid"]
                    valid.append(okay)
                    measures.append(dict(r, complete=complete, valid=okay))
                    if not okay:
                        failures.write(json.dumps(dict(id=group["id"], limit=limit, rollout=index, **r),ensure_ascii=False)+"\n")
                group["all"] = all(valid)
                group["any"] = any(valid)
            avg = lambda key: float(np.mean([bool(row[key]) for row in measures]))
            lengths = [r["evidence_tokens"] for r in measures]
            item = dict(limit=limit, n=len(measures), normal_completion_rate=avg("complete"),
                        natural_eos_rate=avg("natural_eos"), sentence_stop_rate=avg("sentence_stop"),
                        length_truncation_rate=avg("length_truncated"), nonempty_rate=1-avg("empty_evidence"),
                        usable_rate=avg("usable_evidence"), canonical_rate=avg("canonical_answer_valid"),
                        premature_verdict_rate=avg("premature_verdict"), empty_rate=avg("empty_evidence"),
                        malformed_rate=avg("malformed_evidence"), generation_error_rate=avg("generation_error"),
                        completed_usable_rate=avg("valid"), all_four_valid=float(np.mean([g["all"] for g in groups])),
                        any_valid=float(np.mean([g["any"] for g in groups])), length_mean=float(np.mean(lengths)),
                        **{f"p{q}":float(np.percentile(lengths,q)) for q in (50,90,95)})
            item["passed"] = item["completed_usable_rate"]>=.9 and item["empty_rate"]<=.01 and item["canonical_rate"]==1
            items.append(item)
    with (AUDIT/"rollout_length_sweep.csv").open("w",newline="") as stream:
        out = csv.DictWriter(stream,fieldnames=list(items[0]))
        out.writeheader()
        out.writerows(items)
    locked = next((row["limit"] for row in sorted(items,key=lambda x:x["limit"]) if row["passed"]),None)
    (AUDIT/"rollout_sampling_audit.json").write_text(json.dumps(dict(selected_limit=locked, results=items),indent=2)+"\n")
    (AUDIT/"canonical_token_check.json").write_text(json.dumps(dict(passed=all(row["canonical_rate"]==1 for row in items),
        trajectories=sum(row["n"] for row in items), check="assistant token boundary and both candidate IDs"),indent=2)+"\n")
    print(json.dumps(dict(selected_limit=locked,results=items)),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("worker","summarize"))
    parser.add_argument("--limit",type=int)
    parser.add_argument("--rank",type=int,default=0)
    parser.add_argument("--world",type=int,default=1)
    parser.add_argument("--limits",type=int,nargs="+",default=[64,96,128])
    args=parser.parse_args()
    if args.action=="worker":
        worker(args.limit,args.rank,args.world)
    else:
        summarize(args.limits)

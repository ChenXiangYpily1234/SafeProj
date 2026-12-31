"""Evaluate an existing EVADE LoRA adapter on the locked Dev split only."""
import argparse
import json
from pathlib import Path
import time

from peft import PeftModel
from scipy.special import expit
import torch

from rd_scoring import Protocol
from protocol import AUDIT, DATA, sha
from replay import metrics
from rd_train import write


def locked_data(*, training=False):
    manifest=json.loads((DATA/"manifest.json").read_text())
    splits={}
    names=(("train",7332),("dev_seen",500)) if training else (("dev_seen",500),)
    for name,n in names:
        path=DATA/f"{name}.json"
        if sha(path)!=manifest["splits"][name]["sha256"]:
            raise RuntimeError(f"{name} checksum mismatch")
        rows=json.loads(path.read_text())
        if len(rows)!=n or len({r["id"] for r in rows})!=n:
            raise RuntimeError(f"{name} coverage mismatch")
        splits[name]=rows
    return manifest,splits


@torch.inference_mode()
def evaluate(folder):
    if (folder/"dev_only_evaluation.json").is_file():
        assert (folder/"dev_predictions.jsonl").is_file() and (folder/"dev_metrics.json").is_file()
        return
    torch.set_num_threads(2)
    manifest,splits=locked_data()
    dev=splits["dev_seen"]
    protocol=Protocol()
    student=PeftModel.from_pretrained(protocol.model("2B"),folder,is_trainable=False).eval()
    if student.active_adapters!=["default"] or any(p.requires_grad for p in student.parameters()):
        raise RuntimeError("Expected one frozen LoRA adapter")
    limit=json.loads((AUDIT/"frozen_training_config.json").read_text())["evidence_limit"]
    predictions=folder/"dev_predictions.jsonl"
    temp=predictions.with_suffix(".tmp")
    started=time.perf_counter()
    records=[]
    with temp.open("w",buffering=1) as out:
        for offset in range(0,len(dev),12):
            rows=dev[offset:offset+12]
            images=[protocol.image(row) for row in rows]
            evidence=protocol.generate(student,protocol.evidence_batch(images),limit=limit)
            texts=[protocol.answer_text(text) for _,text,_ in evidence]
            for text in texts:
                protocol.verify_tokens(text)
            margins=protocol.decision(student,protocol.encode(images,texts)).double().diff(dim=-1).flatten().tolist()
            for row,(_,text,truncated),z in zip(rows,evidence,margins,strict=True):
                record=dict(id=row["id"],label=row["label"],evidence=text,truncated=truncated,
                            binary_logit=z,probability=float(expit(z)),prediction=int(z>0))
                records.append(record)
                out.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
    assert len(records)==500
    torch.cuda.synchronize()
    result=metrics([r["label"] for r in records],[r["probability"] for r in records])
    # Keep historic aggregate metrics when regenerating missing per-image predictions.
    name="dev_replay_metrics.json" if (folder/"dev_metrics.json").is_file() else "dev_metrics.json"
    write(folder/name,result)
    temp.replace(predictions)
    write(folder/"dev_only_evaluation.json",dict(split="dev_seen",images=len(records),metrics_file=name,
          gpu_seconds=time.perf_counter()-started,dev_sha256=manifest["splits"]["dev_seen"]["sha256"]))
    print(f"Dev evaluation completed for {folder}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    evaluate(args.folder)

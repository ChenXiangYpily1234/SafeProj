"""Train and evaluate one fixed-subset RD-OPCD arm on its assigned GPU."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import random
import time
import sys

import numpy as np
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import save_file
from scipy.special import expit
import torch
from torch.nn.functional import linear
from transformers import get_cosine_schedule_with_warmup

from rd_scoring import OUT, ROOT, Protocol, answer_hidden, base, binary_head, canonical, rule_score, score
from pc_objectives import bernoulli_rkl, combine, token_rkl
from protocol import AUDIT, dataset
from replay import metrics
sys.path.insert(0,str(ROOT))
from training.evade_pc_opcd_fixed.train import evidence_logits, inject, write

ARMS = ("vanilla", "raw_overall", "max_rule")
LR_CANDIDATES = (1e-5, 5e-5, 1e-4)
BATCH = 24
SEED = 42


def inputs():
    manifest,splits=dataset()
    indices=random.Random(SEED).sample(range(len(splits["train"])),1000)
    rows=[splits["train"][i] for i in indices]
    run=dict(seed=SEED, train_split_sha256=manifest["splits"]["train"]["sha256"],
             dev_split_sha256=manifest["splits"]["dev_seen"]["sha256"], ids=[r["id"] for r in rows])
    path=OUT/"train_subset.json"
    if json.loads(path.read_text())!=run:
        raise RuntimeError("The frozen train subset changed")
    return run, rows, splits["dev_seen"], json.loads((AUDIT/"frozen_training_config.json").read_text())["evidence_limit"]


def init_manifest():
    manifest,splits=dataset()
    indices=random.Random(SEED).sample(range(len(splits["train"])),1000)
    path=OUT/"train_subset.json"
    record=dict(seed=SEED,train_split_sha256=manifest["splits"]["train"]["sha256"],
                dev_split_sha256=manifest["splits"]["dev_seen"]["sha256"],
                ids=[splits["train"][i]["id"] for i in indices])
    if not path.exists():
        write(path,record)
    elif json.loads(path.read_text())!=record:
        raise RuntimeError("Existing subset manifest mismatch")


def save_adapter(student, parameters, folder):
    adapter=get_peft_model_state_dict(student,save_embedding_layers=False)
    if len(adapter)!=len(parameters) or any(not k.endswith((".lora_A.weight",".lora_B.weight")) for k in adapter):
        raise RuntimeError("Unexpected adapter keys")
    student.peft_config["default"].inference_mode=True
    student.peft_config["default"].save_pretrained(folder)
    temp=folder/"adapter_model.tmp"
    save_file({k:v.detach().cpu().contiguous() for k,v in adapter.items()},temp,metadata={"format":"pt"})
    temp.replace(folder/"adapter_model.safetensors")


def project_full(hidden, weight, bias):
    with torch.autocast(device_type=hidden.device.type,enabled=False):
        return linear(hidden.float(),weight,bias)


def fp32_vocab_weights(model):
    head=base(model).get_output_embeddings()
    return head.weight.detach().float(), None if head.bias is None else head.bias.detach().float()


def train(arm, lr, folder, smoke=False, seed=SEED):
    manifest,rows,_,limit=inputs()
    if smoke:
        rows=rows[:BATCH]
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    protocol=Protocol()
    teacher=protocol.model("8B")
    student,params=inject(protocol.model("2B"))
    param_list=list(params.values())
    vanilla=arm=="vanilla"
    if vanilla:
        sw,sb=fp32_vocab_weights(student)
        tw,tb=fp32_vocab_weights(teacher)
    optimizer=torch.optim.AdamW(param_list,lr=lr,weight_decay=.01)
    updates=math.ceil(len(rows)/BATCH)
    warmup=0 if smoke else math.ceil(.03*updates)
    scheduler=get_cosine_schedule_with_warmup(optimizer,warmup,updates)
    config=dict(arm=arm,lr=lr,seed=seed,epochs=1,updates=updates,warmup=warmup,prompts=len(rows),
                effective_batch_size=BATCH,microbatch=1,rollouts=4,temperature=1.,top_p=1.,
                evidence_limit=limit,omega=.5,precision="BF16",verdict_head="FP32",lora_rank=64,lora_alpha=128,
                lora_dropout=.05,teacher="Qwen3-VL-8B-Instruct",student="Qwen3-VL-2B-Instruct",
                rule_sha256=sha256(protocol.rules.encode()).hexdigest(),**{k:v for k,v in manifest.items() if k not in ("seed","ids")},
                verdict_support="full vocabulary" if vanilla else "No/Yes",
                binary_teacher_backend="shared 25-branch hybrid for both binary arms" if not vanilla else None)
    write(folder/"train_config.json", config)
    started=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with (folder/"train_log.jsonl").open("x",buffering=1) as stream:
        for offset in range(0,len(rows),BATCH):
            group=rows[offset:offset+BATCH]
            totals=Counter()
            for row in group:
                image=protocol.image(row)
                st_batch=protocol.evidence_batch([image])
                th_batch=protocol.evidence_batch([image],True)
                student.eval()
                tick=time.perf_counter()
                rollouts=protocol.rollouts(student,image,limit)
                torch.cuda.synchronize()
                totals["student_generation"]=totals["student_generation"]+time.perf_counter()-tick
                student.train()
                for item in rollouts:
                    ids,text=item["evidence_ids"],item["evidence"]
                    tick=time.perf_counter()
                    with torch.no_grad():
                        teacher_evidence=evidence_logits(teacher,th_batch,ids)
                        if vanilla:
                            h=answer_hidden(teacher,canonical(protocol,image,[text],True))
                            teacher_verdict=project_full(h,tw,tb)
                            target=teacher_verdict[:,protocol.choices].diff(dim=-1).flatten()
                        else:
                            probes=rule_score(protocol,teacher,image,text)
                            target=(probes[0] if arm=="raw_overall" else probes[1:].max()).reshape(1)
                    torch.cuda.synchronize()
                    totals["teacher_seconds"]+=time.perf_counter()-tick
                    tick=time.perf_counter()
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        h=answer_hidden(student,canonical(protocol,image,[text]))
                        student_evidence=evidence_logits(student,st_batch,ids)
                        if vanilla:
                            student_verdict=project_full(h,sw,sb)
                            margin=student_verdict[:,protocol.choices].diff(dim=-1).flatten()
                            verdict=token_rkl(student_verdict,teacher_verdict).mean()
                        else:
                            margin=binary_head(base(student).get_output_embeddings(),h,protocol.choices).diff(dim=-1).flatten()
                            verdict=bernoulli_rkl(margin,target)
                        evidence=token_rkl(student_evidence,teacher_evidence).mean() if ids else verdict*0
                        loss=combine(evidence,len(ids),verdict,not vanilla)
                    (loss/(len(group)*4)).backward()
                    torch.cuda.synchronize()
                    totals["student_forward_backward"]+=time.perf_counter()-tick
                    prob=margin.detach().sigmoid()
                    derivative=(prob*(1-prob)*(margin.detach()-target)).abs()
                    totals.update(dict(rollouts=1,evidence_terms=int(bool(ids)),fallback=int(not item["usable_evidence"]),
                                       truncated=int(item["length_truncated"]),verdict_saturated=int(prob*(1-prob)<1e-3),
                                       direction_disagreement=int(((margin>0)!=(target>0)).item()),
                                       abs_binary_margin_grad=float(derivative.item()),
                                       loss=loss.detach().item(), evidence_rkl=evidence.detach().item(), verdict_rkl=verdict.detach().item()))
                if offset==0 and totals["rollouts"]==4:
                    print("First prompt forward and backward complete",flush=True)
            tick=time.perf_counter()
            norm=torch.nn.utils.clip_grad_norm_(param_list,1.,error_if_nonfinite=True).item()
            if not math.isfinite(norm) or norm<=0:
                raise RuntimeError("No finite nonzero LoRA gradient")
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            student_seconds=totals["student_generation"]+totals["student_forward_backward"]+time.perf_counter()-tick
            record=dict(update=offset//BATCH+1,prompts=offset+len(group),gradient_norm=norm,
                        next_learning_rate=scheduler.get_last_lr()[0],peak_bytes=torch.cuda.max_memory_allocated(),
                        student_gpu_seconds=student_seconds,elapsed_seconds=time.perf_counter()-started,**totals)
            stream.write(json.dumps(record,allow_nan=False)+"\n")
            print(json.dumps(record,allow_nan=False),flush=True)
    if not smoke:
        save_adapter(student,params,folder)


@torch.inference_mode()
def evaluate(folder):
    _,_,dev,limit=inputs()
    protocol=Protocol()
    student=PeftModel.from_pretrained(protocol.model("2B"),folder,is_trainable=False).eval()
    if tuple(student.peft_config)!=("default",) or student.active_adapters!=["default"] or any(p.requires_grad for p in student.parameters()):
        raise RuntimeError("Expected a single frozen adapter")
    path=folder/"dev_predictions.jsonl"
    temp=path.with_suffix(".tmp")
    records=[]
    started=time.perf_counter()
    with temp.open("w") as stream:
        for offset in range(0,len(dev),8):
            rows=dev[offset:offset+8]
            images=[protocol.image(row) for row in rows]
            trail=protocol.generate(student,protocol.evidence_batch(images),limit=limit)
            texts=[protocol.answer_text(text) for _,text,_ in trail]
            for text in texts:
                protocol.verify_tokens(text)
            margins=score(student,protocol.encode(images,texts),protocol.choices).tolist()
            for row,(_,text,truncated),z in zip(rows,trail,margins,strict=True):
                record=dict(id=row["id"],label=row["label"],evidence=text,truncated=truncated,
                            binary_logit=z,probability=float(expit(z)),prediction=int(z>0))
                stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
                records.append(record)
    temp.replace(path)
    assert len(records)==len(dev)==500
    torch.cuda.synchronize()
    quality=metrics([r["label"] for r in records],[r["probability"] for r in records])
    write(folder/"dev_metrics.json",dict(**quality,student_eval_gpu_seconds=time.perf_counter()-started))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--lr",required=True,type=float,choices=LR_CANDIDATES)
    parser.add_argument("--directory",required=True)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--seed",type=int,choices=(41,42,43),default=42)
    args=parser.parse_args()
    folder=OUT/args.directory
    if not folder.is_relative_to(OUT) or folder==OUT or ".." in folder.parts:
        raise ValueError("Invalid run directory")
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/"adapter_model.safetensors").exists():
        train(args.arm,args.lr,folder,args.smoke,args.seed)
    if not args.smoke and not (folder/"dev_metrics.json").exists():
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        evaluate(folder)

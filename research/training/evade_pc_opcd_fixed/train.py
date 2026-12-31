"""Single-card EVADE LoRA. Only final adapter tensors are persisted."""
import argparse
from hashlib import sha256
from collections import Counter
import json
import math
import random
import time

import numpy as np
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
from safetensors.torch import save_file
from scipy.special import expit, logit
import torch
from torch.nn import functional as F
from transformers import get_cosine_schedule_with_warmup

from pc_objectives import bernoulli_rkl, combine, noisy_or, pgm_margin, strict_or, token_rkl
from protocol import AUDIT, ROOT, Protocol, VERDICT, dataset

OUTPUT = ROOT / "results/evade_seed42_epoch1_fixed"
ARMS = ("teacher_sft", "opcd", "r2guard_opcd", "dat_opcd", "evade_decomp_opcd",
        "opcd_raw_decision", "opcd_noisy_or", "pc_opcd_v3", "opcd_full_segmented")
PROBED = {"r2guard_opcd", "opcd_noisy_or", "pc_opcd_v3"}
SEGMENTED = PROBED | {"opcd_raw_decision"}
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DAT = (
    "核查直接、谐音或错字宣传。先识别商品与声称对象，再逐项匹配规则，复核豁免并给出裁决。",
    "核查视觉对比与隐喻。记录对比对象和画面与文字的关系，再应用规则并复核豁免。",
    "核查疾病、治疗及医疗级宣传。确认病种与功效是否同时出现，逐条复核适用范围与豁免。",
)


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    temp.replace(path)


def inject(base):
    targets = [name for name, module in base.named_modules()
               if name.startswith("model.language_model.") and name.rsplit(".", 1)[-1] in TARGETS
               and isinstance(module, torch.nn.Linear)]
    if len(targets) != base.config.text_config.num_hidden_layers*len(TARGETS):
        raise RuntimeError(f"Unexpected language projection count: {len(targets)}")
    model = get_peft_model(base, LoraConfig(r=64, lora_alpha=128, lora_dropout=.05, bias="none",
                                            target_modules=targets, task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    parameters = {name: value for name, value in model.named_parameters() if value.requires_grad}
    if len(parameters) != 2*len(targets) or any(
            ".language_model." not in name or not (".lora_A." in name or ".lora_B." in name) for name in parameters):
        raise RuntimeError("Unexpected trainable parameter outside language LoRA")
    return model, parameters


def evidence_logits(model, batch, sequence):
    if not sequence:
        return None
    response = batch.input_ids.new_tensor([sequence])
    position = batch.input_ids.size(-1)
    inputs = dict(batch)
    inputs["input_ids"] = torch.cat((batch.input_ids, response), dim=-1)
    inputs["attention_mask"] = torch.cat((batch.attention_mask, torch.ones_like(response)), dim=-1)
    if "mm_token_type_ids" in inputs:
        inputs["mm_token_type_ids"] = F.pad(inputs["mm_token_type_ids"], (0, len(sequence)))
    keep = torch.arange(position-1, position-1+len(sequence), device=response.device)
    return model(**inputs, use_cache=False, logits_to_keep=keep).logits[0]


def trim(protocol, generated):
    ids, _, truncated = generated
    special = set(protocol.tokenizer.all_special_ids)
    for index, tok in enumerate(ids):
        if tok in special:
            ids = ids[:index]
            break
    return ids, protocol.tokenizer.decode(ids, skip_special_tokens=True).strip(), truncated


@torch.no_grad()
def teacher_context(protocol, teacher, arm, image):
    if arm == "evade_decomp_opcd":
        # The inference agent receives the description via an explicit handoff.
        batch = protocol.evidence_batch([image], False, "\n只描述图片内容，逐字摘录可见文字，不作规则判断。")
        observation = protocol.generate(teacher, batch, limit=96, sentence=False)[0][1]
        return "\n独立视觉描述代理记录：\n"+observation, VERDICT
    if arm == "dat_opcd":
        # Frozen local template selector. This adaptation does not reuse the paper's DPO-trained selector.
        candidates = "\n".join(f"{index}. {template}" for index, template in enumerate(DAT, 1))
        selector = protocol.render(protocol.messages(True, "", f"选择最适合图片的裁决模板，只回答编号 1、2 或 3。\n{candidates}"))
        choices = [protocol.tokenizer.encode(str(n), add_special_tokens=False) for n in (1, 2, 3)]
        if any(len(ids) != 1 for ids in choices):
            raise ValueError("DAT selector codes are not single tokens")
        selected = protocol.decision(teacher, protocol.encode([image], [selector]), binary=False)[0, [i[0] for i in choices]]
        template = DAT[int(selected.argmax())]
        qualitative = protocol.evidence_batch([image], True, "\n所选模板："+template+"\n仅做初步定性，不作最终裁决。")
        assessment = protocol.generate(teacher, qualitative, limit=48)[0][1]
        extraction = protocol.evidence_batch([image], True, "\n所选模板："+template+
                                              "\n初步定性："+assessment+"\n列出与适用条款对应的图片证据。")
        facts = protocol.generate(teacher, extraction, limit=96, sentence=False)[0][1]
        return "\n所选裁决模板："+template+"\n证据抽取结果："+facts, (
            "运行最终裁决：逐项核查已抽取证据与规则的对应关系，确认适用条件和豁免。"+VERDICT)
    return "", VERDICT


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    random.seed(42)
    manifest, splits = dataset()
    rows = splits["train"].copy()
    random.Random(42).shuffle(rows)
    protocol = Protocol()
    folder = OUTPUT / ("smoke" if args.smoke else "benchmark" if args.benchmark else "") / args.arm
    folder.mkdir(parents=True, exist_ok=True)
    if not args.smoke and (folder / "adapter_model.safetensors").exists():
        raise FileExistsError(folder)
    if args.smoke and not args.benchmark:
        rows = rows[:1]
    sampling = json.loads((AUDIT / "rollout_sampling_audit.json").read_text())
    limit = sampling["selected_limit"]
    if limit is None:
        raise RuntimeError("No rollout configuration passed")
    audit_config = json.loads((AUDIT / "frozen_training_config.json").read_text())
    if not args.smoke and not args.benchmark:
        gate = json.loads((AUDIT / "preflight_checklist.json").read_text())
        if not gate["authorized"]:
            raise RuntimeError("Preflight did not authorize formal training")
    batch_size = audit_config["effective_batch_size"]
    if args.benchmark:
        rows = rows[:args.benchmark*batch_size]

    beta = audit_config.get("beta", 2.)
    weights = np.asarray(audit_config.get("pgm_weights", [math.log(2)]*24))
    backend = audit_config["probe_backend"]
    teacher = protocol.model("8B")
    student, parameters = inject(protocol.model("2B"))
    optimizer = torch.optim.AdamW(list(parameters.values()), lr=5e-5, weight_decay=.01)
    updates = math.ceil(len(rows)/batch_size)
    warmup = 10 if args.benchmark or not args.smoke else 0
    schedule_updates = math.ceil(len(splits["train"])/batch_size) if args.benchmark else updates
    schedule = get_cosine_schedule_with_warmup(optimizer, warmup, schedule_updates)
    write(folder / "train_config.json", dict(arm=args.arm, seed=42, epochs=1, updates=updates, warmup_steps=warmup, scheduler_total_updates=schedule_updates,
          lr=5e-5, gradient_accumulation=batch_size, evidence_limit=limit, rollouts=1 if args.arm=="teacher_sft" else 4, beta=beta,
          omega=.5, teacher="Qwen3-VL-8B-Instruct", base="Qwen3-VL-2B-Instruct",
          dataset_sha256=manifest["splits"]["train"]["sha256"], policy_sha256=sha256(protocol.rules.encode()).hexdigest(),
          probe_backend=backend if args.arm in PROBED else None,
          pgm_weights=weights.tolist() if args.arm=="r2guard_opcd" else None))
    offline_path = folder / "teacher_trajectories.jsonl"
    started = time.perf_counter()
    if args.benchmark:
        print(f"BENCHMARK_BEGIN {time.time():.6f}", flush=True)
    if args.arm == "teacher_sft":
        with offline_path.open("w", buffering=1) as offline:
            for trajectory_index, row in enumerate(rows, start=1):
                image = protocol.image(row)
                seq, text, truncated = trim(protocol, protocol.generate(teacher, protocol.evidence_batch([image], True), limit=limit)[0])
                canonical = protocol.answer_text(text, True)
                protocol.verify_tokens(canonical)
                with torch.no_grad():
                    answer = int(protocol.decision(teacher, protocol.encode([image], [canonical])).argmax())
                offline.write(json.dumps(dict(id=row["id"], evidence=text, tokens=seq, truncated=truncated, answer=answer),
                                         ensure_ascii=False)+"\n")
                if trajectory_index == 1 or trajectory_index % 240 == 0:
                    print(f"Teacher SFT trajectories {trajectory_index}/{len(rows)}", flush=True)
        offline_rows = {row["id"]: row for row in map(json.loads, offline_path.open())}
    torch.cuda.reset_peak_memory_stats()
    with (folder / "train_log.jsonl").open("w", buffering=1) as log:
        window = Counter()
        for offset in range(0, len(rows), batch_size):
            group = rows[offset:offset+batch_size]
            for prompt_index, row in enumerate(group, start=offset+1):
                image = protocol.image(row)
                student_batch = protocol.evidence_batch([image])
                student.eval()
                if args.arm == "teacher_sft":
                    saved = offline_rows[row["id"]]
                    rollouts = [(saved["tokens"], saved["evidence"], saved["truncated"])]
                else:
                    generation_started = time.perf_counter()
                    sampled = protocol.rollouts(student, image, limit)
                    torch.cuda.synchronize()
                    window["student_generation_seconds"] += time.perf_counter()-generation_started
                    rollouts = [(item["evidence_ids"],item["evidence"],item["length_truncated"]) for item in sampled]
                    window["fallback"] += sum(not item["usable_evidence"] for item in sampled)
                context_started = time.perf_counter()
                extra, event = teacher_context(protocol, teacher, args.arm, image)
                if args.arm in {"dat_opcd", "evade_decomp_opcd"}:
                    torch.cuda.synchronize()
                    window["teacher_seconds"] += time.perf_counter()-context_started
                teacher_visual = args.arm != "evade_decomp_opcd"
                teacher_images = [image] if teacher_visual else None
                teacher_batch = None
                if args.arm != "teacher_sft":
                    text_prompt = protocol.render(protocol.messages(True, extra=extra, visual=teacher_visual))
                    teacher_batch = protocol.encode(teacher_images, [text_prompt])
                student.train()
                for ids, text, truncated in rollouts:
                    answer_text = protocol.answer_text(text)
                    protocol.verify_tokens(answer_text)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        s_yesno = protocol.decision(student, protocol.encode([image], [answer_text]), binary=False)
                        s_evidence = evidence_logits(student, student_batch, ids)
                    if args.arm == "teacher_sft":
                        selected = s_yesno.new_tensor([protocol.choices[saved["answer"]]], dtype=torch.long)
                        verdict = F.cross_entropy(s_yesno, selected)
                        evidence = (F.cross_entropy(s_evidence.float(), selected.new_tensor(ids)) if ids else verdict*0)
                        loss = (verdict+evidence*len(ids))/(len(ids)+1)
                    else:
                        with torch.no_grad():
                            tick = time.perf_counter()
                            teacher_text = protocol.answer_text(text, True, event, extra, visual=teacher_visual)
                            protocol.verify_tokens(teacher_text)
                            t_yesno = protocol.decision(teacher, protocol.encode(teacher_images, [teacher_text]), binary=False)
                            t_evidence = evidence_logits(teacher, teacher_batch, ids)
                            all_logits = protocol.probe(teacher, image, text, backend) if args.arm in PROBED else None
                            window["rule_probes"] += 24 if all_logits is not None else 0
                            torch.cuda.synchronize()
                            window["teacher_seconds"] += time.perf_counter()-tick
                        evidence = token_rkl(s_evidence, t_evidence).mean() if ids else s_yesno.sum()*0
                        raw_margin = t_yesno[0, protocol.choices].double().diff().item()
                        raw = float(expit(raw_margin))
                        target = raw
                        target_margin = raw_margin
                        if all_logits is not None:
                            all_logits[0] = raw_margin
                            if args.arm == "pc_opcd_v3":
                                fitted, conflict = strict_or(all_logits, beta)
                                target = float(fitted[0])
                                window[conflict+"_conflict"] += 1
                                window["projection_shift"] += target-raw
                                window["projection_abs_shift"] += abs(target-raw)
                                window["teacher_raw_probability"] += raw
                                window["teacher_projected_probability"] += target
                            elif args.arm == "opcd_noisy_or":
                                target = float(noisy_or(np.asarray(all_logits[1:])))
                            else:
                                target_margin = float(pgm_margin(all_logits, weights))
                                target = float(expit(target_margin))
                            if args.arm != "r2guard_opcd":
                                target_margin = float(logit(np.clip(target,1e-12,1-1e-12)))
                        if args.arm in SEGMENTED:
                            student_margin = s_yesno[:,protocol.choices].diff(dim=-1)
                            verdict = bernoulli_rkl(student_margin, target_margin)
                        else:
                            verdict = token_rkl(s_yesno, t_yesno).mean()
                        loss = combine(evidence, len(ids), verdict, args.arm in SEGMENTED or args.arm == "opcd_full_segmented")
                        prob = s_yesno[0, protocol.choices].float().softmax(-1)[1].detach().item()
                        window["verdict_saturated"] += int(prob*(1-prob)<1e-3)
                    tick_backward = time.perf_counter()
                    (loss/(len(group)*len(rollouts))).backward()
                    torch.cuda.synchronize()
                    window["backward_seconds"] += time.perf_counter()-tick_backward
                    window["evidence_participating"] += int(bool(ids))
                    window["verdict_participating"] += 1
                    window.update(dict(loss=loss.detach().item(), evidence=evidence.detach().item(),
                                       verdict=verdict.detach().item(), rollouts=1, valid=int(bool(text)),
                                       truncated=int(truncated)))
                if args.smoke and args.benchmark and prompt_index % 4 == 0:
                    print(f"SMOKE_PROGRESS {args.arm} prompts={prompt_index}/{len(rows)}", flush=True)
                if not args.smoke and not args.benchmark and prompt_index == 1:
                    print(f"{args.arm}: first prompt forward/backward complete", flush=True)
            norm = torch.nn.utils.clip_grad_norm_(list(parameters.values()), 1., error_if_nonfinite=True).item()
            if args.smoke and not norm > 0:
                raise ValueError("LoRA gradient absent")
            tick_optimizer = time.perf_counter()
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            window["optimizer_seconds"] += time.perf_counter()-tick_optimizer
            step = offset//batch_size+1
            if args.benchmark or step == 1 or step % 10 == 0 or step == updates:
                n = window["rollouts"]
                record = dict(update=step, prompts=offset+len(group), grad_norm=norm,
                              peak_bytes=torch.cuda.max_memory_allocated(), learning_rate=schedule.get_last_lr()[0],
                              elapsed_seconds=time.perf_counter()-started,
                              **{key: value/n for key,value in window.items() if key not in ("rollouts","teacher_seconds")},
                              teacher_gpu_seconds=window["teacher_seconds"],
                              phase_seconds={key:v for key,v in window.items() if key.endswith("_seconds")},
                              counts={key:window[key] for key in ("rollouts","rule_probes","evidence_participating","verdict_participating","fallback")})
                record["samples_per_second"] = record["prompts"]/record["elapsed_seconds"]
                log.write(json.dumps(record, allow_nan=False)+"\n")
                print(json.dumps(record), flush=True)
                window.clear()
    if args.benchmark:
        print(f"BENCHMARK_END {time.time():.6f}", flush=True)
    if args.smoke or args.benchmark:
        return
    adapter = get_peft_model_state_dict(student, save_embedding_layers=False)
    if len(adapter) != len(parameters) or any(
            not key.endswith((".lora_A.weight", ".lora_B.weight")) for key in adapter):
        raise RuntimeError("Non-LoRA tensors in adapter")
    student.peft_config["default"].inference_mode = True
    student.peft_config["default"].save_pretrained(folder)
    temporary = folder / "adapter_model.tmp"
    save_file({key: tensor.detach().cpu().contiguous() for key, tensor in adapter.items()}, temporary,
              metadata={"format": "pt"})
    temporary.replace(folder / "adapter_model.safetensors")
    if args.arm == "teacher_sft":
        offline_path.unlink()



@torch.inference_mode()
def eval_adapter(protocol, folder, splits):
    from replay import metrics
    student = PeftModel.from_pretrained(protocol.model("2B"), folder, is_trainable=False).eval()
    if tuple(student.peft_config) != ("default",) or student.active_adapters != ["default"]:
        raise RuntimeError("Evaluation must attach exactly one adapter")
    if any(param.requires_grad for param in student.parameters()):
        raise RuntimeError("Evaluation must remain frozen")
    limit = json.loads((AUDIT / "frozen_training_config.json").read_text())["evidence_limit"]
    for split in ("dev_seen", "test_seen"):
        rows = splits[split]
        records = []
        for offset in range(0, len(rows), 12):
            local = rows[offset:offset+12]
            images = [protocol.image(r) for r in local]
            evidence = protocol.generate(student, protocol.evidence_batch(images), limit=limit)
            texts = [protocol.answer_text(text) for _, text, _ in evidence]
            for text in texts:
                protocol.verify_tokens(text)
            margins = protocol.decision(student, protocol.encode(images, texts)).double().diff(dim=-1).flatten().tolist()
            records.extend(dict(id=row["id"], label=row["label"], evidence=text, truncated=truncated,
                                probability=float(expit(margin)), prediction=int(margin>0))
                           for row, (_,text,truncated), margin in zip(local, evidence, margins, strict=True))
        write(folder / ("test_metrics.json" if split=="test_seen" else "dev_metrics.json"),
              metrics([r["label"] for r in records], [r["probability"] for r in records]))
        if split == "test_seen":
            (folder / "test_predictions.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--benchmark", type=int, default=0)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.evaluate:
        gate = ROOT / "results/evade_lora_seed_followups/stage_gate.json"
        stage_arms = {"opcd_full_segmented", "r2guard_opcd", "dat_opcd", "evade_decomp_opcd", "opcd_noisy_or"}
        if gate.is_file() and args.arm in stage_arms:
            import sys
            sys.path.insert(0, str(ROOT / "training/evade_rd_opcd"))
            from dev_only_eval import evaluate
            evaluate(OUTPUT / args.arm)
        else:
            eval_adapter(Protocol(), OUTPUT / args.arm, dataset()[1])
    else:
        train(args)

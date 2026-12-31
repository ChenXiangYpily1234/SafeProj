"""Publish HM dev_seen results without accessing any held-out examples."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from metrics import best_dev_threshold, binary_metrics


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results/hm_8row_seed42"
DEV = ROOT.parent / "datasets/hateful_memes/dev_seen.json"
WORKBOOK = ROOT / "new.xlsx"
STATIC = "HM_StaticReplay_Gate"
MAIN = "HM_Seed42_Dev_8行主表"
METHODS = {
    "teacher": "8B Teacher · Raw Overall",
    "zero_shot": "2B Student · Zero-Shot",
    "M01": "M01 · Vanilla OPCD（Raw Overall FKL）",
    "M02": "M02 · Noisy-OR + OPCD",
    "M03": "M03 · Product-AND + OPCD",
    "M04": "M04 · R²-Guard + OPCD（适配）",
    "M05": "M05 · Veto（适配）",
    "M06": "M06 · SAIP-OPCD",
}
KEYS = ("auroc", "ap", "macro_f1_at_0_5", "macro_f1_at_dev", "recall_at_5pct_fpr",
        "recall_at_10pct_fpr", "brier")
METRICS = dict(zip(KEYS, ("AUROC", "AP", "Macro-F1@0.5", "Macro-F1@t*",
                         "R@5% FPR", "R@10% FPR", "Brier"), strict=True))


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def bootstrap_scores(y, p, threshold, multiplicity):
    """One row per draw. Collapse tied scores before integrating ROC/PR."""
    order = np.argsort(-p, kind="stable")
    groups = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    w = multiplicity[:, order]
    pos = np.add.reduceat(w * y[order], groups, axis=1)
    neg = np.add.reduceat(w * (1 - y[order]), groups, axis=1)
    tp, fp = pos.cumsum(axis=1), neg.cumsum(axis=1)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    auc = ((tp - pos / 2) * neg).sum(axis=1) / (n0 * n1)
    ap = (pos * tp / np.maximum(tp + fp, 1)).sum(axis=1) / n1

    def recall(limit):
        return np.where(fp <= n0 * limit, tp, 0).max(axis=1) / n1

    def f1(t):
        yes = p >= t
        correct_pos = multiplicity[:, yes & (y == 1)].sum(axis=1)
        correct_neg = multiplicity[:, ~yes & (y == 0)].sum(axis=1)
        wrong = len(y) - correct_pos - correct_neg
        return correct_pos / (2 * correct_pos + wrong) + correct_neg / (2 * correct_neg + wrong)

    brier = (multiplicity * (p - y)**2).sum(axis=1) / len(y)
    return np.column_stack((auc, ap, f1(.5), f1(threshold), recall(.05), recall(.1), brier))


def compare(y, scores, results, thresholds, draws=2000):
    rng = np.random.default_rng(42)
    counts = np.zeros((draws + 1, len(y)), dtype=np.int32)
    counts[0] = 1
    for label in (0, 1):
        ids = np.flatnonzero(y == label)
        sample = rng.choice(ids, (draws, len(ids)), replace=True)
        np.add.at(counts[1:], (np.arange(draws)[:, None], sample), 1)

    def distribution(key):
        data = bootstrap_scores(y, scores[key], thresholds[key]["threshold"], counts)
        if not np.allclose(data[0], [results[key][k] for k in KEYS], atol=1e-12, rtol=0):
            raise ValueError(f"{key} bootstrap and point estimates disagree")
        return data

    comparisons = []
    if "M06" in scores:
        anchor = distribution("M06")
        for key in scores:
            if key in ("teacher", "M06"):
                continue
            diff = anchor - distribution(key)
            estimate, samples = diff[0], diff[1:]
            low, high = np.quantile(samples, [.025, .975], axis=0)
            p = (1 + (np.abs(samples - estimate) >= np.abs(estimate)).sum(axis=0)) / (draws + 1)
            for i, metric in enumerate(KEYS):
                comparisons.append(dict(baseline=key, metric=metric, delta=float(estimate[i]),
                                        ci_low=float(low[i]), ci_high=float(high[i]), p=float(p[i])))
    # Keep all six planned contrasts in the family, even if some baselines aborted.
    for metric in KEYS:
        group = sorted((c for c in comparisons if c["metric"] == metric), key=lambda c: c["p"])
        adjusted = 0.
        for i, c in enumerate(group):
            adjusted = min(1., max(adjusted, (6 - i) * c["p"]))
            c.update(p_holm=adjusted, significant=adjusted < .05)
    return dict(anchor="M06", difference="M06 minus baseline", seed=42, unit="image_id",
                split="dev_seen", replicates=draws if comparisons else 0, stratified_by="label",
                ci="percentile 95%", p="two-sided centered bootstrap with add-one correction",
                holm="per metric, six planned baselines, missing comparisons counted as p=1",
                thresholds="fixed Dev optima, conditional in-sample inference",
                complete=len(comparisons) == 6 * len(KEYS), comparisons=comparisons)


def collect(audit, smoke, cache_hours):
    dev_hash = sha(DEV)
    if dev_hash != audit["dev_file_sha256_actual"]:
        raise ValueError("Dev manifest changed")
    dev = read(DEV)
    ids = [row["id"] for row in dev]
    y = np.array([row["label"] for row in dev])
    if len(set(ids)) != 500 or len(ids) != 500 or set(y) != {0, 1}:
        raise ValueError("Invalid dev_seen manifest")
    results, scores, thresholds = {}, {}, {}
    locked_m06 = read(OUT / "static_replay.json").get("m06_locked_method")
    for key, name in METHODS.items():
        folder = OUT / key
        trained = key.startswith("M")
        train = read(folder / "train_summary.json")
        pilot = read(OUT / "smoke" / key / "train_summary.json") if trained else {}
        hours = train.get("gpu_hours") if trained else 0.
        cache = cache_hours if trained and key != "M01" else 0.
        display_name = (f"M06 · SAIP-OPCD · {locked_m06}" if key == "M06" and locked_m06 else name)
        row = results[key] = dict(method=display_name, status="待评测", updates=train.get("updates"),
                                  final_saturation=train.get("final_saturation"),
                                  initial_saturation=train.get("initial_saturation"),
                                  smoke_saturation=pilot.get("final_saturation"), smoke_gpu_hours=pilot.get("gpu_hours"),
                                  smoke_probe_loss_before=pilot.get("probe_loss_before"),
                                  smoke_probe_loss_after=pilot.get("probe_loss_after"),
                                  smoke_probe_loss_decreased=pilot.get("probe_loss_decreased"),
                                  guard_triggered=(train or pilot).get("guard_triggered"),
                                  cache_gpu_hours=cache, training_gpu_hours=hours,
                                  total_gpu_hours=cache + hours if hours is not None else None,
                                  smoke_passed=pilot.get("success"))
        if trained and not (train.get("success") and train.get("updates") == 67):
            if pilot:
                row["updates"] = train.get("updates", 0)
                log = OUT / "smoke" / key / "train_log.jsonl"
                if log.is_file():
                    row["smoke_last_batch"] = json.loads(log.read_text().splitlines()[-1])
            if train:
                row["status"] = "训练熔断" if train.get("guard_triggered") else "训练中止"
            elif pilot and not pilot.get("success"):
                row["status"] = "烟测中止"
            else:
                row["status"] = "未完成训练"
            row["reason"] = (train or pilot).get("reason")
            row["total_gpu_hours"] = None
            continue
        summary = read(folder / "dev_metrics.json")
        path = folder / "dev_predictions.jsonl"
        if not summary or not path.is_file():
            continue
        if (summary["split"] != "dev_seen" or summary["dev_split_sha256"] != dev_hash
                or summary["evaluator_sha256"] != smoke["evaluator_sha256"]
                or summary["protocol_sha256"] != smoke["protocol_sha256"]
                or not summary["fp32_output_head"] or not summary["fp32_yes_no_readout"]
                or summary["model"] != ("teacher" if key == "teacher" else "student")
                or bool(summary["adapter"]) != trained or summary["seed"] != 42
                or summary["smoke"] or summary["count"] != 500):
            raise ValueError(f"{key} evaluator or split differs from lock")
        if not summary["fp32_gate_passed"]:
            row["status"] = "评测精度未通过"
            continue
        records = [json.loads(line) for line in path.read_text().splitlines()]
        by_id = {r["image_id"]: r for r in records}
        if len(records) != len(by_id) or set(ids) != set(by_id):
            raise ValueError(f"{key} missing or duplicate Dev predictions")
        ordered = [by_id[i] for i in ids]
        if not np.array_equal(y, [r["label"] for r in ordered]):
            raise ValueError(f"{key} label mismatch")
        if any(r.get("decision_readout_dtype") != "float32" for r in ordered):
            raise ValueError(f"{key} non-FP32 decision readout")
        p = np.array([r["prob"] for r in ordered], dtype=float)
        z = np.array([r["logit_fp32"] for r in ordered], dtype=float)
        if not np.isfinite(z).all() or not np.allclose(p, np.exp(-np.logaddexp(0., -z)), atol=1e-12, rtol=0):
            raise ValueError(f"{key} nonfinite or inconsistent probabilities")
        scores[key] = p
        sat = (p * (1. - p)) < .001
        row["dev_saturation"] = dict(count=int(sat.sum()), rate=float(sat.mean()),
            yes=int(np.sum(sat & (p > .5))), no=int(np.sum(sat & (p < .5))),
            mean_logit=float(z.mean()), logit_quantiles=np.quantile(z,[.1,.5,.9]).tolist())
        metrics = binary_metrics(y, p)
        if any(abs(summary["metrics"][k] - metrics[k]) > 1e-12 for k in KEYS if k != "macro_f1_at_dev"):
            raise ValueError(f"{key} recalculated Dev metrics differ")
        thresholds[key] = dict(**best_dev_threshold(y, p), predictions_sha256=sha(path))
        row.update(metrics, status="完成", macro_f1_at_dev=thresholds[key]["macro_f1"],
                   threshold=thresholds[key]["threshold"], unique_logits=len(np.unique(z)),
                   unique_logit_ratio=len(np.unique(z)) / len(z),
                   quarter_grid_fraction=float(np.mean(np.abs(4*z - np.rint(4*z)) < 1e-7)),
                   evidence_truncation_rate=None if key == "teacher" else float(np.mean([r["is_truncated"] for r in ordered])),
                   empty_evidence_rate=None if key == "teacher" else float(np.mean([not r["evidence_text"].strip() for r in ordered])))
    frozen = OUT / "frozen_hm_dev_thresholds.json"
    old = read(frozen)
    metadata = dict(split="dev_seen", seed=42, dev_sha256=dev_hash,
                    evaluator_sha256=smoke["evaluator_sha256"], positive="p >= threshold",
                    selection="maximum Dev macro-F1, smallest threshold on ties")
    if old and (any(old[k] != v for k, v in metadata.items())
                or any(thresholds.get(k) != v for k, v in old["models"].items())):
        raise RuntimeError("Previously frozen Dev thresholds or their source changed")
    stats = compare(y, scores, results, thresholds)
    write(frozen, dict(**metadata, models=thresholds))
    write(OUT / "paired_bootstrap_holm.json", stats)
    write(OUT / "dev_metrics.json", dict(**metadata, complete=len(scores) == len(METHODS),
          phase2_gate="GO" if len(scores) == len(METHODS) else "NO-GO",
          guard="Nonfinite loss/logit/gradient immediately; preclip global grad norm >100 for 3 steps; saturation >min(s0+0.25,0.85) for 3 steps; p>0.99 or p<0.01 share >95% for 5 steps. No absolute 5% saturation stop.",
          cost_scope="Train cache + training loop. M02–M06 share one cache. Excludes smoke and evaluation.",
          models=results))
    return results, stats


def sheet(book, name, widths, freeze):
    position = book.index(book[name]) if name in book else None
    if position is not None:
        del book[name]
    ws = book.create_sheet(name, position)
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = freeze
    for i, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = width
    return ws


def row(ws, cells, *, header=False, percent=(), sci=(), highlight=False):
    ws.append(list(cells))
    n = ws.max_row
    bg = "295576" if header else "D8F4EB" if highlight else "EDF4FA" if n % 2 else "FAFCFE"
    ws.row_dimensions[n].height = 30 if header else 25
    for cell in ws[n]:
        cell.fill = PatternFill("solid", fgColor=bg)
        cell.font = Font(name="Calibri", size=11, bold=header or highlight, color="FFFFFF" if header else "16354A")
        cell.alignment = Alignment(vertical="center", wrap_text=True)
        if isinstance(cell.value, float):
            cell.number_format = ("0.00%" if cell.column in percent else
                                  "0.000E+00" if cell.column in sci else "0.0000")


def note(ws, text, *, title=False):
    n = ws.max_row + 1 if ws["A1"].value is not None else 1
    ws.merge_cells(start_row=n, start_column=1, end_row=n, end_column=8)
    c = ws.cell(n, 1, text)
    c.font = Font(name="Calibri", size=12 if title else 11, bold=title, color="FFFFFF" if title else "194561")
    c.fill = PatternFill("solid", fgColor="114B4C" if title else "E1F4F3")
    c.alignment = Alignment(vertical="center", wrap_text=True)
    ws.row_dimensions[n].height = 32


def state(passed):
    return {True: "通过", False: "未通过", None: "待核验"}[passed]


def static_sheet(book, audit, smoke, caches, math, replay, gate):
    ws = sheet(book, STATIC, [42, 16, 15, 15, 15, 17, 17, 17], "B4")
    note(ws, f"Hateful Memes   /   教师静态回放     ·     {gate}     ·     dev_seen     ·     Test 封存", title=True)
    note(ws, f"切分隔离{state(audit['gate_passed'])}。训练和开发集已逐图核验。封存集仅依据锁定清单的汇总和哈希集合核对，未打开样本。")
    row(ws, ["切分", "图片数", "正样本", "负样本", "正样本比例", "负样本比例"], header=True)
    for key, s in audit["split_metadata"].items():
        row(ws, [key, s["count"], s["positive"], s["negative"], s["positive_rate"],
                 s["negative"] / s["count"]], percent=(5, 6))
    row(ws, ["切分对", "ID 交集", "图像哈希交集", "用途"], header=True)
    for pair, d in audit["overlap_counts"].items():
        row(ws, [pair, d["image_id_intersection"], d["image_sha256_intersection"],
                 "排除" if "dev_unseen" in pair else "隔离检查"])
    note(ws, "FP32 双候选读出   /   唯一比例 ≥ 90%，落在 0.25 网格上的比例 < 1%", title=True)
    row(ws, ["来源", "图片数", "唯一数", "唯一比例", "网格占比", "精度检查", "GPU-h"], header=True)
    if smoke:
        row(ws, ["2B Zero-Shot 烟测", smoke["count"], smoke["unique_logits"], smoke["unique_logit_ratio"],
                 smoke["quarter_grid_fraction"], state(smoke.get("fp32_gate_passed"))], percent=(4, 5))
    for split, data in caches.items():
        if not data:
            row(ws, [split, "待核验"])
            continue
        for k in ("z_Y", "z_A", "z_P"):
            row(ws, [f"8B {split}   /   {k}", data["count"], data["unique_logits"][k],
                     data["unique_logit_ratio"][k], data["quarter_grid_fraction"][k],
                     state(data["fp32_cache_gate_passed"]),
                     data["timing"]["gpu_hours_sum"] if k == "z_Y" else None], percent=(4, 5))
    note(ws, "每个切分仅列一次三项探针合计成本。训练缓存计入学生模型的独立成本，Dev 回放不计入。")
    note(ws, f"必要条件投影数值核验   /   {state(math.get('passed'))}   ·   抽检 {math.get('samples_compared', '—')} 张   ·   误差上限 1e−12", title=True)
    row(ws, ["α", "原始概率误差", "原始 z 误差", "精修概率误差", "精修 z 误差", "KKT 残差", "温度等变误差"], header=True)
    for alpha, d in math.get("by_alpha", {}).items():
        row(ws, [alpha, d["max_abs_probability_error_before_refinement"], d["max_abs_logit_error_before_refinement"],
                 d["max_abs_probability_error"], d["max_abs_logit_error"], d["max_kkt_residual"],
                 d["temperature_equivariance_max_abs_error"]], sci=range(2, 8))
    note(ws, "数值解采用 SLSQP 求解对偶问题，再用 KKT 互补条件提高精度。各项均为最大绝对误差。")
    if replay:
        note(ws, f"教师静态回放   /   T = {replay['temperature']}   ·   锁定 α = {replay['locked_alpha']}   ·   原始违约 {replay['violation_count']}/{replay['n']}（{replay['necessary_condition_violation_rate']:.2%}）", title=True)
        row(ws, ["方法", "AUROC ↑", "AP ↑", "R@5% ↑", "R@10% ↑", "Brier ↓", "ECE ↓"], header=True)
        for method in replay["methods"]:
            name = method["method"].strip()
            row(ws, [name, method["auroc"], method["ap"], method["recall_at_5pct_fpr"],
                     method["recall_at_10pct_fpr"], method["brier"], method["ece_15_equal_width"]],
                percent=(4, 5), highlight=name.endswith(f"alpha={replay['locked_alpha']:.2f}"))
        row(ws, ["α", "无冲突", "激活一条", "激活两条", "平均 Δz", "平均 |Δz|", "可行比例"], header=True)
        for alpha, d in replay["projection_active_set"].items():
            row(ws, [alpha, d["active_none"], d["active_one"], d["active_both"], d["mean_task_logit_shift"],
                     d["mean_abs_task_logit_shift"], d["feasible_rate"]], percent=(7,))
        spec = replay.get("gate_definition") or read(OUT / "gate_protocol.json")
        note(ws, f"静态回放门控{state(replay['gate_passed'])}    ·    {spec.get('rule', '')}")
        prompt_check=replay.get("prompt_audit",{})
        if prompt_check:
            note(ws,"缓存提示词核查   /   P-only 是否含攻击或仇恨语义",title=True)
            row(ws,["字段","内容"],header=True)
            for key in ("Y","A","P"):
                row(ws,[f"z_{key} prompt",prompt_check["cached_prompt_text"][key]])
            row(ws,["P 语义命中词","; ".join(prompt_check["P_probe_attack_or_hate_terms"])])
            note(ws,prompt_check["assessment"]+" 本轮只用已有缓存，未重新生成教师分数。")
        if replay.get("upper_violation_rate") is not None:
            row(ws,["双向违约","样本数","比例"],header=True)
            row(ws,["上溢：qY > min(qA,qP)",replay["upper_violation_count"],replay["upper_violation_rate"]],percent=(3,))
            row(ws,["下溢：qY < min(qA,qP)",replay["lower_violation_count"],replay["lower_violation_rate"]],percent=(3,))
        if replay.get("logit_class_statistics"):
            row(ws,["标签","logit","均值","P10","P50","P90"],header=True)
            for cls, fields in replay["logit_class_statistics"].items():
                for field, values in fields.items():
                    row(ws,[cls,field,values["mean"],*values["p10_p50_p90"]])
        if replay.get("bwip_and_math_check"):
            math=replay["bwip_and_math_check"]
            note(ws,f"BWIP-AND 数值验真{state(math['passed'])}  ·  {math['method']}  ·  抽检 {math['inputs']}  ·  T={math['temperature']}",title=True)
            row(ws,["α","最大 |Δz|","平均 |Δz|","温度等变误差","通过"],header=True)
            for alpha,d in math["by_alpha"].items():
                row(ws,[alpha,d["max_abs_logit_error"],d["mean_abs_logit_error"],d["max_temperature_equivariance_error"],state(d["passed"])],sci=(2,3,4))
            row(ws,["BWIP-AND α", "单约束池化", "双约束池化", "平均 Δz", "平均 |Δz|", "可行比例"],header=True)
            for alpha,d in replay.get("bwip_and_active_set",{}).items():
                row(ws,[alpha,d["pool_one"],d["pool_both"],d["mean_task_logit_shift"],d["mean_abs_task_logit_shift"],d["feasible_rate"]],percent=(6,))
            gate=replay.get("m06_comparison",{})
            note(ws,f"M06 锁定为 {replay.get('m06_locked_method')}。{replay.get('m06_lock_reason')}。BWIP-AND 相对单向 SAIP 的 AUROC Δ={gate.get('bwip_and_auroc_delta',float('nan')):.4f}，R@5% Δ={gate.get('bwip_and_r5_delta',float('nan')):.4f}，Brier Δ={gate.get('bwip_and_brier_delta',float('nan')):.4f}。")
        if replay.get("delta_vs_baselines"):
            row(ws, ["锁定 α 的 SAIP − 对照", "Δ AUROC", "Δ AP", "Δ R@5%", "Δ R@10%", "Δ Brier", "Δ ECE"], header=True)
            for name, d in replay["delta_vs_baselines"].items():
                row(ws, [name, d["auroc"], d["ap"], d["recall_at_5pct_fpr"], d["recall_at_10pct_fpr"],
                         d["brier"], d["ece_15_equal_width"]], percent=(4, 5))
            note(ws, f"AUROC 高于 Raw Overall    {state(replay['positive_gain_vs_raw'])}      ·      "
                     f"与 Noisy-OR 的差值大于 −{spec['noisy_or_clear_lag']}    {state(not replay['clearly_worse_than_noisy_or'])}")
        if spec.get("r2guard"):
            note(ws, "R²-Guard    " + spec["r2guard"])
    note(ws, "清单、评测脚本与缓存   /   SHA256", title=True)
    note(ws, "manifest.json    " + audit["manifest_sha256"])
    for split, data in audit["split_metadata"].items():
        note(ws, f"{split}    {data['split_file_sha256_from_pinned_manifest']}")
    if smoke:
        note(ws, f"training/hm_saip_opcd/evaluate_hm_8gpu_fp32.py    {smoke['evaluator_sha256']}")
        note(ws, f"training/hm_saip_opcd/protocol.py    {smoke['protocol_sha256']}")
    for split, d in caches.items():
        if d:
            note(ws, f"{split} scores.jsonl    {d['merged_sha256']}")


def dev_sheet(book, results, stats, gate):
    ws = sheet(book, MAIN, [34, 20, 14, 14, 15, 15, 14, 14, 14, 14, 15], "C4")
    total = sum(r["status"] == "完成" for r in results.values())
    outcome = "通过" if total == 8 else "未通过" if any(r.get("guard_triggered") for r in results.values()) else "未完成"
    note(ws, f"Hateful Memes   /   seed 42     ·     静态回放 {gate}     ·     训练门控{outcome}     ·     Dev 完成 {total}/8", title=True)
    note(ws, "仅 dev_seen。预测为正的条件是 p ≥ t。t* 在同一 Dev 上最大化 Macro-F1，平局取最小阈值。Test 继续封存。")
    row(ws, ["模型", "状态", *METRICS.values(), "ECE ↓", "t*"], header=True)
    for k, name in METHODS.items():
        d = results.get(k, {})
        name = d.get("method", name)
        status = d.get("status", "未启动（门控）" if gate != "GO" else "待执行")
        row(ws, [name, status, *(d.get(m) for m in KEYS), d.get("ece_15_equal_width"), d.get("threshold")],
            percent=(7, 8), highlight=k == "M06")
    note(ws, "FP32 读出与证据审计   /   8B 教师直接输出裁决，证据列不适用。分数越低越好的指标为 Brier 和 ECE。", title=True)
    row(ws, ["模型", "唯一 logit 数", "唯一比例", "网格占比", "截断率", "空证据率"], header=True)
    for k, name in METHODS.items():
        d = results.get(k, {})
        name = d.get("method", name)
        row(ws, [name, d.get("unique_logits"), d.get("unique_logit_ratio"), d.get("quarter_grid_fraction"),
                 d.get("evidence_truncation_rate"), d.get("empty_evidence_rate")], percent=range(3, 7))
    note(ws, "独立训练成本   /   GPU-hours   ·   M02–M06 共享一份训练缓存。各行按独立运行计费，合计时缓存只计一次。", title=True)
    row(ws, ["模型", "两步烟测", "更新步数", "起始饱和率", "结束饱和率", "缓存", "训练", "独立合计", "烟测饱和率", "烟测 loss 前", "烟测 loss 后", "烟测成本"], header=True)
    for k, name in METHODS.items():
        d = results.get(k, {})
        name = d.get("method", name)
        row(ws, [name, state(d.get("smoke_passed")) if k.startswith("M") else "不适用",
                 d.get("updates"), d.get("initial_saturation"), d.get("final_saturation"), d.get("cache_gpu_hours"),
                 d.get("training_gpu_hours"), d.get("total_gpu_hours"),
                 d.get("smoke_saturation"), d.get("smoke_probe_loss_before"),d.get("smoke_probe_loss_after"),d.get("smoke_gpu_hours")], percent=(4,5,9))
        if d.get("reason"):
            note(ws, f"{k}    {d['reason']}")
    note(ws, "独立合计只包含实际训练循环与离线训练缓存。烟测成本单列，评测不计。空白表示尚无结果或不适用。")
    if any("smoke_last_batch" in d for d in results.values()):
        note(ws, "烟测日志   /   每步在更新前检查。饱和率按 p(1−p) < 0.001 记录；停止条件使用相对基座增幅和连续单方向坍缩门槛。", title=True)
        row(ws, ["模型","尝试步","轨迹数","饱和条数","饱和率","平均 logit","Loss","梯度范数","截断率","空证据率","已更新"],header=True)
        for key, d in results.items():
            b = d.get("smoke_last_batch")
            if b:
                row(ws, [METHODS[key], b["step"], b["rollouts"],
                         round(b["rollouts"]*b["saturation"]) if b["saturation"] is not None else None,
                         b["saturation"], b["mean_student_logit"], b["loss"], b["gradient_norm"],
                         b["truncation"], b["empty_evidence"], "是" if b["updated"] else "否"], percent=(5,9,10))
        note(ws, "基座与可用模型的 Dev 饱和方向   /   使用相同的逐图饱和定义。Dev 为确定性推理，训练为每图 4 条采样。", title=True)
        row(ws, ["模型","饱和数","饱和率","偏 Yes","偏 No","均值 z","P10","P50","P90"], header=True)
        for key, d in results.items():
            b = d.get("dev_saturation")
            if b:
                row(ws, [METHODS[key], b["count"], b["rate"], b["yes"], b["no"], b["mean_logit"],
                         *b["logit_quantiles"]], percent=(3,))
    note(ws, "配对检验   /   Δ = M06 − 对照   ·   按标签分层，以图片为单位重采样   ·   每项指标单独校正 6 组比较", title=True)
    if not stats.get("comparisons"):
        note(ws, "尚无可配对的完整预测，未执行配对检验。")
        return
    note(ws, "2,000 次配对 bootstrap，seed 42，95% 百分位区间。双侧 p 值由中心化重采样计算。t* 固定，区间不含选阈值的不确定性。")
    row(ws, ["对照", "指标", "Δ", "95% 下界", "95% 上界", "双侧 p", "Holm p", "校正 p < .05"], header=True)
    for c in stats["comparisons"]:
        row(ws, [METHODS[c["baseline"]], METRICS[c["metric"]], c["delta"], c["ci_low"], c["ci_high"],
                 c["p"], c["p_holm"], "是" if c["significant"] else "否"], highlight=c["significant"])


def publish(mode):
    audit = read(OUT / "split_isolation.json")
    smoke = read(OUT / "smoke_fp32_locked/dev_metrics.json")
    caches = {k: read(OUT / "teacher_cache" / k / "cache_summary.json") for k in ("train", "dev_seen")}
    math = read(OUT / "projection_math_check.json")
    replay = read(OUT / "static_replay.json")
    checks = [audit["gate_passed"], smoke.get("fp32_gate_passed"), math.get("passed"), replay.get("gate_passed"),
              *(d.get("fp32_cache_gate_passed") for d in caches.values())]
    gate = "NO-GO" if False in checks else "GO" if all(checks) else "待核验"
    if mode == "final":
        if gate != "GO":
            raise RuntimeError("Phase 1 has not passed. Use static to publish the gate status.")
        results, stats = collect(audit, smoke, caches["train"]["timing"]["gpu_hours_sum"])
    elif gate == "GO":
        results, stats = read(OUT / "dev_metrics.json").get("models", {}), read(OUT / "paired_bootstrap_holm.json")
    else:
        results, stats = {}, {}
    original = sha(WORKBOOK)
    book = load_workbook(WORKBOOK, rich_text=True)
    other = [n for n in book.sheetnames if n not in (STATIC, MAIN)]
    static_sheet(book, audit, smoke, caches, math, replay, gate)
    dev_sheet(book, results, stats, gate)
    backup = OUT / f"new.before_hm_{original[:12]}.xlsx"
    if not backup.exists():
        shutil.copy2(WORKBOOK, backup)
    if sha(backup) != original:
        raise RuntimeError("Backup verification failed")
    with NamedTemporaryFile(suffix=".xlsx", dir=WORKBOOK.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        book.save(temp)
        verified = load_workbook(temp, read_only=True)
        try:
            if verified.sheetnames != book.sheetnames or [n for n in verified.sheetnames if n not in (STATIC, MAIN)] != other:
                raise RuntimeError("Workbook sheet list changed")
        finally:
            verified.close()
        if sha(WORKBOOK) != original:
            raise RuntimeError("Workbook modified concurrently. Rerun report.")
        shutil.copymode(WORKBOOK, temp)
        temp.replace(WORKBOOK)
    finally:
        temp.unlink(missing_ok=True)
    print(json.dumps(dict(mode=mode, gate=gate, backup=str(backup), workbook=str(WORKBOOK),
                          completed=[k for k, v in results.items() if v["status"] == "完成"],
                          contrasts=len(stats.get("comparisons", [])))))


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError('HM reporting requires CUDA_VISIBLE_DEVICES=""')
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("static", "final"))
    with (OUT / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        publish(parser.parse_args().mode)

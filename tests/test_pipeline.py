"""Local CPU integration. Tiny random Qwen instances live only in pytest's temp directory."""

import json
import math

import pytest

from safeproj.__main__ import parser, run

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")


def tiny_checkpoint(path, vision):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        Qwen2TokenizerFast,
        Qwen2VLImageProcessor,
        Qwen3Config,
        Qwen3ForCausalLM,
        Qwen3VLConfig,
        Qwen3VLForConditionalGeneration,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    torch.manual_seed(5)
    special = [
        "<pad>",
        "<unk>",
        "<eos>",
        "<think>",
        "</think>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|video_pad|>",
    ]
    vocab = special + ["Yes", "No", "a", "b", "Step", "1", "2", "3", "."]
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    template = """{% for m in messages %}{% if m.content is string %}{{ m.content }}
{% else %}{% for p in m.content %}{% if p.type == 'image' -%}
<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ p.text }}{% endif %}{% endfor %}
{% endif %}{% endfor %} assistant {{ ' ' }}"""
    tok = Qwen2TokenizerFast(
        tokenizer_object=raw,
        pad_token="<pad>",
        unk_token="<unk>",
        eos_token="<eos>",
        additional_special_tokens=special[3:],
        chat_template=template,
    )
    cfg = dict(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=48,
        head_dim=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    if vision:
        proc = Qwen3VLProcessor(
            Qwen2VLImageProcessor(patch_size=16),
            tok,
            Qwen3VLVideoProcessor(),
            chat_template=template,
        )
        cfg["rope_scaling"] = {"rope_type": "default", "mrope_section": [2, 3, 3]}
        vc = dict(
            depth=1,
            hidden_size=32,
            intermediate_size=48,
            num_heads=2,
            out_hidden_size=32,
            num_position_embeddings=16,
            deepstack_visual_indexes=[],
        )
        model = Qwen3VLForConditionalGeneration(
            Qwen3VLConfig(
                text_config=cfg,
                vision_config=vc,
                vision_start_token_id=5,
                image_token_id=6,
                vision_end_token_id=7,
                video_token_id=8,
            )
        )
    else:
        proc = tok
        model = Qwen3ForCausalLM(Qwen3Config(**cfg))
    model.save_pretrained(path)
    proc.save_pretrained(path)


def invoke(*args):
    return run(parser().parse_args([str(x) for x in args]))


@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("task,count", [("math", 2), ("hm", 1), ("evade", 24)])
def test_cache_training_and_rule_free_prediction(tmp_path, task, count, online):
    from PIL import Image
    from safetensors.torch import load_file

    torch.set_num_threads(1)
    model = tmp_path / "base"
    tiny_checkpoint(model, task != "math")
    common = ("--task", task, "--model", model, "--device", "cpu")
    rules = tmp_path / "rules.txt"
    rules.write_text("".join(f"{chr(65 + i)}. rule\n" for i in range(24)))
    probe = ["--rules", rules] if task == "evade" else []
    if task == "math":
        probe = ["--budget", 2, 1]
    for split in ("train", "dev", "test"):
        rows = []
        for i in range(2):
            uid = split + str(i)
            row = {"id": uid}
            if split != "train":
                row["label"] = i
            if task == "math":
                row.update(problem="a", steps=["1", str(2 + i)])
            else:
                Image.new("RGB", (32, 32), (i * 200, 10, 30)).save(tmp_path / f"{uid}.png")
                row.update(image=f"{uid}.png")
            rows.append(row)
        path = tmp_path / f"{split}.json"
        path.write_text(json.dumps(rows))
        if split != "test":
            cache = tmp_path / f"{split}.jsonl"
            invoke("cache", *common, "--input", path, "--out", cache, *probe)
            margins = [json.loads(line) for line in cache.read_text().splitlines()]
            assert [r["id"] for r in margins] == [r["id"] for r in rows]
            assert all(
                len(r["z_rules"]) == count and math.isfinite(r["z_overall"]) for r in margins
            )
    targets = tmp_path / "targets.json"
    invoke(
        "compile",
        "--task",
        task,
        "--train",
        tmp_path / "train.jsonl",
        "--dev",
        tmp_path / "dev.jsonl",
        "--out",
        targets,
    )
    online_args = []
    if online:
        online_args = ["--opcd-teacher", model, "--kl-trust", "--max-evidence-tokens", 2]
        if task == "evade":
            online_args.extend(probe)
    else:
        rules.unlink()
    folder = tmp_path / "student"
    summary = invoke(
        "train",
        *common,
        "--train",
        tmp_path / "train.json",
        "--dev",
        tmp_path / "dev.json",
        "--targets",
        targets,
        "--out",
        folder,
        "--micro-batch",
        1,
        "--batch-size",
        2,
        "--epochs",
        1,
        *online_args,
    )
    rules.unlink(missing_ok=True)
    assert summary["rollouts"] == (4 if online else 0)
    assert summary["updates"] == summary["best_step"] == 1
    weights = load_file(folder / "adapter" / "adapter_model.safetensors")
    assert len(weights) == 14 and not any("visual" in k for k in weights)
    assert any(v.any() for k, v in weights.items() if "lora_B" in k)
    test = tmp_path / "predictions.jsonl"
    invoke(
        "predict",
        *common,
        "--input",
        tmp_path / "test.json",
        "--adapter",
        folder / "adapter",
        "--out",
        test,
    )
    m = invoke("evaluate", "--dev", folder / "dev.jsonl", "--test", test, "--targets", targets)
    assert m["n"] == 2
    assert 0 < m["brier"] < 1
    assert m["dev_risk"]["student"] == pytest.approx(m["brier"], abs=1e-6)


@pytest.mark.parametrize(
    "mode",
    [
        "raw",
        "half",
        "full",
        "veto-raw",
        "csd",
        "amid",
        "aed",
        "r2-guard",
        "min-step",
        "product-and",
        "vanilla-opcd",
        "safeproj-opcd",
    ],
)
def test_optimizes_actual_adapters_for_each_recipe(tmp_path, mode):
    from safetensors.torch import load_file

    torch.set_num_threads(1)
    model = tmp_path / "student"
    tiny_checkpoint(model, False)
    for split in ("train", "dev"):
        rows = [
            dict(id=split + str(j), problem="a", steps=["1"], z_overall=5.0, z_rules=[-1.0, -5.0])
            for j in range(2)
        ]
        if split == "dev":
            for j, r in enumerate(rows):
                r["label"] = j
        (tmp_path / (split + ".json")).write_text(json.dumps(rows))
    tr, dev = tmp_path / "train.json", tmp_path / "dev.json"
    target = tmp_path / "targets.json"
    method = {"vanilla-opcd": "raw", "safeproj-opcd": "full"}.get(mode, mode)
    invoke(
        "compile", "--task", "math", "--train", tr, "--dev", dev, "--mode", method, "--out", target
    )
    options = (
        ["--opcd-teacher", model, "--max-evidence-tokens", "2"] if mode.endswith("opcd") else []
    )
    result = invoke(
        "train",
        "--task",
        "math",
        "--device",
        "cpu",
        "--model",
        model,
        "--train",
        tr,
        "--dev",
        dev,
        "--targets",
        target,
        "--epochs",
        "1",
        "--out",
        tmp_path / "run",
        *options,
    )
    assert result["updates"] == 1 and result["mode"] == method
    assert result["rollouts"] == (4 if options else 0)
    weights = load_file(tmp_path / "run/adapter/adapter_model.safetensors")
    assert any(t.abs().sum() > 0 for k, t in weights.items() if "lora_B" in k)


@pytest.mark.parametrize("task", ["hm", "evade", "math"])
def test_figure5_vanilla_and_hm_extended_cache(tmp_path, task):
    from PIL import Image

    model = tmp_path / "base"
    tiny_checkpoint(model, task != "math")
    rules = tmp_path / "rules.txt"
    rules.write_text("".join(chr(i + 65) + ". rule\n" for i in range(24)))
    common = ("--task", task, "--model", model, "--device", "cpu")
    options = (
        ["--rules", rules]
        if task == "evade"
        else ["--hm-baselines"]
        if task == "hm"
        else ["--budget", 1, 1]
    )
    for split in ("train", "dev"):
        rows = []
        for i in range(2):
            uid = split + str(i)
            r = dict(id=uid, label=i, problem="a", steps=["1"], image=uid + ".png")
            Image.new("RGB", (32, 32), (12, i * 100, 12)).save(tmp_path / r["image"])
            rows.append(r)
        path = tmp_path / (split + ".json")
        path.write_text(json.dumps(rows))
        invoke(
            "cache",
            *common,
            "--input",
            path,
            "--out",
            tmp_path / (split + ".jsonl"),
            "--purpose",
            "opcd",
            *options,
        )
    if task == "hm":
        m = json.loads((tmp_path / "train.jsonl").read_text().splitlines()[0])
        assert {"z_attack", "z_protected"} <= set(m)
    targets = tmp_path / "targets.json"
    invoke(
        "compile",
        "--task",
        task,
        "--mode",
        "raw",
        "--train",
        tmp_path / "train.jsonl",
        "--dev",
        tmp_path / "dev.jsonl",
        "--out",
        targets,
    )
    report = invoke(
        "train",
        *common,
        "--train",
        tmp_path / "train.json",
        "--dev",
        tmp_path / "dev.json",
        "--targets",
        targets,
        "--opcd-teacher",
        model,
        "--vanilla-opcd",
        "--rules",
        rules,
        "--max-evidence-tokens",
        2,
        "--epochs",
        1,
        "--out",
        tmp_path / "out",
    )
    assert report["rollouts"] == 4 and report["vanilla_opcd"] and report["updates"] == 1


def test_suite_writes_study_layout(tmp_path):
    model = tmp_path / "base"
    tiny_checkpoint(model, False)
    for split in ["train", "dev", "test"]:
        rows = [
            dict(
                id=split + str(i),
                problem="a",
                steps=["1"],
                z_overall=3 + i,
                z_rules=[-1],
                label=i,
                problem_id=str(i),
            )
            for i in range(2)
        ]
        (tmp_path / (split + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
    root = tmp_path / "runs"
    invoke(
        "suite",
        "--task",
        "math",
        "--train",
        tmp_path / "train.jsonl",
        "--dev",
        tmp_path / "dev.jsonl",
        "--test",
        tmp_path / "test.jsonl",
        "--cache",
        tmp_path,
        "--student",
        model,
        "--teacher",
        model,
        "--device",
        "cpu",
        "--seeds",
        42,
        "--methods",
        "raw",
        "tier",
        "zero-shot",
        "teacher",
        "--epochs",
        1,
        "--out",
        root,
    )
    report = invoke(
        "study",
        "--task",
        "math",
        "--methods",
        "raw",
        "tier",
        "--root",
        root,
        "--seeds",
        42,
        "--out",
        tmp_path / "study.json",
        "--draws",
        10,
    )
    assert report["paired"][0]["valid"] == 10
    assert (root / "teacher/42/test.jsonl").is_file()
    assert (root / "zero-shot/42/dev.jsonl").is_file()


def test_llama_verification_has_no_qwen_thinking_token(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    from safeproj.model import Verifier, encode
    from safeproj.train import adapt

    base = tmp_path / "llama"
    tiny_checkpoint(base, False)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=17,
            hidden_size=32,
            intermediate_size=48,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=1,
            pad_token_id=0,
            eos_token_id=2,
            bos_token_id=1,
        )
    )
    model.save_pretrained(base)
    v = Verifier("math", base, "cpu")
    row = dict(problem="a", steps=["1"])
    assert encode(v.tokenizer, "<think>")[0] not in v.math_sequence(row)
    assert len(v.probe(row, tmp_path, None, [1, 1])) == 2
    v.model = adapt(v.model)
    assert v.student([row], tmp_path).requires_grad


def test_qwen25vl_transfer_margin(tmp_path):
    from PIL import Image
    from transformers import (
        AutoTokenizer,
        Qwen2_5_VLConfig,
        Qwen2_5_VLForConditionalGeneration,
        Qwen2_5_VLProcessor,
        Qwen2VLImageProcessor,
        Qwen2VLVideoProcessor,
    )

    from safeproj.model import Verifier
    from safeproj.train import adapt

    root = tmp_path / "base"
    tiny_checkpoint(root, False)
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    proc = Qwen2_5_VLProcessor(
        Qwen2VLImageProcessor(patch_size=14),
        tok,
        Qwen2VLVideoProcessor(),
        chat_template=tok.chat_template,
    )
    proc.save_pretrained(root)
    text = dict(
        vocab_size=17,
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=1,
        pad_token_id=0,
        eos_token_id=2,
        rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3]},
    )
    vision = dict(
        depth=1,
        hidden_size=32,
        num_heads=2,
        out_hidden_size=32,
        intermediate_size=48,
        fullatt_block_indexes=[0],
    )
    config = Qwen2_5_VLConfig(
        text_config=text,
        vision_config=vision,
        vision_start_token_id=5,
        image_token_id=6,
        vision_end_token_id=7,
        video_token_id=8,
    )
    Qwen2_5_VLForConditionalGeneration(config).save_pretrained(root)
    Image.new("RGB", (28, 28)).save(tmp_path / "x.png")
    v = Verifier("evade", root, "cpu")
    v.model = adapt(v.model)
    assert v.student([{"image": "x.png"}], tmp_path).requires_grad


@pytest.mark.parametrize("task", ["math", "evade"])
def test_small_kv_profile_and_one_pass_latency(tmp_path, task):
    from PIL import Image

    model = tmp_path / "base"
    tiny_checkpoint(model, task != "math")
    Image.new("RGB", (32, 32)).save(tmp_path / "x.png")
    rules = tmp_path / "rules.txt"
    rules.write_text("".join(chr(65 + i) + ". rule\n" for i in range(24)))
    src = tmp_path / "inputs.json"
    src.write_text(json.dumps([dict(id="a", problem="a", steps=["1"], image="x.png")]))
    common = [
        "profile",
        "--task",
        task,
        "--input",
        src,
        "--model",
        model,
        "--device",
        "cpu",
        "--samples",
        1,
        "--warmup",
        0,
    ]
    result = invoke(
        *common, "--kind", "prefix", "--rules", rules, "--out", tmp_path / "prefix.json"
    )
    assert result["branches"] == 25 and result["max_logit_drift"] < 1e-4
    result = invoke(*common, "--kind", "latency", "--out", tmp_path / "timing.json")
    assert result["samples"] == 1 and result["mean_ms"] > 0 and result["peak_gb"] is None


def test_generate_shared_candidate_pool(tmp_path):
    model = tmp_path / "base"
    tiny_checkpoint(model, False)
    src = tmp_path / "questions.json"
    src.write_text(json.dumps([dict(problem="a")]))
    result = invoke(
        "candidates",
        "--math500",
        src,
        "--model",
        model,
        "--device",
        "cpu",
        "--max-tokens",
        2,
        "--out",
        tmp_path / "pool.jsonl",
    )
    assert result["candidates"] == 8
    assert len(json.loads((tmp_path / "pool.jsonl").read_text())["candidates"]) == 8


def test_evade_guard_rollouts_and_historical_training(tmp_path):
    """Exercise the two distinct EVADE protocols on random local weights."""
    from PIL import Image
    from safetensors.torch import load_file

    torch.set_num_threads(1)
    model = tmp_path / "base"
    tiny_checkpoint(model, True)
    policy = tmp_path / "rules.txt"
    policy.write_text("".join(f"{chr(65 + i)}. rule\n" for i in range(24)))
    paths = {}
    for split in ("train", "dev", "test"):
        rows = []
        for i in range(2):
            uid = f"{split}-{i}"
            image = f"{uid}.png"
            Image.new("RGB", (32, 32), (i * 150, 10, 20)).save(tmp_path / image)
            r = dict(id=uid, image=image)
            if split != "train":
                r["label"] = i
            rows.append(r)
        paths[split] = tmp_path / f"{split}.json"
        paths[split].write_text(json.dumps(rows))
    train = tmp_path / "train-cache.jsonl"
    invoke(
        "cache",
        "--task",
        "evade",
        "--model",
        model,
        "--device",
        "cpu",
        "--rules",
        policy,
        "--input",
        paths["train"],
        "--out",
        train,
    )
    guard = tmp_path / "guard.json"
    probes = tmp_path / "probes.jsonl"
    invoke(
        "fit-guard",
        "--student",
        model,
        "--teacher",
        model,
        "--rules",
        policy,
        "--device",
        "cpu",
        "--dev",
        paths["dev"],
        "--count",
        2,
        "--max-evidence-tokens",
        1,
        "--save-probes",
        probes,
        "--out",
        guard,
    )
    assert len(json.loads(guard.read_text())) == 24
    matched = tmp_path / "matched.json"
    invoke("fit-guard", "--matched", probes, "--dev", paths["dev"], "--count", 2, "--out", matched)
    assert json.loads(matched.read_text()) == pytest.approx(json.loads(guard.read_text()))
    root = tmp_path / "trial"
    invoke(
        "historical-evade",
        "--student",
        model,
        "--train",
        paths["train"],
        "--cache",
        train,
        "--dev",
        paths["dev"],
        "--test",
        paths["test"],
        "--device",
        "cpu",
        "--seeds",
        41,
        "--steps",
        1,
        "--max-evidence-tokens",
        1,
        "--out",
        root,
    )
    for method in ("max-rule", "trust-bce"):
        adapter = root / method / "41" / "adapter" / "adapter_model.safetensors"
        assert any("lora_B" in k and v.count_nonzero() for k, v in load_file(adapter).items())
    stats = invoke(
        "study",
        "--task",
        "evade",
        "--methods",
        "max-rule",
        "trust-bce",
        "--root",
        root,
        "--seeds",
        41,
        "--reference",
        "trust-bce",
        "--draws",
        0,
        "--out",
        tmp_path / "historical.json",
    )
    assert "trust-bce" in stats["methods"]

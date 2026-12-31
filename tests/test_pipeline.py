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

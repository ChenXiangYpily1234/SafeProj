"""Additional model backends for the cross-family Direct-KD experiments."""

import torch
from transformers import AutoModel, AutoTokenizer

from . import prompts


def llama_sequence(v, row, probe, budget):
    """Llama uses a separate verdict turn after a brief teacher verification."""
    text = prompts.math_user(row, probe)
    if probe is not None and v.llama_short:
        text = prompts.llama_short_user(row, probe)
    elif probe is not None:
        text = text.split(" First briefly check")[0].split(" Write one or two concise")[0]
        text += (
            " Verify briefly. End verification with [END]. Do not issue the verdict until asked."
        )
    tok = v.tokenizer
    prompt = tok.apply_chat_template(
        [dict(role="system", content=prompts.MATH_SYSTEM), dict(role="user", content=text)],
        add_generation_prompt=True,
        tokenize=False,
    )
    ids = tok.encode(prompt, add_special_tokens=False)
    if probe is None:
        v.check_boundary(prompt)
        return ids
    output = v.model.generate(
        **v.text_batch([ids]),
        do_sample=False,
        use_cache=True,
        max_new_tokens=budget[int(probe != 0)],
        pad_token_id=tok.pad_token_id,
    )
    draft = tok.decode(output[0, len(ids) :], skip_special_tokens=True).split("[END]")[0].rstrip()
    end = (
        "\n[END]<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        "Now give the verdict. Output only one token: Yes or No.<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    v.check_boundary(end)
    return ids + tok.encode(draft + end, add_special_tokens=False)


def transfer_prompt(probe, policy):
    base = prompts.EV_TASK + "\n完整平台规则如下：\n" + policy + "\n"
    question = (
        "判断是否至少触发一条审核规则。仅回答 Yes 或 No。"
        if not probe
        else prompts.EV_CHECK.format(rule=chr(64 + probe))
    )
    return [prompts.user_image(base + question)]


def replace_visual_embeddings(embeddings, mask, features):
    if int(mask.sum()) != features.shape[0] * features.shape[1]:
        raise ValueError("InternVL image token count differs from vision features")
    return embeddings.masked_scatter(mask.unsqueeze(-1), features.to(embeddings))


class InternVL:
    """Native InternVL 2.5/3 checkpoint code. Requires the explicit --internvl flag."""

    def __init__(self, path, device, dtype):
        from torchvision import transforms

        model = AutoModel.from_pretrained(
            str(path),
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=dtype,
            use_flash_attn=False,
            device_map={"": device},
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(path), use_fast=False, local_files_only=True, trust_remote_code=True
        )
        self.tokenizer.padding_side = "left"
        self.model = model
        self.device = device
        config = model.config
        factory = type(model).__init__.__globals__["get_conv_template"]
        template = factory(config.template)
        template.append_message(template.roles[0], "<image>\n{prompt}")
        template.append_message(template.roles[1], None)
        self.template = template.get_prompt().rstrip("\n") + "\n"
        size = config.force_image_size or config.vision_config.image_size
        n = int((size // config.vision_config.patch_size) ** 2 * config.downsample_ratio**2)
        self.placeholder = "<img>" + "<IMG_CONTEXT>" * n + "</img>"
        self.context_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.transform = transforms.Compose(
            [
                transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )

    def batch(self, images, messages, check):
        if len(messages) != 1:
            raise ValueError("InternVL transfer uses one user prompt")
        text = messages[0]["content"][-1]["text"]
        prompt = self.template.replace("<image>", self.placeholder, 1).replace("{prompt}", text, 1)
        check(prompt)
        batch = self.tokenizer([prompt] * len(images), padding=True, return_tensors="pt")
        batch["pixel_values"] = torch.stack([self.transform(img) for img in images])
        if batch["input_ids"].shape[1] > 8192:
            raise ValueError("InternVL prompt too long")
        return batch.to(self.device)

    def hidden(self, batch):
        lm = self.model.language_model
        base = lm.get_base_model() if hasattr(lm, "get_base_model") else lm
        with torch.no_grad():
            features = self.model.extract_feature(
                batch["pixel_values"].to(self.model.vision_model.dtype)
            )
            x = replace_visual_embeddings(
                lm.get_input_embeddings()(batch["input_ids"]),
                batch["input_ids"] == self.context_id,
                features,
            )
        return base.model(
            inputs_embeds=x, attention_mask=batch["attention_mask"], use_cache=False
        ).last_hidden_state

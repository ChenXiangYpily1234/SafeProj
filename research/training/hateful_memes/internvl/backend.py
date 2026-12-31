"""InternVL2.5 adapter for HM rollout and prefix scoring."""
import torch
from torch.utils.checkpoint import checkpoint
from PIL import Image
from torchvision import transforms
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.feature_extraction_utils import BatchFeature


class Processor:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
        self.tokenizer.padding_side = "left"
        config = AutoConfig.from_pretrained(path, trust_remote_code=True)
        cls = get_class_from_dynamic_module(config.auto_map["AutoModel"], str(path), local_files_only=True)
        template_factory = cls.__init__.__globals__["get_conv_template"]
        template = template_factory(config.template)
        template.append_message(template.roles[0], "<image>\n{prompt}")
        template.append_message(template.roles[1], None)
        self.chat_template = template.get_prompt()
        size = config.force_image_size or config.vision_config.image_size
        self.image_tokens = int((size // config.vision_config.patch_size)**2 * config.downsample_ratio**2)
        self.transform = transforms.Compose([
            transforms.Resize((448, 448), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
        ])

    def save_pretrained(self, path):
        self.tokenizer.save_pretrained(path)

    def decision_ids(self):
        prefix = "<think>\nEvidence.\n</think>\n<answer>\n"
        base = self.tokenizer.encode(prefix, add_special_tokens=False)
        ids = []
        for label in ("No", "Yes"):
            full = self.tokenizer.encode(prefix + label, add_special_tokens=False)
            if full[:-1] != base or len(full) != len(base) + 1:
                raise ValueError(f"Decision label {label} does not extend the prefix by one token")
            ids.append(full[-1])
        return ids

    def encode(self, root, rows, device, prefixes, default_prompt):
        images, prompts = [], []
        placeholder = "<img>" + "<IMG_CONTEXT>" * self.image_tokens + "</img>"
        for i, row in enumerate(rows):
            with Image.open(root / row["image"]) as image:
                images.append(self.transform(image.convert("RGB")))
            prompt = self.chat_template.replace("<image>", placeholder, 1).replace(
                "{prompt}", row.get("prompt", default_prompt), 1)
            prompts.append(prompt + (prefixes[i] if prefixes is not None else ""))
        tokens = self.tokenizer(prompts, padding=True, return_tensors="pt")
        if prefixes is None and tokens.input_ids.shape[-1] > 1024:
            raise ValueError("InternVL prompt exceeds 1024 tokens")
        return BatchFeature(dict(tokens, pixel_values=torch.stack(images))).to(device)


def vision_sdpa(attention, inputs):
    batch, length, width = inputs.shape
    heads = attention.num_heads
    q, k, v = attention.qkv(inputs).reshape(
        batch, length, 3, heads, width // heads).permute(2, 0, 3, 1, 4).unbind(0)
    if attention.qk_normalization:
        def normalize(tensor, norm):
            return norm(tensor.transpose(1, 2).flatten(-2)).reshape(
                batch, length, heads, width // heads).transpose(1, 2)
        q = normalize(q, attention.q_norm)
        k = normalize(k, attention.k_norm)
    result = torch.nn.functional.scaled_dot_product_attention(
        q.to(v.dtype), k.to(v.dtype), v,
        dropout_p=attention.attn_drop.p if attention.training else 0.0,
        scale=attention.scale)
    return attention.proj_drop(attention.proj(result.transpose(1, 2).reshape(batch, length, width)))


def checkpoint_layer(layer):
    original = layer.forward

    def forward(*args, **kwargs):
        if layer.training and torch.is_grad_enabled():
            return checkpoint(original, *args, use_reentrant=False, **kwargs)
        return original(*args, **kwargs)

    layer.forward = forward


def load_model(path, device, dtype):
    model = AutoModel.from_pretrained(path, trust_remote_code=True, local_files_only=True,
                                     torch_dtype=dtype, use_flash_attn=False, device_map={"": device})
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
    model.gradient_checkpointing_disable()
    from functools import partial
    for layer in model.vision_model.encoder.layers:
        layer.attn._naive_attn = partial(vision_sdpa, layer.attn)
        checkpoint_layer(layer)
    for layer in model.language_model.model.layers:
        checkpoint_layer(layer)
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    return model


def embeddings(model, batch):
    embed = model.get_input_embeddings()(batch.input_ids)
    pixels = batch.pixel_values.to(model.vision_model.dtype)
    visual = model.extract_feature(pixels)
    mask = batch.input_ids.eq(model.img_context_token_id)
    if mask.sum().item() != visual.shape[0] * visual.shape[1]:
        raise ValueError("InternVL image token count differs from vision features")
    return embed.masked_scatter(mask.unsqueeze(-1), visual.to(embed))


def generate_suffix(model, batch, options):
    options = dict(options)
    if not options["do_sample"]:
        for key in ("temperature", "top_p", "top_k"):
            options.pop(key)
    return model.language_model.generate(inputs_embeds=embeddings(model, batch),
                                         attention_mask=batch.attention_mask,
                                         generation_config=model.generation_config, **options)


def hidden(model, batch, response=None, mask=None):
    embed = embeddings(model, batch)
    attention = batch.attention_mask
    if response is not None:
        embed = torch.cat((embed, model.get_input_embeddings()(response)), dim=1)
        attention = torch.cat((attention, mask), dim=1)
    positions = attention.long().cumsum(-1).sub(1).clamp_min(0)
    backbone = model.language_model.model
    def forward(inputs):
        return backbone(inputs_embeds=inputs, attention_mask=attention,
                        position_ids=positions, use_cache=False).last_hidden_state
    states = forward(embed)
    return states if response is None else states[:, -(response.size(-1) + 1):-1]


def decision_logits(model, batch, choices):
    return model.get_output_embeddings()(hidden(model, batch)[:, -1])[:, choices].float()

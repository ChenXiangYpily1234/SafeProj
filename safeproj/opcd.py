"""Optional four-rollout on-policy context distillation (Section 3.4)."""

import torch
from torch.nn import functional as F

from . import prompts
from .model import Verifier, encode, open_image, single_token


def opcd_loss(verdict, target, student_logits, teacher_logits, trust, evidence_weight):
    """Reverse KL uses the student distribution. Trust changes only the evidence term."""
    bce = F.binary_cross_entropy_with_logits(verdict, verdict.new_tensor(target))
    if student_logits is None:  # The sampled response ended immediately.
        return bce
    log_p = student_logits.float().log_softmax(-1)
    log_q = teacher_logits.detach().float().log_softmax(-1)
    evidence = (log_p.exp() * (log_p - log_q)).sum(-1).mean()
    return evidence_weight * trust * evidence + (1 - evidence_weight) * bce


@torch.no_grad()
def sample(student, batch, limit):
    model = student.base
    stop = model.generation_config.eos_token_id
    stop = set(stop if isinstance(stop, list) else [stop])
    if student.task == "math":
        stop.add(single_token(student.tokenizer, "</think>"))
    suppress = sorted(set(student.tokenizer.all_special_ids) - stop)
    model.eval()
    tokens = model.generate(
        **batch,
        do_sample=True,
        num_return_sequences=4,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        max_new_tokens=limit,
        use_cache=True,
        eos_token_id=sorted(stop),
        pad_token_id=student.tokenizer.pad_token_id,
        suppress_tokens=suppress,
    )
    model.train()
    output = []
    for seq in tokens[:, batch["input_ids"].shape[1] :].tolist():
        end = next((j for j, token in enumerate(seq) if token in stop), len(seq))
        output.append(seq[:end])
    return output


def evidence_logits(model, prefix, tokens):
    # At position t-1 the model predicts token t. Never score prompt tokens.
    batch = dict(prefix)
    extra = batch["input_ids"].new_tensor([tokens[:-1]])
    batch["input_ids"] = torch.cat([batch["input_ids"], extra], dim=1)
    batch["attention_mask"] = F.pad(batch["attention_mask"], (0, extra.shape[1]), value=1)
    if "mm_token_type_ids" in batch:
        batch["mm_token_type_ids"] = F.pad(batch["mm_token_type_ids"], (0, extra.shape[1]))
    hidden = model.hidden(batch)[0, -len(tokens) :]
    return model.base.get_output_embeddings()(hidden)[:, : len(model.tokenizer)]


class Online:
    def __init__(self, student, args):
        self.student = student
        self.teacher = Verifier(args.task, args.opcd_teacher, args.device)
        if student.tokenizer.get_vocab() != self.teacher.tokenizer.get_vocab():
            raise ValueError("OPCD requires identical student and teacher token IDs")
        self.policy = None
        if args.task == "evade":
            if args.rules is None:
                raise ValueError("EVADE OPCD needs teacher context via --rules")
            self.policy = prompts.evade_policy(args.rules.read_text(encoding="utf-8"))
        self.limit = args.max_evidence_tokens
        self.weight = args.evidence_weight
        if self.limit < 1 or not 0 < self.weight < 1:
            raise ValueError("Require a positive evidence cap and a weight in (0, 1)")

    def loss(self, row, root, target, trust):
        s, t = self.student, self.teacher
        if s.task == "math":
            user = prompts.math_user(row, 0)
            ids = s.math_prefix(user)
            sp = s.text_batch([ids])
            tp = t.text_batch([t.math_prefix(prompts.MATH_RULES + "\n" + user)])
            s.check_boundary(prompts.MATH_SUFFIX)
        else:
            image = open_image(root / row["image"])
            messages = prompts.evidence_prompt(s.task)
            context = prompts.evidence_prompt(s.task, self.policy if s.task == "evade" else True)
            sp = s.vision_batch([image], messages, verdict=False)
            tp = t.vision_batch([image], context, verdict=False)
        losses = []
        for tokens in sample(s, sp, self.limit):
            if s.task == "math":
                batch = s.text_batch([ids + tokens + encode(s.tokenizer, prompts.MATH_SUFFIX)])
            else:
                text = s.tokenizer.decode(tokens, skip_special_tokens=True).strip()
                query = prompts.EV_VERDICT if s.task == "evade" else prompts.HM_DECISION_SUFFIX
                verdict = messages + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": query},
                ]
                batch = s.vision_batch([image], verdict)
            z = s.margin(batch)[0]
            zs = zt = None
            if tokens:
                with torch.no_grad():
                    zt = evidence_logits(t, tp, tokens)
                zs = evidence_logits(s, sp, tokens)
            losses.append(opcd_loss(z, target, zs, zt, trust, self.weight))
        return torch.stack(losses).mean()

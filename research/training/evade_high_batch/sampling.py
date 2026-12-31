"""Batch the existing on-policy evidence sampling protocol without changing its per-rollout rules."""
import re

import torch


def normalize_rollout(sequence, tokenizer, eos, pad, special, limit, error):
    from protocol import PREMATURE, STOPS

    ids, natural, sentence, malformed = [], False, False, False
    if sequence is not None:
        for token in sequence:
            if token in eos:
                natural = True
                break
            if token == pad:
                break
            ids.append(token)
            malformed |= token in special
        raw = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        sentence = any(mark in raw for mark in STOPS)
        if sentence:
            natural = False
    else:
        raw = ""
    match = re.search(r"[。！？]", raw)
    text = raw[:match.end()].strip() if match else raw.strip()
    premature = bool(PREMATURE.search(text) or re.search(r"</?answer\b", text, re.I))
    malformed |= bool(re.search(r"</?(?:think|answer)\b", text, re.I))
    usable = sequence is not None and any(char.isalnum() for char in text) and not (premature or malformed)
    evidence = text if usable else ""
    evidence_ids = tokenizer.encode(evidence, add_special_tokens=False) if match else ids if usable else []
    if evidence_ids != ids[:len(evidence_ids)]:
        evidence_ids = ids if usable else []
    return dict(raw=raw,evidence=evidence,evidence_ids=evidence_ids,usable_evidence=usable,
                length_truncated=sequence is not None and len(ids)>=limit and not (natural or sentence),
                natural_eos=natural,sentence_stop=sentence,generation_error=error if sequence is None else None)


@torch.no_grad()
def batched_rollouts(protocol, model, images, limit):
    from protocol import STOPS

    if not images:
        return []
    # Stock Qwen3-VL generate expands each image/grid for the four return sequences.
    batch=protocol.evidence_batch(images)
    if len(images)>1 and protocol.tokenizer.padding_side!="left":
        raise RuntimeError("Batched Qwen generation requires left padding")
    cpu_rng=torch.random.get_rng_state()
    rng=torch.cuda.get_rng_state(protocol.device)
    settings=dict(do_sample=True,num_return_sequences=4,max_new_tokens=limit,use_cache=True,
                  temperature=1.,top_p=1.,top_k=0,stop_strings=list(STOPS),tokenizer=protocol.tokenizer)
    error=None
    for attempt in range(2):
        try:
            prefix=batch.input_ids.shape[1]
            sequences=model.generate(**batch,**settings)[:,prefix:].tolist()
            break
        except torch.OutOfMemoryError:
            # Move batch sizing to the real smoke gate. Never mask an OOM as empty evidence.
            raise
        except RuntimeError as exc:
            error=str(exc)
            torch.random.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(rng,protocol.device)
            if attempt==1:
                sequences=[None]*(4*len(images))
    if len(sequences)!=4*len(images):
        raise RuntimeError("Expected four trajectories per prompt in request order")
    tokenizer=protocol.tokenizer
    eos=model.generation_config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos)
    pad=model.generation_config.pad_token_id
    special=set(tokenizer.all_special_ids)
    results=[]
    for seq in sequences:
        row=normalize_rollout(seq,tokenizer,eos,pad,special,limit,error)
        protocol.verify_tokens(protocol.answer_text(row["evidence"]))
        results.append(row)
    return [results[i:i+4] for i in range(0,len(results),4)]

"""CPU-only canonical Yes/No token-boundary check."""

import json
from pathlib import Path

from protocol import (ALPHAS, ATTACK_PROMPT, BASE_PROMPT, DATA, EVIDENCE_PROMPT, OUT,
                      OVERALL_PROMPT, PROTECTED_PROMPT, STUDENT, TEACHER, choice_ids,
                      load_processor, render, sha256)


def main():
    proc = load_processor(STUDENT)
    ids = choice_ids(proc)
    tokenizer = proc.tokenizer
    examples = {
        "overall_cache": render(proc, OVERALL_PROMPT),
        "attack_probe": render(proc, ATTACK_PROMPT),
        "protected_probe": render(proc, PROTECTED_PROMPT),
        "student_verdict": render(proc, BASE_PROMPT, evidence="The image includes a target and an insult."),
        "teacher_verdict": render(proc, BASE_PROMPT, evidence="The image includes a target and an insult.", rule_context=True),
    }
    checks = {}
    for name, prefix in examples.items():
        prefix_ids = tokenizer(prefix, add_special_tokens=False).input_ids
        result = {}
        for word, token_id in zip(("No", "Yes"), ids, strict=True):
            observed = tokenizer(prefix + word, add_special_tokens=False).input_ids
            result[word] = {"single_candidate_token_id": token_id,
                            "boundary_exact": observed == prefix_ids + [token_id]}
        checks[name] = {"prefix_tokens": len(prefix_ids), "candidates": result}
        if not all(v["boundary_exact"] for v in result.values()):
            raise RuntimeError(f"Canonical token boundary failed for {name}: {result}")
    record = {
        "split": "dev_seen only for subsequent smoke; no Test sample access",
        "no_tokenizer_truncation": True,
        "choices_order": ["No", "Yes"], "choice_ids": list(ids), "checks": checks,
        "student_tokenizer_sha256": sha256(STUDENT / "tokenizer.json"),
        "teacher_tokenizer_sha256": sha256(TEACHER / "tokenizer.json"),
        "all_canonical_boundaries_valid": True,
        "readout": "FP32 linear over selected Yes/No lm_head rows using FP32-cast final hidden state",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "canonical_token_check.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

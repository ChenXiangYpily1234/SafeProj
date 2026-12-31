import pytest


def test_math_checks_only_see_steps_up_to_the_one_being_judged():
    from safeproj import prompts

    r = {"problem": "test", "steps": ["first", "future"]}
    assert "future" not in prompts.math_user(r, 1)
    assert "future" in prompts.math_user(r, 2)
    assert "future" in prompts.math_user(r, 0)


def test_evade_policy_is_private_and_complete():
    from safeproj import prompts

    policy = "\n".join(f"{chr(65 + i)}. private" for i in range(24))
    with pytest.raises(ValueError):
        prompts.evade_policy(policy.replace("K.", "A."))
    assert "private" in str(prompts.vision_messages("evade", 24, policy))
    assert "private" not in str(prompts.vision_messages("evade"))


def test_short_llama_verification_limits_context_to_current_step():
    from safeproj.prompts import llama_short_user

    r = {"problem": "P", "steps": ["a", "future"]}
    assert "in at most 128 tokens" in llama_short_user(r, 0)
    assert "future" not in llama_short_user(r, 1)
    assert "final Step 2" in llama_short_user(r, 2)
    assert "<think>" not in llama_short_user(r, 1)

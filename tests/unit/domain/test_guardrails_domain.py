"""Unit tests for guardrail domain models and state serialization."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import ValidationError

from felops.domain.agent import DEFAULT_SUB_AGENT_ID, AgentConfig, AgentInstructions
from felops.domain.guardrails import (
    GuardrailAction,
    GuardrailCategory,
    GuardrailInputContext,
    GuardrailOutputContext,
    GuardrailResult,
    GuardrailStage,
    GuardrailViolation,
    fold_text_for_matching,
    is_arabic_locale,
    resolve_expected_language,
    strip_invisible_and_nfkc,
)
from felops.domain.state import STATE_TYPES, AgentState


@pytest.mark.parametrize("locale,expected", [
    ("ar", True), ("AR", True), ("ar-EG", True), ("ar_SA", True),
    ("en", False), ("en-US", False), ("arm", False), ("arn", False), ("", False),
])
def test_is_arabic_locale(locale: str, expected: bool) -> None:
    assert is_arabic_locale(locale) is expected


def test_strip_invisible_and_nfkc() -> None:
    text = "Ｓ\u061cｅ\u034fｃ\u180eｒ\ufe0fｅ\U000e0001ｔ\u200b"
    assert strip_invisible_and_nfkc(text) == "Secret"


def test_fold_text_for_matching() -> None:
    assert fold_text_for_matching("ک ی ہ أ إ آ ٱ ة ى ‘ ’ مُـ") == "ك ي ه ا ا ا ا ه ي ' ' م"


def _language_config(constraints: str) -> AgentConfig:
    return AgentConfig(instructions=AgentInstructions(language_constraints=constraints))


@pytest.mark.parametrize("constraints,fallback,expected", [
    ("English only", "ar", "en"), ("Arabic only", "en", "ar"),
    ("Reply in English or Arabic", "en", "en"),
    ("Reply in English or Arabic", "ar", "ar"),
    ("باللغة العربية فقط", "en", "ar"), ("English\u200b only", "ar", "en"),
    (" \t\n ", "ar", "ar"),
])
def test_resolve_expected_language(constraints: str, fallback: str, expected: str) -> None:
    assert resolve_expected_language(
        _language_config(constraints), fallback_language=fallback  # type: ignore[arg-type]
    ) == expected


@pytest.mark.parametrize("fallback", ["en", "ar"])
def test_resolve_expected_language_without_config(fallback: str) -> None:
    assert resolve_expected_language(None, fallback_language=fallback) == fallback  # type: ignore[arg-type]


def test_enum_string_values() -> None:
    assert (
        [item.value for item in GuardrailAction],
        [item.value for item in GuardrailStage],
        [item.value for item in GuardrailCategory],
    ) == (["allow", "block"], ["input", "output"], [
        "prompt_injection", "output_language", "forbidden_content"
    ])


def test_violation_validation_and_immutability() -> None:
    violation = GuardrailViolation(
        category=GuardrailCategory.PROMPT_INJECTION,
        rule_id="  inj.role_override  ",
        reason="  Role override request detected.  ",
    )
    assert (violation.rule_id, violation.reason) == (
        "inj.role_override", "Role override request detected."
    )
    with pytest.raises(ValidationError):
        violation.reason = "changed"  # type: ignore[misc]
    for fields in ({"rule_id": "   ", "reason": "reason"}, {"rule_id": "rule", "reason": "\t "}):
        with pytest.raises(ValidationError):
            GuardrailViolation(category=GuardrailCategory.PROMPT_INJECTION, **fields)


def test_result_classmethods_property_and_immutability() -> None:
    allowed = GuardrailResult.allow(GuardrailStage.INPUT)
    violation = GuardrailViolation(
        category=GuardrailCategory.FORBIDDEN_CONTENT,
        rule_id="out.forbidden_term",
        reason="Forbidden content detected.",
    )
    blocked = GuardrailResult.block(GuardrailStage.OUTPUT, [violation])
    assert (allowed.stage, allowed.action, allowed.violations, allowed.blocked) == (
        GuardrailStage.INPUT, GuardrailAction.ALLOW, (), False
    )
    assert (blocked.stage, blocked.action, blocked.violations, blocked.blocked) == (
        GuardrailStage.OUTPUT, GuardrailAction.BLOCK, (violation,), True
    )
    with pytest.raises(ValidationError):
        blocked.action = GuardrailAction.ALLOW  # type: ignore[misc]


@pytest.mark.parametrize("action,violations", [
    (GuardrailAction.BLOCK, ()),
    (GuardrailAction.ALLOW, (GuardrailViolation(
        category=GuardrailCategory.OUTPUT_LANGUAGE,
        rule_id="out.language", reason="Reply language did not match."
    ),)),
])
def test_result_action_violation_invariants(action, violations) -> None:
    with pytest.raises(ValidationError):
        GuardrailResult(stage=GuardrailStage.OUTPUT, action=action, violations=violations)


def test_context_defaults_and_non_empty_validation() -> None:
    input_context = GuardrailInputContext(workspace_id="ws-1", agent_id="agent-1")
    output_context = GuardrailOutputContext(workspace_id="ws-1", agent_id="agent-1")
    assert (
        input_context.sub_agent_id, input_context.channel, input_context.locale,
        input_context.agent_config,
    ) == (DEFAULT_SUB_AGENT_ID, "", "en", None)
    assert (
        output_context.sub_agent_id, output_context.channel, output_context.locale,
        output_context.expected_language, output_context.agent_config,
        output_context.is_platform_template, output_context.retrieved_context_present,
    ) == (DEFAULT_SUB_AGENT_ID, "", "en", None, None, False, False)

    for context_type in (GuardrailInputContext, GuardrailOutputContext):
        for field in ("workspace_id", "agent_id", "sub_agent_id", "locale"):
            values = dict(
                workspace_id="ws-1", agent_id="agent-1",
                sub_agent_id=DEFAULT_SUB_AGENT_ID, locale="en",
            )
            values[field] = " "
            with pytest.raises(ValidationError):
                context_type(**values)
    with pytest.raises(ValidationError):
        GuardrailOutputContext(workspace_id="ws-1", agent_id="agent-1", expected_language="fr")  # type: ignore[arg-type]


def test_agent_state_guardrail_defaults() -> None:
    state = AgentState(workspace_id="ws-1", agent_id="agent-1")
    assert (
        state.guardrails_input_result, state.guardrails_output_result,
        state.guardrails_output_blocked,
        state.candidate_reply, state.candidate_citations, state.candidate_is_platform_template,
        state.responder_silent,
    ) == (None, None, False, None, [], False, False)


def test_guardrail_results_inside_agent_state_roundtrip(monkeypatch) -> None:
    from langgraph.checkpoint.serde import _msgpack

    allowed = GuardrailResult.allow(GuardrailStage.INPUT)
    violation = GuardrailViolation(
        category=GuardrailCategory.OUTPUT_LANGUAGE,
        rule_id="out.language_mismatch",
        reason="Reply language did not match the requested language.",
    )
    blocked = GuardrailResult.block(GuardrailStage.OUTPUT, [violation])
    state = AgentState(
        workspace_id="ws-1", agent_id="agent-1",
        guardrails_input_result=allowed, guardrails_output_result=blocked,
    )
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    monkeypatch.setattr(_msgpack, "STRICT_MSGPACK_ENABLED", True)
    serde = JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)
    restored_values = serde.loads_typed(serde.dumps_typed(state.__dict__))
    restored_state = AgentState.model_validate(restored_values)

    assert restored_state.guardrails_input_result == allowed
    assert restored_state.guardrails_output_result == blocked
    assert isinstance(restored_state.guardrails_input_result, GuardrailResult)
    assert isinstance(restored_state.guardrails_output_result, GuardrailResult)
    assert isinstance(restored_state.guardrails_output_result.violations[0], GuardrailViolation)
    assert all(t in STATE_TYPES for t in (
        GuardrailViolation, GuardrailResult, GuardrailAction, GuardrailStage, GuardrailCategory
    ))

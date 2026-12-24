"""Tests for router DTOs and deterministic intent rules."""

from __future__ import annotations

import re

import pytest
from pydantic import ValidationError

from felops.domain.router import (
    ASSISTANCE_TERMS,
    GREETING_TERMS,
    LEADING_QUESTION_TERMS,
    POLITE_REQUEST_RE,
    STATUS_LOOKUP_PATTERNS,
    TASK_TERMS,
    RouterMessage,
    RouterRequest,
    RouterResult,
    classify_intent_deterministic,
    contains_any_term,
    normalize_router_text,
    sanitize_log_value,
)


def test_router_models_are_frozen() -> None:
    message = RouterMessage(role="user", content="hello")
    request = RouterRequest(workspace_id="ws-1", agent_id="agent-1", user_message="hello")
    result = RouterResult(intent="greeting")

    with pytest.raises(ValidationError):
        message.content = "changed"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        request.user_message = "changed"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        result.intent = "question"  # type: ignore[misc, assignment]


def test_router_request_strips_identifiers_and_uses_defaults() -> None:
    request = RouterRequest(
        workspace_id="  ws-1  ",
        agent_id="  agent-1  ",
        sub_agent_id="  support  ",
        user_message="  hi  ",
    )

    assert (request.workspace_id, request.agent_id, request.sub_agent_id) == (
        "ws-1",
        "agent-1",
        "support",
    )
    assert request.audience == "external"
    assert request.conversation_id == ""
    assert request.locale == "en"
    assert request.history == ()


@pytest.mark.parametrize("field", ["workspace_id", "agent_id", "sub_agent_id"])
@pytest.mark.parametrize("value", ["", "   ", "\t\n", "\u00a0"])
def test_router_request_rejects_blank_identifiers(field: str, value: str) -> None:
    values: dict[str, object] = {
        "workspace_id": "ws-1",
        "agent_id": "agent-1",
        "user_message": "hello",
        field: value,
    }

    with pytest.raises(ValidationError):
        RouterRequest(**values)


@pytest.mark.parametrize(
    ("source", "fallback_reason"),
    [("llm", "router_error"), ("llm", "router_timeout"), ("llm", "empty_input")],
)
def test_llm_result_rejects_fallback_reason(source: str, fallback_reason: str) -> None:
    with pytest.raises(ValidationError):
        RouterResult(
            intent="question",
            source=source,  # type: ignore[arg-type]
            fallback_reason=fallback_reason,  # type: ignore[arg-type]
        )


def test_fallback_result_requires_fallback_reason() -> None:
    with pytest.raises(ValidationError):
        RouterResult(intent="question", source="fallback")


def test_llm_and_fallback_result_valid_forms() -> None:
    llm_result = RouterResult(intent="question")
    fallback_result = RouterResult(
        intent="task", source="fallback", fallback_reason="router_timeout"
    )

    assert llm_result.source == "llm"
    assert llm_result.fallback_reason is None
    assert fallback_result.source == "fallback"
    assert fallback_result.fallback_reason == "router_timeout"


def test_normalize_router_text_collapses_and_strips_whitespace() -> None:
    assert normalize_router_text(" \tHello\n   there\r\n") == "Hello there"
    assert normalize_router_text(" \t\n ") == ""


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, ""),
        ("ordinary text", "ordinary text"),
        ("carriage\rreturn", r"carriage\rreturn"),
        ("line\nfeed", r"line\nfeed"),
        ("tab\there", r"tab\there"),
        ("null\x00byte", r"null\x00byte"),
        ("escape\x1bbyte", r"escape\x1bbyte"),
        ("nel\x85byte", r"nel\x85byte"),
        ("line\u2028separator", r"line\u2028separator"),
        ("paragraph\u2029separator", r"paragraph\u2029separator"),
    ],
)
def test_sanitize_log_value(value: str | None, expected: str) -> None:
    assert sanitize_log_value(value) == expected


def test_contains_any_term_uses_english_word_boundaries() -> None:
    assert contains_any_term("can you cancel this?", ("cancel",))
    assert not contains_any_term("this is fine", ("hi",))
    assert not contains_any_term("cancellation policy", ("cancel",))


def test_contains_any_term_matches_arabic_proclitics_without_substrings() -> None:
    assert contains_any_term("أين وبالطلب رقم 1042؟", ("الطلب",))
    assert contains_any_term("أين للطلب رقم 1042؟", ("الطلب",))
    assert not contains_any_term("هذا مطلب جديد", ("طلب",))
    assert not contains_any_term("الموظفين", ("موظف",))


def test_public_rule_tables_and_patterns_are_present() -> None:
    assert ASSISTANCE_TERMS and TASK_TERMS and GREETING_TERMS
    assert LEADING_QUESTION_TERMS
    assert len(STATUS_LOOKUP_PATTERNS) == 5
    assert all(isinstance(pattern, re.Pattern) for pattern in STATUS_LOOKUP_PATTERNS)
    assert isinstance(POLITE_REQUEST_RE, re.Pattern)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "greeting"),
        (" \t\n ", "greeting"),
        ("Hi", "greeting"),
        ("Thanks!", "greeting"),
        ("السلام عليكم", "greeting"),
        ("شكرا", "greeting"),
        ("What is your refund policy?", "question"),
        ("Where do you ship?", "question"),
        ("How can I track my order?", "question"),
        ("Can I still cancel it free of charge?", "question"),
        ("هل يمكنني إلغاء الطلب مجانًا؟", "question"),
        ("Where is my order #1042?", "task"),
        ("What is the status of my invoice INV-2210?", "task"),
        ("ما حالة طلبي؟", "task"),
        ("أين وبالطلب رقم 1042؟", "task"),
        ("Cancel my order", "task"),
        ("Cancel my order?", "task"),
        ("Please look up my invoice", "task"),
        ("Can you please cancel my order?", "task"),
        ("ممكن تعديل عنواني؟", "task"),
        ("هل تستطيع تعديل عنواني؟", "task"),
        ("ألغ طلبي", "task"),
        ("I want to talk to a human", "assistance_requested"),
        ("Hi, I need an agent", "assistance_requested"),
        ("أريد موظف", "assistance_requested"),
        ("Thanks, check my order", "task"),
        ("Hello, the refund policy", "greeting"),
        ("Can you cancel my order? I want to talk to a human", "assistance_requested"),
    ],
)
def test_classify_intent_deterministic(text: str, expected: str) -> None:
    assert classify_intent_deterministic(text) == expected

"""Tests for router DTOs and deterministic intent rules."""

from __future__ import annotations

import re

import pytest
from pydantic import ValidationError

import felops.domain.router as r


class TestRouterDomain:

    def test_router_models_are_frozen(self) -> None:
        message = r.RouterMessage(role="user", content="hello")
        request = r.RouterRequest(workspace_id="ws-1", agent_id="agent-1", user_message="hello")
        result = r.RouterResult(intent="greeting")
        with pytest.raises(ValidationError):
            message.content = "changed"  # type: ignore[misc]
        with pytest.raises(ValidationError):
            request.user_message = "changed"  # type: ignore[misc]
        with pytest.raises(ValidationError):
            result.intent = "question"  # type: ignore[misc, assignment]

    def test_router_request_strips_identifiers_and_uses_defaults(self) -> None:
        request = r.RouterRequest(
            workspace_id="  ws-1  ", agent_id="  agent-1  ",
            sub_agent_id="  support  ", user_message="  hi  ")
        ids = request.workspace_id, request.agent_id, request.sub_agent_id
        defaults = request.audience, request.conversation_id, request.locale, request.history
        assert ids == ("ws-1", "agent-1", "support")
        assert defaults == ("external", "", "en", ())

    @pytest.mark.parametrize("field", ["workspace_id", "agent_id", "sub_agent_id"])
    @pytest.mark.parametrize("value", ["", "   ", "\t\n", "\u00a0"])
    def test_router_request_rejects_blank_identifiers(self, field: str, value: str) -> None:
        values = dict(workspace_id="ws-1", agent_id="agent-1", user_message="hello")
        values[field] = value
        with pytest.raises(ValidationError):
            r.RouterRequest(**values)

    @pytest.mark.parametrize(("source", "fallback_reason"), [
        ("llm", "router_error"), ("llm", "router_timeout"), ("llm", "empty_input")
    ])
    def test_llm_result_rejects_fallback_reason(self, source: str, fallback_reason: str) -> None:
        with pytest.raises(ValidationError):
            r.RouterResult(intent="question", source=source, fallback_reason=fallback_reason)  # type: ignore[arg-type]

    def test_llm_and_fallback_result_valid_forms(self) -> None:
        with pytest.raises(ValidationError):
            r.RouterResult(intent="question", source="fallback")
        llm_result = r.RouterResult(intent="question")
        fallback_result = r.RouterResult(
            intent="task", source="fallback", fallback_reason="router_timeout"
        )
        assert (
            llm_result.source, llm_result.fallback_reason,
            fallback_result.source, fallback_result.fallback_reason,
        ) == ("llm", None, "fallback", "router_timeout")

    def test_normalize_router_text_and_public_rule_tables(self) -> None:
        assert r.normalize_router_text(" \tHello\n   there\r\n") == "Hello there"
        assert r.normalize_router_text(" \t\n ") == ""
        assert all((r.ASSISTANCE_TERMS, r.TASK_TERMS, r.GREETING_TERMS, r.LEADING_QUESTION_TERMS))
        assert len(r.STATUS_LOOKUP_PATTERNS) == 5
        assert all(isinstance(pattern, re.Pattern) for pattern in r.STATUS_LOOKUP_PATTERNS)
        assert isinstance(r.POLITE_REQUEST_RE, re.Pattern)

    @pytest.mark.parametrize(("value", "expected"), [
            (None, ""), ("ordinary text", "ordinary text"),
            ("carriage\rreturn", r"carriage\rreturn"), ("line\nfeed", r"line\nfeed"),
            ("tab\there", r"tab\there"), ("null\x00byte", r"null\x00byte"),
            ("escape\x1bbyte", r"escape\x1bbyte"), ("nel\x85byte", r"nel\x85byte"),
            ("line\u2028separator", r"line\u2028separator"),
            ("paragraph\u2029separator", r"paragraph\u2029separator"),
    ])
    def test_sanitize_log_value(self, value: str | None, expected: str) -> None:
        assert r.sanitize_log_value(value) == expected

    def test_contains_any_term_english_and_arabic_boundaries(self) -> None:
        assert (
            r.contains_any_term("can you cancel this?", ("cancel",)),
            r.contains_any_term("this is fine", ("hi",)),
            r.contains_any_term("cancellation policy", ("cancel",)),
            r.contains_any_term("أين وبالطلب رقم 1042؟", ("الطلب",)),
            r.contains_any_term("أين للطلب رقم 1042؟", ("الطلب",)),
            r.contains_any_term("هذا مطلب جديد", ("طلب",)),
            r.contains_any_term("الموظفين", ("موظف",)),
        ) == (True, False, False, True, True, False, False)

    @pytest.mark.parametrize(("text", "expected"), [
            ("", "greeting"), (" \t\n ", "greeting"), ("Hi", "greeting"), ("Thanks!", "greeting"),
            ("السلام عليكم", "greeting"), ("شكرا", "greeting"),
            ("What is your refund policy?", "question"), ("Where do you ship?", "question"),
            ("How can I track my order?", "question"),
            ("Can I still cancel it free of charge?", "question"),
            ("هل يمكنني إلغاء الطلب مجانًا؟", "question"), ("Where is my order #1042?", "task"),
            ("What is the status of my invoice INV-2210?", "task"), ("ما حالة طلبي؟", "task"),
            ("أين وبالطلب رقم 1042؟", "task"), ("Cancel my order", "task"),
            ("Cancel my order?", "task"), ("Please look up my invoice", "task"),
            ("Can you please cancel my order?", "task"),
            ("ممكن تعديل عنواني؟", "task"), ("هل تستطيع تعديل عنواني؟", "task"),
            ("ألغ طلبي", "task"), ("I want to talk to a human", "assistance_requested"),
            ("Hi, I need an agent", "assistance_requested"), ("أريد موظف", "assistance_requested"),
            ("Thanks, check my order", "task"), ("Hello, the refund policy", "greeting"),
            ("Can you cancel my order? I want to talk to a human", "assistance_requested"),
    ])
    def test_classify_intent_deterministic(self, text: str, expected: str) -> None:
        assert r.classify_intent_deterministic(text) == expected

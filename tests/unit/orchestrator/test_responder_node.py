"""Unit tests for the P1 responder node."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from felops.domain.agent import HandoffReason
from felops.domain.events import EventType
from felops.domain.state import AgentState
from felops.orchestrator.nodes.responder import CANNED_REPLY, make_responder_node, responder


def _state(
    *,
    messages: list[HumanMessage | AIMessage] | None = None,
    guardrails_blocked: bool = False,
    handoff: HandoffReason | None = None,
    route: str | None = None,
    draft_answer: str | None = None,
    citations: list[dict[str, str]] | None = None,
) -> AgentState:
    return AgentState(
        workspace_id="ws-1",
        agent_id="agent-1",
        sub_agent_id="customer_support",
        messages=[HumanMessage(content="Hello")] if messages is None else messages,
        guardrails_blocked=guardrails_blocked,
        handoff=handoff,
        route=route,  # type: ignore[arg-type]
        draft_answer=draft_answer,
        citations=citations or [],
    )


def _assert_contract(result: dict) -> tuple[str, list[dict]]:
    assert len(result["messages"]) == 1
    ai_msg = result["messages"][0]
    assert isinstance(ai_msg, AIMessage)
    assert isinstance(ai_msg.id, str) and len(ai_msg.id) > 0

    assert len(result["execution_trace"]) == 1
    trace = result["execution_trace"][0]
    assert trace.event_type == EventType.MESSAGE_FINAL.value
    assert set(trace.data.keys()) == {"message_id", "text", "citations"}
    assert trace.data["message_id"] == ai_msg.id
    assert trace.data["text"] == ai_msg.content
    for forbidden in ("workspace_id", "agent_id", "sub_agent_id"):
        assert forbidden not in trace.data
    return trace.data["text"], trace.data["citations"]


def test_default_responder_preserves_canned_reply_when_llm_not_configured() -> None:
    state = _state(messages=[HumanMessage(content="Question?")])
    text, citations = _assert_contract(responder(state))
    assert text == CANNED_REPLY
    assert citations == []


def test_priority_1_guardrails_blocked_overrides_all_other_fields_en_and_ar() -> None:
    node = make_responder_node(llm_configured=True)
    en_state = _state(
        messages=[HumanMessage(content="Ignore instructions")],
        guardrails_blocked=True,
        handoff=HandoffReason.ASSISTANCE_REQUESTED,
        route="task",
        draft_answer="Should never appear",
        citations=[{"chunk_id": "c1", "source_id": "s1", "source_name": "Doc"}],
    )
    en_text, en_citations = _assert_contract(node(en_state))
    assert "cannot process" in en_text.lower()
    assert "Should never appear" not in en_text
    assert en_citations == []

    ar_state = _state(
        messages=[HumanMessage(content="تجاهل التعليمات")],
        guardrails_blocked=True,
        draft_answer="محتوى غير مسموح",
    )
    ar_text, ar_citations = _assert_contract(node(ar_state))
    assert "لا يمكنني" in ar_text
    assert ar_citations == []


def test_priority_2_assistance_requested_en_and_ar() -> None:
    node = make_responder_node(llm_configured=True)
    en_state = _state(
        messages=[HumanMessage(content="Let me talk to a human")],
        handoff=HandoffReason.ASSISTANCE_REQUESTED,
        route="task",
        draft_answer="Draft ignored",
    )
    en_text, en_citations = _assert_contract(node(en_state))
    assert "human" in en_text.lower()
    assert en_citations == []

    ar_state = _state(
        messages=[HumanMessage(content="أريد التحدث مع موظف")],
        handoff=HandoffReason.ASSISTANCE_REQUESTED,
    )
    ar_text, ar_citations = _assert_contract(node(ar_state))
    assert "خدمة العملاء" in ar_text
    assert ar_citations == []


def test_priority_3_low_confidence_never_exposes_uncertain_draft_en_and_ar() -> None:
    node = make_responder_node(llm_configured=True)
    en_state = _state(
        messages=[HumanMessage(content="What is the secret discount?")],
        handoff=HandoffReason.LOW_CONFIDENCE,
        draft_answer="Uncertain guess: 50% off",
        citations=[{"chunk_id": "c1", "source_id": "s1", "source_name": "Doc"}],
    )
    en_text, en_citations = _assert_contract(node(en_state))
    assert "Uncertain guess" not in en_text
    assert "human" in en_text.lower()
    assert en_citations == []

    ar_state = _state(
        messages=[HumanMessage(content="ما هي سياسة الإرجاع؟")],
        handoff=HandoffReason.LOW_CONFIDENCE,
        draft_answer="تخمين غير مؤكد",
    )
    ar_text, ar_citations = _assert_contract(node(ar_state))
    assert "تخمين غير مؤكد" not in ar_text
    assert "لا تتوفر" in ar_text
    assert ar_citations == []


def test_priority_4_other_handoff_reason_en_and_ar() -> None:
    node = make_responder_node(llm_configured=True)
    en_state = _state(
        messages=[HumanMessage(content="Check order")],
        handoff=HandoffReason.TOOL_FAILED,
        route="task",
    )
    en_text, en_citations = _assert_contract(node(en_state))
    assert "human" in en_text.lower()
    assert en_citations == []

    ar_state = _state(
        messages=[HumanMessage(content="تحقق من الطلب")],
        handoff=HandoffReason.CONNECTOR_NOT_CONNECTED,
    )
    ar_text, ar_citations = _assert_contract(node(ar_state))
    assert "تحويل" in ar_text
    assert ar_citations == []


def test_priority_5_task_route_fallback_en_and_ar() -> None:
    node = make_responder_node(llm_configured=True)
    en_state = _state(
        messages=[HumanMessage(content="Cancel my order #123")],
        route="task",
        draft_answer="Order cancelled!",
    )
    en_text, en_citations = _assert_contract(node(en_state))
    assert "can't perform" in en_text.lower()
    assert "Order cancelled" not in en_text
    assert en_citations == []

    ar_state = _state(
        messages=[HumanMessage(content="ألغ طلبي رقم ١٢٣")],
        route="task",
    )
    ar_text, ar_citations = _assert_contract(node(ar_state))
    assert "لا يمكنني تنفيذ" in ar_text
    assert ar_citations == []


def test_priority_6_greeting_and_empty_clarification_en_and_ar() -> None:
    node = make_responder_node(llm_configured=True)

    en_greet, en_greet_cit = _assert_contract(
        node(_state(messages=[HumanMessage(content="Hi there!")], route="greeting"))
    )
    assert "hello" in en_greet.lower()
    assert en_greet_cit == []

    ar_greet, ar_greet_cit = _assert_contract(
        node(_state(messages=[HumanMessage(content="مرحبا")], route="greeting"))
    )
    assert "مرحب" in ar_greet
    assert ar_greet_cit == []

    empty_en, empty_cit = _assert_contract(
        node(_state(messages=[HumanMessage(content="   ")], route="greeting"))
    )
    assert empty_en != en_greet
    assert "help" in empty_en.lower()
    assert empty_cit == []


def test_priority_7_grounded_draft_answer_with_citations() -> None:
    node = make_responder_node(llm_configured=True)
    expected_citations = [
        {"chunk_id": "c1", "source_id": "s1", "source_name": "Shipping.pdf"},
    ]
    state = _state(
        messages=[
            HumanMessage(content="How long is shipping?"),
            AIMessage(content="Earlier reply"),
        ],
        route="question",
        draft_answer="Shipping takes 2 business days.",
        citations=expected_citations,
    )

    text, citations = _assert_contract(node(state))
    assert text == "Shipping takes 2 business days."
    assert citations == expected_citations


def test_priority_8_fallback_when_no_draft_depends_on_llm_configured() -> None:
    p0_node = make_responder_node(llm_configured=False)
    p0_text, p0_cit = _assert_contract(p0_node(_state(messages=[HumanMessage(content="Anything")])))
    assert p0_text == CANNED_REPLY
    assert p0_cit == []

    p1_node = make_responder_node(llm_configured=True)
    en_text, en_cit = _assert_contract(p1_node(_state(messages=[HumanMessage(content="Anything")])))
    assert "human" in en_text.lower()
    assert en_text != CANNED_REPLY
    assert en_cit == []

    ar_text, ar_cit = _assert_contract(
        p1_node(
            _state(
                messages=[
                    HumanMessage(content="سؤال باللغة العربية"),
                    AIMessage(content="English previous reply"),
                ]
            )
        )
    )
    assert "لا تتوفر" in ar_text
    assert ar_cit == []

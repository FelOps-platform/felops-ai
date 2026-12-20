"""Unit tests for the P1 responder node."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from felops.domain.agent import HandoffReason
from felops.domain.conversation import ConversationMode
from felops.domain.events import EventType
from felops.domain.policy import Decision, PolicyDecision
from felops.domain.state import AgentState
from felops.domain.tools import ToolCall
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.nodes.responder import CANNED_REPLY, make_responder_node, responder
from felops.services.conversation_manager import ConversationManager


def _state(
    *,
    messages: list[HumanMessage | AIMessage] | None = None,
    guardrails_blocked: bool = False,
    handoff: HandoffReason | None = None,
    route: str | None = None,
    draft_answer: str | None = None,
    citations: list[dict[str, str]] | None = None,
    policy_decision: Decision | None = None,
    turn_tool_calls: list[ToolCall] | None = None,
    locale: str = "en",
    conversation_mode: str = "active",
) -> AgentState:
    return AgentState(
        workspace_id="ws-1",
        agent_id="agent-1",
        sub_agent_id="customer_support",
        locale=locale,
        conversation_mode=conversation_mode,  # type: ignore[arg-type]
        messages=[HumanMessage(content="Hello")] if messages is None else messages,
        guardrails_blocked=guardrails_blocked,
        handoff=handoff,
        route=route,  # type: ignore[arg-type]
        draft_answer=draft_answer,
        citations=citations or [],
        policy_decision=policy_decision,
        turn_tool_calls=turn_tool_calls or [],
    )


def _assert_contract(result: dict) -> tuple[str, list[dict]]:
    """Assert the base AIMessage + message.final contract and return (text, citations).

    Accepts 1 or 2 trace events: when a handoff.requested precedes message.final
    this helper finds message.final by event_type rather than by position.
    """
    assert len(result["messages"]) == 1
    ai_msg = result["messages"][0]
    assert isinstance(ai_msg, AIMessage)
    assert isinstance(ai_msg.id, str) and len(ai_msg.id) > 0

    final_events = [
        e for e in result["execution_trace"]
        if e.event_type == EventType.MESSAGE_FINAL.value
    ]
    assert len(final_events) == 1, "expected exactly one message.final event"
    trace = final_events[0]
    assert set(trace.data.keys()) == {"message_id", "text", "citations"}
    assert trace.data["message_id"] == ai_msg.id
    assert trace.data["text"] == ai_msg.content
    for forbidden in ("workspace_id", "agent_id", "sub_agent_id"):
        assert forbidden not in trace.data
    return trace.data["text"], trace.data["citations"]


def _assert_no_handoff_event(result: dict) -> None:
    """Assert no handoff.requested event was emitted."""
    assert not any(
        e.event_type == EventType.HANDOFF_REQUESTED.value
        for e in result["execution_trace"]
    ), "unexpected handoff.requested event"


def _assert_handoff_event(result: dict, *, reason: HandoffReason) -> None:
    """Assert exactly one handoff.requested event with the correct reason."""
    handoff_events = [
        e for e in result["execution_trace"]
        if e.event_type == EventType.HANDOFF_REQUESTED.value
    ]
    assert len(handoff_events) == 1, "expected exactly one handoff.requested event"
    assert handoff_events[0].data == {"reason": reason.value}
    # handoff.requested must appear before message.final in the trace list
    types = [e.event_type for e in result["execution_trace"]]
    assert types.index(EventType.HANDOFF_REQUESTED.value) < types.index(
        EventType.MESSAGE_FINAL.value
    ), "handoff.requested must precede message.final"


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


def test_script_neutral_fallback_uses_locale_and_keeps_english_default() -> None:
    node = make_responder_node(llm_configured=True)
    ar_text, _ = _assert_contract(
        node(_state(messages=[HumanMessage(content="#1042")], locale="ar-EG"))
    )
    assert "لا تتوفر" in ar_text

    en_text, _ = _assert_contract(node(_state(messages=[HumanMessage(content="#1042")])))
    assert "verified information" in en_text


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
    en_result = node(en_state)
    en_text, en_citations = _assert_contract(en_result)
    assert "can't perform" in en_text.lower()
    assert "human team member" not in en_text.lower()
    assert "Order cancelled" not in en_text
    assert en_citations == []
    _assert_no_handoff_event(en_result)

    ar_state = _state(
        messages=[HumanMessage(content="ألغ طلبي رقم ١٢٣")],
        route="task",
    )
    ar_result = node(ar_state)
    ar_text, ar_citations = _assert_contract(ar_result)
    assert "لا يمكنني تنفيذ" in ar_text
    assert "فريق الدعم البشري" not in ar_text
    assert ar_citations == []
    _assert_no_handoff_event(ar_result)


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


# ---------------------------------------------------------------------------
# handoff.requested event emission (§7.2)
# ---------------------------------------------------------------------------


def test_handoff_requested_emitted_for_assistance_requested() -> None:
    node = make_responder_node(llm_configured=True)
    result = node(_state(handoff=HandoffReason.ASSISTANCE_REQUESTED))
    _assert_contract(result)
    _assert_handoff_event(result, reason=HandoffReason.ASSISTANCE_REQUESTED)


def test_handoff_requested_emitted_for_low_confidence() -> None:
    node = make_responder_node(llm_configured=True)
    result = node(_state(handoff=HandoffReason.LOW_CONFIDENCE))
    _assert_contract(result)
    _assert_handoff_event(result, reason=HandoffReason.LOW_CONFIDENCE)


def test_low_confidence_fallback_emits_handoff_requested_without_existing_handoff() -> None:
    node = make_responder_node(llm_configured=True)
    result = node(_state(messages=[HumanMessage(content="Unanswerable question?")]))
    _assert_contract(result)
    _assert_handoff_event(result, reason=HandoffReason.LOW_CONFIDENCE)
    assert result["handoff"] == HandoffReason.LOW_CONFIDENCE


def test_handoff_requested_emitted_for_tool_failed() -> None:
    node = make_responder_node(llm_configured=True)
    result = node(_state(handoff=HandoffReason.TOOL_FAILED))
    _assert_contract(result)
    _assert_handoff_event(result, reason=HandoffReason.TOOL_FAILED)


def test_handoff_requested_emitted_for_connector_not_connected() -> None:
    node = make_responder_node(llm_configured=True)
    result = node(_state(handoff=HandoffReason.CONNECTOR_NOT_CONNECTED))
    _assert_contract(result)
    _assert_handoff_event(result, reason=HandoffReason.CONNECTOR_NOT_CONNECTED)


def test_handoff_requested_reason_value_matches_wire_format() -> None:
    """The reason string on the wire must match the HandoffReason StrEnum value."""
    node = make_responder_node(llm_configured=True)
    for reason in HandoffReason:
        result = node(_state(handoff=reason))
        handoff_events = [
            e for e in result["execution_trace"]
            if e.event_type == EventType.HANDOFF_REQUESTED.value
        ]
        assert handoff_events[0].data["reason"] == reason.value


def test_no_handoff_requested_when_guardrails_blocked() -> None:
    """guardrails_blocked is a refusal, not a human handoff — no handoff.requested."""
    node = make_responder_node(llm_configured=True)
    result = node(_state(guardrails_blocked=True))
    _assert_contract(result)
    _assert_no_handoff_event(result)
    assert len(result["execution_trace"]) == 1


def test_no_handoff_requested_for_task_fallback() -> None:
    """task route fallback has no state.handoff set — no handoff.requested."""
    node = make_responder_node(llm_configured=True)
    result = node(_state(route="task"))
    _assert_contract(result)
    _assert_no_handoff_event(result)
    assert len(result["execution_trace"]) == 1


def test_no_handoff_requested_for_greeting() -> None:
    node = make_responder_node(llm_configured=True)
    result = node(_state(route="greeting"))
    _assert_contract(result)
    _assert_no_handoff_event(result)
    assert len(result["execution_trace"]) == 1


def test_no_handoff_requested_for_grounded_answer() -> None:
    node = make_responder_node(llm_configured=True)
    result = node(
        _state(
            route="question",
            draft_answer="Delivery takes 2 days.",
            citations=[{"chunk_id": "c1", "source_id": "s1", "source_name": "FAQ"}],
        )
    )
    _assert_contract(result)
    _assert_no_handoff_event(result)
    assert len(result["execution_trace"]) == 1


def test_handoff_requested_precedes_message_final_in_trace() -> None:
    """Order guarantee: handoff.requested must come before message.final."""
    node = make_responder_node(llm_configured=True)
    result = node(_state(handoff=HandoffReason.LOW_CONFIDENCE))
    types = [e.event_type for e in result["execution_trace"]]
    assert types == [
        EventType.HANDOFF_REQUESTED.value,
        EventType.MESSAGE_FINAL.value,
    ]


def test_graph_v2_policy_outcomes_and_tool_draft_en_and_ar() -> None:
    node = make_responder_node(llm_configured=True)

    apr_en, _ = _assert_contract(
        node(
            _state(
                messages=[HumanMessage(content="Send my invoice")],
                policy_decision=Decision(
                    decision=PolicyDecision.REQUIRE_APPROVAL, reason="requires_approval"
                ),
            )
        )
    )
    assert "approval" in apr_en.lower()

    apr_ar, _ = _assert_contract(
        node(
            _state(
                messages=[HumanMessage(content="أرسل لي الفاتورة")],
                policy_decision=Decision(
                    decision=PolicyDecision.REQUIRE_APPROVAL, reason="requires_approval"
                ),
            )
        )
    )
    assert "موافقة" in apr_ar

    denied_en, _ = _assert_contract(
        node(
            _state(
                messages=[HumanMessage(content="Refund my order")],
                policy_decision=Decision(
                    decision=PolicyDecision.DENY, reason="out_of_effective_set"
                ),
            )
        )
    )
    assert "not authorized" in denied_en.lower()

    bad_args_ar, _ = _assert_contract(
        node(
            _state(
                messages=[HumanMessage(content="تحقق من طلبي")],
                policy_decision=Decision(
                    decision=PolicyDecision.DENY, reason="invalid_arguments"
                ),
            )
        )
    )
    assert "تفاصيل" in bad_args_ar

    # A task route whose tool succeeded must release draft_answer instead of task_fallback.
    succeeded_call = ToolCall(
        tool_id="lookup_order",
        idem_key="idem-1",
        outcome={"status": "succeeded", "data": {"status": "shipped"}},
    )
    tool_text, _ = _assert_contract(
        node(
            _state(
                messages=[HumanMessage(content="Look up order #1042")],
                route="task",
                draft_answer="Order #1042 is shipped.",
                turn_tool_calls=[succeeded_call],
            )
        )
    )
    assert tool_text == "Order #1042 is shipped."

    # Script-neutral follow-up (e.g. "#1042") keeps Arabic from the previous human turn.
    neutral_ar, _ = _assert_contract(
        node(
            _state(
                messages=[
                    HumanMessage(content="تحقق من حالة طلبي"),
                    AIMessage(content="ما هو رقم الطلب؟"),
                    HumanMessage(content="#1042"),
                ],
                handoff=HandoffReason.TOOL_FAILED,
            )
        )
    )
    assert "تحويل" in neutral_ar

    # Bare Latin reference IDs (e.g., TRK8812, INV-2210, CASE-5512) also keep Arabic context,
    # whereas an actual English sentence switches back to English.
    for ref_id in ("TRK8812", "INV-2210", "CASE-5512"):
        ref_ar, _ = _assert_contract(
            node(
                _state(
                    messages=[
                        HumanMessage(content="أرسل لي الفاتورة"),
                        AIMessage(content="ما رقم الفاتورة؟"),
                        HumanMessage(content=ref_id),
                    ],
                    policy_decision=Decision(
                        decision=PolicyDecision.REQUIRE_APPROVAL, reason="requires_approval"
                    ),
                )
            )
        )
        assert "موافقة" in ref_ar

    switched_en, _ = _assert_contract(
        node(
            _state(
                messages=[
                    HumanMessage(content="أرسل لي الفاتورة"),
                    AIMessage(content="ما رقم الفاتورة؟"),
                    HumanMessage(content="Actually send INV-2210 in English please"),
                ],
                policy_decision=Decision(
                    decision=PolicyDecision.REQUIRE_APPROVAL, reason="requires_approval"
                ),
            )
        )
    )
    assert "approval" in switched_en.lower()


def test_duplicate_tool_call_reply_uses_the_prior_successful_result() -> None:
    node = make_responder_node(llm_configured=True)
    prior = ToolCall(
        call_id="call-1",
        tool_id="lookup_order",
        arguments={"order_number": "#1042"},
        params_hash="sha256:prior",
        idem_key="idem-prior",
        outcome={
            "status": "succeeded",
            "data": {"status": "shipped", "tracking_number": "TRK8812"},
        },
    )
    text, _ = _assert_contract(
        node(
            _state(
                route="task",
                policy_decision=Decision(
                    decision=PolicyDecision.DENY,
                    reason="duplicate_tool_call",
                ),
                turn_tool_calls=[prior],
            )
        )
    )
    assert "authorized" not in text.lower()
    assert "shipped" in text
    assert "TRK8812" in text


def test_deny_approval_reasons_en_and_ar() -> None:
    """DENY reasons for approval outcomes reply EN and AR without a handoff."""
    node = make_responder_node(llm_configured=True)
    cases = [
        ("approval_rejected", "rejected", "رفض"),
        ("approval_expired", "expired", "صلاحية"),
        ("approval_tool_revoked", "no longer authorized", "لم يعد"),
        ("approval_params_mismatch", "could not be verified", "معاملات"),
        ("approval_invalid_resume", "rejected", "رفض"),
        (
            "approval_invalid_resume_config",
            "configuration could not be verified",
            "إعدادات المساعد",
        ),
    ]
    for reason, en_fragment, ar_fragment in cases:
        en_result = node(
            _state(
                messages=[HumanMessage(content="Please do the action")],
                policy_decision=Decision(
                    decision=PolicyDecision.DENY, reason=reason
                ),
            )
        )
        en_text, en_citations = _assert_contract(en_result)
        assert en_fragment in en_text.lower()
        assert en_citations == []
        _assert_no_handoff_event(en_result)

        ar_result = node(
            _state(
                messages=[HumanMessage(content="نفذ الإجراء المطلوب")],
                policy_decision=Decision(
                    decision=PolicyDecision.DENY, reason=reason
                ),
            )
        )
        ar_text, ar_citations = _assert_contract(ar_result)
        assert ar_fragment in ar_text
        assert ar_citations == []
        _assert_no_handoff_event(ar_result)


def test_handoff_transitions_active_mode_to_assistance_requested() -> None:
    node = make_responder_node(llm_configured=True)
    for state in (
        _state(handoff=HandoffReason.ASSISTANCE_REQUESTED, conversation_mode="active"),
        _state(handoff=HandoffReason.TOOL_FAILED, conversation_mode="active"),
        _state(
            messages=[HumanMessage(content="Unanswerable question?")],
            conversation_mode="active",
        ),
    ):
        result = node(state)
        assert result["conversation_mode"] == "assistance_requested"


def test_handoff_never_overwrites_human_control_or_closed() -> None:
    node = make_responder_node(llm_configured=True)
    for mode in ("human_control", "closed"):
        result = node(
            _state(handoff=HandoffReason.ASSISTANCE_REQUESTED, conversation_mode=mode)
        )
        assert "conversation_mode" not in result


def test_non_handoff_does_not_set_conversation_mode() -> None:
    node = make_responder_node(llm_configured=True)
    result = node(_state(route="greeting", conversation_mode="active"))
    assert "conversation_mode" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "live_mode", [ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED]
)
async def test_async_responder_suppresses_reply_and_handoff_when_live_mode_is_silent(
    live_mode: ConversationMode,
) -> None:
    cm = ConversationManager()
    ctx = WorkspaceContext(workspace_id="ws-1")
    await cm.set_mode(ctx, "conv-silent", live_mode, actor="operator-1")
    node = make_responder_node(llm_configured=True, conversation_manager=cm)
    state = _state(
        handoff=HandoffReason.ASSISTANCE_REQUESTED,
        draft_answer="Should never be emitted",
        conversation_mode="active",
    ).model_copy(update={"conversation_id": "conv-silent"})

    result = await node(state)
    assert result == {
        "conversation_mode": live_mode.value,
        "handoff": None,
        "sub_agent_id": "customer_support",
    }
    assert "messages" not in result
    assert "execution_trace" not in result


@pytest.mark.asyncio
async def test_async_responder_preserves_active_transitions_and_sub_agent() -> None:
    cm = ConversationManager()
    ctx = WorkspaceContext(workspace_id="ws-1")
    await cm.get_or_create_thread(ctx, "conv-active")
    node = make_responder_node(llm_configured=True, conversation_manager=cm)

    handoff_state = _state(
        handoff=HandoffReason.ASSISTANCE_REQUESTED,
        conversation_mode="active",
    ).model_copy(update={"conversation_id": "conv-active"})
    handoff_result = await node(handoff_state)
    _assert_contract(handoff_result)
    _assert_handoff_event(handoff_result, reason=HandoffReason.ASSISTANCE_REQUESTED)
    assert handoff_result["conversation_mode"] == "assistance_requested"
    assert handoff_result["sub_agent_id"] == "customer_support"

    greeting_state = _state(
        route="greeting",
        conversation_mode="active",
    ).model_copy(update={"conversation_id": "conv-active"})
    greeting_result = await node(greeting_state)
    _assert_contract(greeting_result)
    _assert_no_handoff_event(greeting_result)
    assert greeting_result["conversation_mode"] == "active"
    assert greeting_result["sub_agent_id"] == "customer_support"


@pytest.mark.asyncio
async def test_async_responder_fails_closed_when_get_thread_raises() -> None:
    class _FailingCM(ConversationManager):
        async def get_thread(self, ctx, conversation_id):  # noqa: ANN001
            raise RuntimeError("db down")

    node = make_responder_node(llm_configured=True, conversation_manager=_FailingCM())
    state = _state(route="greeting").model_copy(update={"conversation_id": "conv-err"})
    with pytest.raises(RuntimeError, match="db down"):
        await node(state)

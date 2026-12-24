"""Responder node — P1 final response formatting and P0 stub compatibility (§6.2, §6.3).

In P0 (``llm_configured=False`` and no draft/handoff/route override), returns
``CANNED_REPLY`` so the walking skeleton remains observable without a live LLM.

In P1 (``llm_configured=True``), formats the finalized ``AIMessage`` and
``message.final`` trace event from the deterministic priority chain over
guardrails, handoff state, route fallbacks, and the reasoner's grounded draft.

Event emission (§7.2):
  - ``handoff.requested`` with ``{reason}`` is emitted **before** ``message.final``
    whenever a handoff reason is set. Guardrails-blocked and task-fallback
    branches carry no handoff reason and therefore do not emit this event.
  - ``message.final`` with ``{message_id, text, citations}`` is always emitted.

Import rule: only ``felops.domain`` and ``felops.ports`` (plus ``langchain_core``,
``langgraph``, and stdlib) may be imported here.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import AIMessage

from felops.domain.agent import HandoffReason
from felops.domain.conversation import SILENT_CONVERSATION_MODES, ConversationMode
from felops.domain.events import EventType
from felops.domain.policy import PolicyDecision
from felops.domain.state import AgentState, TraceEvent
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.nodes._message_utils import (
    latest_human_text,
    resolve_expected_language,
)
from felops.ports.conversations import ConversationManagerPort
from felops.ports.prompts import PromptNotFound, PromptStore

logger = logging.getLogger(__name__)

_SILENT_MODES: frozenset[str] = frozenset(
    mode.value for mode in SILENT_CONVERSATION_MODES
)

# P0 canned reply — preserved when LLM is not configured and no draft/fallback applies.
CANNED_REPLY = "I received your message. (stub reply — LLM not wired yet)"

_MESSAGES: dict[str, dict[str, str]] = {
    "blocked": {
        "en": (
            "I cannot process that request as written. "
            "Please rephrase your question or ask to speak with a human agent."
        ),
        "ar": (
            "لا يمكنني معالجة هذا الطلب بصيغته الحالية. "
            "يرجى إعادة صياغة سؤالك أو طلب التحدث مع أحد موظفي الدعم."
        ),
    },
    "assistance_requested": {
        "en": "I'll connect you with a human support specialist who can assist you further.",
        "ar": "سأقوم بتحويلك إلى أحد ممثلي خدمة العملاء لمساعدتك بشكل أفضل.",
    },
    "low_confidence": {
        "en": (
            "I don't have enough verified information to answer that accurately. "
            "A human specialist can help you with this."
        ),
        "ar": (
            "لا تتوفر لدي معلومات مؤكدة كافية للإجابة عن ذلك بدقة. "
            "يمكن لأحد موظفي الدعم مساعدتك في هذا الأمر."
        ),
    },
    "handoff_generic": {
        "en": "I'm handing this conversation over to a human specialist to assist you.",
        "ar": "سأقوم بتحويل هذه المحادثة إلى أحد المختصين لمساعدتك.",
    },
    "task_fallback": {
        "en": (
            "I can't perform that action automatically yet. "
            "Please contact support if you need help completing it."
        ),
        "ar": (
            "لا يمكنني تنفيذ هذا الإجراء تلقائيًا في الوقت الحالي. "
            "يُرجى التواصل مع الدعم إذا كنت بحاجة إلى مساعدة."
        ),
    },
    "tool_failed": {
        "en": (
            "I couldn't complete that action due to a system issue. "
            "I'm handing this conversation over to a human specialist to assist you."
        ),
        "ar": (
            "تعذر إتمام هذا الإجراء بسبب مشكلة فنية. "
            "سأقوم بتحويل هذه المحادثة إلى أحد المختصين لمساعدتك."
        ),
    },
    "connector_not_connected": {
        "en": (
            "That service is currently unavailable. "
            "I'm handing this conversation over to a human specialist to assist you."
        ),
        "ar": (
            "هذه الخدمة غير متصلة حاليًا. "
            "سأقوم بتحويل هذه المحادثة إلى أحد المختصين لمساعدتك."
        ),
    },
    "approval_required": {
        "en": (
            "This action requires human approval before it can be carried out. "
            "I cannot complete it automatically right now."
        ),
        "ar": (
            "يتطلب هذا الإجراء موافقة بشرية قبل تنفيذه، "
            "ولا يمكنني إكماله تلقائيًا في الوقت الحالي."
        ),
    },
    "tool_denied": {
        "en": "I'm not authorized to perform that action for this agent.",
        "ar": "لست مخولًا بتنفيذ هذا الإجراء لهذا المساعد.",
    },
    "duplicate_tool_result": {
        "en": "Here is the result from the completed tool call: ",
        "ar": "إليك نتيجة الإجراء المكتمل: ",
    },
    "tool_invalid_args": {
        "en": (
            "I couldn't run that action because some required details were missing "
            "or invalid. Could you please double-check and share the exact details?"
        ),
        "ar": (
            "تعذر تنفيذ هذا الإجراء لوجود تفاصيل ناقصة أو غير صالحة. "
            "هل يمكنك التحقق ومشاركة التفاصيل الصحيحة؟"
        ),
    },
    "approval_rejected": {
        "en": "The requested action was rejected and will not be executed.",
        "ar": "تم رفض الإجراء المطلوب ولن يتم تنفيذه.",
    },
    "approval_expired": {
        "en": (
            "The approval request has expired, so this action was not executed. "
            "Please submit a new request if you still need it."
        ),
        "ar": (
            "انتهت صلاحية طلب الموافقة، لذا لم يتم تنفيذ هذا الإجراء. "
            "يُرجى إرسال طلب جديد إذا كنت لا تزال بحاجة إليه."
        ),
    },
    "approval_tool_revoked": {
        "en": (
            "This action is no longer authorized for this agent and could not be executed."
        ),
        "ar": "لم يعد هذا الإجراء مخولًا لهذا المساعد ولا يمكن تنفيذه.",
    },
    "approval_params_mismatch": {
        "en": (
            "The action parameters could not be verified, so it was stopped for safety."
        ),
        "ar": "تعذر التحقق من معاملات الإجراء، لذا تم إيقافه حفاظًا على السلامة.",
    },
    "approval_invalid_resume_config": {
        "en": (
            "The updated agent configuration could not be verified, "
            "so this action was not executed."
        ),
        "ar": "تعذر التحقق من إعدادات المساعد المحدّثة، لذا لم يتم تنفيذ هذا الإجراء.",
    },
    "clarification": {
        "en": "Could you please share what you need help with today?",
        "ar": "هل يمكنك توضيح كيف يمكنني مساعدتك اليوم؟",
    },
    "greeting": {
        "en": "Hello! How can I help you today?",
        "ar": "مرحبًا! كيف يمكنني مساعدتك اليوم؟",
    },
}


def _tool_succeeded(state: AgentState) -> bool:
    return any((call.outcome or {}).get("status") == "succeeded" for call in state.turn_tool_calls)


def _has_completed_knowledge_answer(state: AgentState) -> bool:
    return (
        state.plan is not None
        and state.plan.is_complete()
        and any(s.tool_id is None and s.status == "done" for s in state.plan.steps)
        and isinstance(state.draft_answer, str)
        and bool(state.draft_answer.strip())
    )


def _duplicate_tool_result(state: AgentState) -> str:
    results: list[str] = []
    for call in state.turn_tool_calls:
        outcome = call.outcome or {}
        if outcome.get("status") != "succeeded":
            continue
        data = json.dumps(outcome.get("data"), ensure_ascii=False, sort_keys=True, default=str)
        results.append(f"{call.tool_id}: {data[:8000]}")
    return "\n".join(results)


def _localized(key: str, *, is_arabic: bool) -> str:
    lang = "ar" if is_arabic else "en"
    return _MESSAGES[key][lang]


# Map DENY reasons to reply keys; unlisted reasons fall back to "tool_denied".
_DENY_REASON_TO_KEY: dict[str, str] = {
    "approval_rejected": "approval_rejected",
    "approval_expired": "approval_expired",
    "approval_tool_revoked": "approval_tool_revoked",
    "approval_params_mismatch": "approval_params_mismatch",
    "approval_invalid_resume": "approval_rejected",
    "approval_invalid_resume_config": "approval_invalid_resume_config",
    "invalid_arguments": "tool_invalid_args",
}


def _select_reply_with_meta(
    state: AgentState,
    *,
    llm_configured: bool,
) -> tuple[str, list[dict[str, Any]], bool]:
    """Return ``(text, citations, is_platform_template)`` for the turn."""
    human_text = latest_human_text(state, separator="\n")
    is_arabic = resolve_expected_language(state) == "ar"

    if state.guardrails_blocked:
        return _localized("blocked", is_arabic=is_arabic), [], True

    if state.handoff == HandoffReason.ASSISTANCE_REQUESTED:
        return _localized("assistance_requested", is_arabic=is_arabic), [], True

    if state.handoff == HandoffReason.LOW_CONFIDENCE:
        return _localized("low_confidence", is_arabic=is_arabic), [], True

    if state.handoff == HandoffReason.TOOL_FAILED:
        return _localized("tool_failed", is_arabic=is_arabic), [], True

    if state.handoff == HandoffReason.CONNECTOR_NOT_CONNECTED:
        return _localized("connector_not_connected", is_arabic=is_arabic), [], True

    if state.handoff is not None:
        return _localized("handoff_generic", is_arabic=is_arabic), [], True

    decision = state.policy_decision
    if decision is not None:
        if decision.decision is PolicyDecision.REQUIRE_APPROVAL:
            return _localized("approval_required", is_arabic=is_arabic), [], True
        if decision.decision is PolicyDecision.DENY:
            if decision.reason == "duplicate_tool_call":
                result = _duplicate_tool_result(state)
                if result:
                    return (
                        _localized("duplicate_tool_result", is_arabic=is_arabic) + result,
                        [],
                        False,
                    )
                return _localized("low_confidence", is_arabic=is_arabic), [], True
            key = _DENY_REASON_TO_KEY.get(decision.reason or "", "tool_denied")
            return _localized(key, is_arabic=is_arabic), [], True

    if (
        state.route == "task"
        and not _tool_succeeded(state)
        and not state.needs_clarification
        and not _has_completed_knowledge_answer(state)
    ):
        return _localized("task_fallback", is_arabic=is_arabic), [], True

    if state.route == "greeting":
        if not human_text.strip():
            return _localized("clarification", is_arabic=is_arabic), [], True
        return _localized("greeting", is_arabic=is_arabic), [], True

    if isinstance(state.draft_answer, str) and state.draft_answer.strip():
        return state.draft_answer, list(state.citations), False

    if not llm_configured:
        return CANNED_REPLY, [], True

    return _localized("low_confidence", is_arabic=is_arabic), [], True


def _select_reply(
    state: AgentState,
    *,
    llm_configured: bool,
) -> tuple[str, list[dict[str, Any]]]:
    text, citations, _ = _select_reply_with_meta(state, llm_configured=llm_configured)
    return text, citations


def _resolve_responder_version(
    prompt_store: PromptStore | None, sub_agent_id: str | None
) -> str | None:
    if prompt_store is None:
        return None
    try:
        resolved = prompt_store.resolve("responder", sub_agent_id)
    except PromptNotFound:
        logger.debug("responder prompt missing: responder")
        return None
    return resolved.version if resolved.template.strip() else None


def _build_responder_update(
    state: AgentState,
    *,
    llm_configured: bool,
    effective_mode: str,
    prompt_store: PromptStore | None = None,
    sub_agent_id: str | None = None,
    defer_final_emission: bool = False,
) -> dict[str, Any]:
    """Build the finalized AIMessage and trace events (or deferred candidate fields).

    Trace events (in order, §7.2):
      1. ``handoff.requested`` with ``{reason}`` — only when ``handoff``
         is set (i.e. any branch that hands off to a human specialist).
      2. ``message.final`` with ``{message_id, text, citations}`` — always.

    Guardrails-blocked and task-fallback branches carry no ``handoff`` in
    state and therefore emit only ``message.final``. When
    ``defer_final_emission=True``, candidate fields are written instead so
    ``guardrails_out`` emits the final message, trace events, and prompt
    version history after output screening.
    """
    text, citations, is_platform_template = _select_reply_with_meta(
        state, llm_configured=llm_configured
    )
    is_arabic = resolve_expected_language(state) == "ar"
    low_confidence_fallback = (
        state.handoff is None
        and llm_configured
        and not (isinstance(state.draft_answer, str) and state.draft_answer.strip())
        and text == _localized("low_confidence", is_arabic=is_arabic)
    )
    handoff = (
        state.handoff
        or (HandoffReason.LOW_CONFIDENCE if low_confidence_fallback else None)
    )

    effective_sub_agent = sub_agent_id if sub_agent_id is not None else state.sub_agent_id
    version = _resolve_responder_version(prompt_store, effective_sub_agent)
    merged_versions = dict(state.prompt_versions)
    if version is not None:
        merged_versions["responder"] = version

    if defer_final_emission:
        update: dict[str, Any] = {
            "candidate_reply": text,
            "candidate_citations": citations,
            "candidate_is_platform_template": is_platform_template,
            "responder_silent": False,
            "handoff": handoff,
        }
        if handoff is not None and effective_mode == ConversationMode.ACTIVE.value:
            update["conversation_mode"] = ConversationMode.ASSISTANCE_REQUESTED.value
        if version is not None:
            update["prompt_versions"] = merged_versions
        return update

    message_id = str(uuid.uuid4())
    reply = AIMessage(content=text, id=message_id)

    trace_events: list[TraceEvent] = []

    # §7.2: emit handoff.requested before message.final on any human handoff.
    if handoff is not None:
        trace_events.append(
            TraceEvent(
                event_type=EventType.HANDOFF_REQUESTED.value,
                data={"reason": handoff.value},
            )
        )

    trace_events.append(
        TraceEvent(
            event_type=EventType.MESSAGE_FINAL.value,
            data={
                "message_id": message_id,
                "text": text,
                "citations": citations,
            },
        )
    )

    update = {
        "messages": [reply],
        "execution_trace": trace_events,
        "handoff": handoff,
    }
    if handoff is not None and effective_mode == ConversationMode.ACTIVE.value:
        update["conversation_mode"] = ConversationMode.ASSISTANCE_REQUESTED.value
    if version is not None:
        update["prompt_versions"] = merged_versions
    if merged_versions:
        update["prompt_version_history"] = [
            {
                "message_id": message_id,
                "sub_agent_id": effective_sub_agent,
                "versions": merged_versions,
            }
        ]
    return update


def make_responder_node(
    *,
    llm_configured: bool = False,
    prompt_store: PromptStore | None = None,
    conversation_manager: ConversationManagerPort | None = None,
    defer_final_emission: bool = False,
) -> Callable[[AgentState], dict[str, Any] | Awaitable[dict[str, Any]]]:
    """Create a responder node with P0 stub or P1 fallback behavior.

    Response selection remains deterministic; the recorded ``responder`` hash tracks
    template resolution by ``sub_agent_id`` rather than active LLM synthesis.
    """
    if conversation_manager is None:

        def responder_node(state: AgentState) -> dict[str, Any]:
            return _build_responder_update(
                state,
                llm_configured=llm_configured,
                effective_mode=state.conversation_mode,
                prompt_store=prompt_store,
                defer_final_emission=defer_final_emission,
            )

        return responder_node

    async def async_responder_node(state: AgentState) -> dict[str, Any]:
        thread = None
        if state.conversation_id.strip():
            thread = await conversation_manager.get_thread(
                WorkspaceContext(workspace_id=state.workspace_id),
                state.conversation_id,
            )
        effective_mode = (
            thread.mode.value if thread is not None else state.conversation_mode
        )
        if effective_mode in _SILENT_MODES:
            update: dict[str, Any] = {
                "conversation_mode": effective_mode,
                "handoff": None,
            }
            if defer_final_emission:
                update["responder_silent"] = True
                update["candidate_reply"] = None
                update["candidate_citations"] = []
                update["candidate_is_platform_template"] = False
            if thread is not None:
                update["sub_agent_id"] = thread.active_sub_agent_id
            return update

        effective_sub_agent = (
            thread.active_sub_agent_id if thread is not None else state.sub_agent_id
        )
        update = _build_responder_update(
            state,
            llm_configured=llm_configured,
            effective_mode=effective_mode,
            prompt_store=prompt_store,
            sub_agent_id=effective_sub_agent,
            defer_final_emission=defer_final_emission,
        )
        if thread is not None:
            if "conversation_mode" not in update:
                update["conversation_mode"] = effective_mode
            update["sub_agent_id"] = thread.active_sub_agent_id
        return update

    return async_responder_node


responder = make_responder_node(llm_configured=False)

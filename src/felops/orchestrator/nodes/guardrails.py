"""Input and output guardrail nodes (Task 1.5, Task 4.6).

``guardrails_in`` resets all per-turn transient channels so checkpointed state
from prior turns never leaks into a short-circuited turn, skips screening on
silent modes (``human_control``, ``closed``), and runs ``GuardrailsPort`` (plus
any optional ``block_predicate``) on the latest human message.

``guardrails_out`` screens ``responder``'s candidate reply via
``GuardrailsPort`` when guardrails are wired and the turn was not already
input-blocked or silent, replaces violating drafts with a localized safe
fallback (clearing citations), and emits the finalized ``AIMessage``, ordered
``execution_trace`` (``handoff.requested`` before ``message.final``), and
``prompt_version_history``.

Logs contain only sanitized metadata (``workspace_id``, ``conversation_id``,
``rule_ids``, ``categories``); raw customer input, violating drafts, and
violation reasons are never copied into logs or ``execution_trace``.

Import rule: only felops.domain and felops.ports (plus langchain_core,
langgraph, and stdlib) are imported here.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import AIMessage

from felops.domain.conversation import SILENT_CONVERSATION_MODES
from felops.domain.events import EventType
from felops.domain.guardrails import (
    GuardrailInputContext,
    GuardrailOutputContext,
)
from felops.domain.state import AgentState, TraceEvent
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.nodes._message_utils import (
    latest_human_text,
    resolve_expected_language,
)
from felops.ports.conversations import ConversationManagerPort
from felops.ports.guardrails import GuardrailsPort

logger = logging.getLogger(__name__)

_SILENT_MODE_VALUES: frozenset[str] = frozenset(
    mode.value for mode in SILENT_CONVERSATION_MODES
)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")

_OUTPUT_FALLBACK: dict[str, str] = {
    "en": (
        "I cannot share that response as generated. "
        "Please rephrase your request or ask to speak with a human agent."
    ),
    "ar": (
        "لا يمكنني تقديم هذا الرد بصيغته الحالية. "
        "يُرجى إعادة صياغة طلبك أو طلب التحدث مع أحد موظفي الدعم."
    ),
}


def _is_silent_mode(mode: str) -> bool:
    return mode in _SILENT_MODE_VALUES


def _sanitize_log_value(value: str) -> str:
    def _escape(match: re.Match[str]) -> str:
        code = ord(match.group(0))
        return f"\\x{code:02x}" if code <= 0xFF else f"\\u{code:04x}"

    return _CONTROL_CHAR_RE.sub(_escape, value)


def _cleared_candidate_fields() -> dict[str, Any]:
    return {
        "candidate_reply": None,
        "candidate_citations": [],
        "candidate_is_platform_template": False,
        "responder_silent": False,
    }


def _reset_transient_state() -> dict[str, Any]:
    """Fresh per-turn defaults so checkpointed turns never leak stale values."""
    return {
        "guardrails_blocked": False,
        "guardrails_input_result": None,
        "guardrails_output_result": None,
        "guardrails_output_blocked": False,
        "candidate_reply": None,
        "candidate_citations": [],
        "candidate_is_platform_template": False,
        "responder_silent": False,
        "route": None,
        "retrieved_context": [],
        "draft_answer": None,
        "citations": [],
        "confidence": 0.0,
        "handoff": None,
        # Graph v2 per-turn planner channels.
        "plan": None,
        "plan_step_args": {},
        "plan_started_at": None,
        "plan_elapsed_seconds": 0.0,
        # Graph v2 per-turn tool pipeline channels.
        "proposed_tool_call": None,
        "selected_tool_call": None,
        "policy_decision": None,
        "tool_selection_error": None,
        "turn_tool_calls": [],
        "needs_clarification": False,
        "active_approval_id": None,
        "approved_by": None,
        "prompt_versions": {},
    }


def _apply_input_guardrails(
    state: AgentState,
    *,
    effective_sub_agent_id: str,
    guardrails: GuardrailsPort | None,
    block_predicate: Callable[[str], bool] | None,
    update: dict[str, Any],
) -> None:
    if guardrails is None and block_predicate is None:
        return
    text = latest_human_text(state)
    if guardrails is not None:
        ctx = GuardrailInputContext(
            workspace_id=state.workspace_id,
            agent_id=state.agent_id,
            sub_agent_id=effective_sub_agent_id,
            channel=state.channel,
            locale=state.locale,
            agent_config=state.agent_config,
        )
        result = guardrails.check_input(text, ctx)
        update["guardrails_input_result"] = result
        if result.blocked:
            update["guardrails_blocked"] = True
            rule_ids = [_sanitize_log_value(v.rule_id) for v in result.violations]
            categories = sorted(
                {_sanitize_log_value(v.category.value) for v in result.violations}
            )
            logger.warning(
                "guardrails_in blocked message workspace_id=%s conversation_id=%s "
                "rule_ids=%s categories=%s",
                _sanitize_log_value(state.workspace_id),
                _sanitize_log_value(state.conversation_id),
                rule_ids,
                categories,
            )
    if not update["guardrails_blocked"] and block_predicate is not None:
        if block_predicate(text):
            update["guardrails_blocked"] = True
            logger.warning(
                "guardrails_in blocked message workspace_id=%s conversation_id=%s "
                "rule_ids=%s categories=%s",
                _sanitize_log_value(state.workspace_id),
                _sanitize_log_value(state.conversation_id),
                ["predicate"],
                ["predicate"],
            )


def make_guardrails_in_node(
    *,
    guardrails: GuardrailsPort | None = None,
    block_predicate: Callable[[str], bool] | None = None,
    conversation_manager: ConversationManagerPort | None = None,
) -> Callable[[AgentState], dict[str, Any] | Awaitable[dict[str, Any]]]:
    """Build the input guardrails node.

    Parameters
    ----------
    guardrails:
        Optional ``GuardrailsPort`` evaluated against the latest human message
        for non-silent turns.
    block_predicate:
        Optional callable receiving the latest human message text.  When it
        returns ``True`` the turn is blocked; ``None`` disables the predicate.
    conversation_manager:
        Optional conversation manager port.  When supplied, the returned node
        is async and refreshes ``conversation_mode`` and ``sub_agent_id`` from
        the durable thread before deciding whether to run input checks.
    """

    if conversation_manager is None:

        def guardrails_in_node(state: AgentState) -> dict[str, Any]:
            update = _reset_transient_state()
            if _is_silent_mode(state.conversation_mode):
                return update
            _apply_input_guardrails(
                state,
                effective_sub_agent_id=state.sub_agent_id,
                guardrails=guardrails,
                block_predicate=block_predicate,
                update=update,
            )
            return update

        return guardrails_in_node

    async def async_guardrails_in_node(state: AgentState) -> dict[str, Any]:
        update = _reset_transient_state()
        effective_mode = state.conversation_mode
        effective_sub_agent_id = state.sub_agent_id
        if state.conversation_id.strip():
            thread = await conversation_manager.get_thread(
                WorkspaceContext(workspace_id=state.workspace_id),
                state.conversation_id,
            )
            if thread is not None:
                effective_mode = thread.mode.value
                effective_sub_agent_id = thread.active_sub_agent_id
                update["conversation_mode"] = effective_mode
                update["sub_agent_id"] = effective_sub_agent_id
        if _is_silent_mode(effective_mode):
            return update
        _apply_input_guardrails(
            state,
            effective_sub_agent_id=effective_sub_agent_id,
            guardrails=guardrails,
            block_predicate=block_predicate,
            update=update,
        )
        return update

    return async_guardrails_in_node


def _build_guardrails_out_update(
    state: AgentState,
    *,
    guardrails: GuardrailsPort | None,
    effective_sub_agent_id: str,
) -> dict[str, Any]:
    update = _cleared_candidate_fields()
    if state.responder_silent or state.candidate_reply is None:
        if state.responder_silent:
            update["draft_answer"] = None
            update["citations"] = []
        return update

    expected_lang = resolve_expected_language(state)
    final_text = state.candidate_reply
    final_citations = list(state.candidate_citations)

    if guardrails is not None and not state.guardrails_blocked:
        ctx = GuardrailOutputContext(
            workspace_id=state.workspace_id,
            agent_id=state.agent_id,
            sub_agent_id=effective_sub_agent_id,
            channel=state.channel,
            locale=state.locale,
            expected_language=expected_lang,
            agent_config=state.agent_config,
            is_platform_template=state.candidate_is_platform_template,
            retrieved_context_present=bool(state.retrieved_context),
        )
        result = guardrails.check_output(final_text, ctx)
        update["guardrails_output_result"] = result
        if result.blocked:
            update["guardrails_output_blocked"] = True
            update["draft_answer"] = None
            update["citations"] = []
            final_text = _OUTPUT_FALLBACK[expected_lang]
            final_citations = []
            rule_ids = [_sanitize_log_value(v.rule_id) for v in result.violations]
            categories = sorted(
                {_sanitize_log_value(v.category.value) for v in result.violations}
            )
            logger.warning(
                "guardrails_out blocked reply workspace_id=%s conversation_id=%s "
                "rule_ids=%s categories=%s",
                _sanitize_log_value(state.workspace_id),
                _sanitize_log_value(state.conversation_id),
                rule_ids,
                categories,
            )
        else:
            update["guardrails_output_blocked"] = False

    message_id = str(uuid.uuid4())
    reply = AIMessage(content=final_text, id=message_id)
    trace_events: list[TraceEvent] = []
    if state.handoff is not None:
        trace_events.append(
            TraceEvent(
                event_type=EventType.HANDOFF_REQUESTED.value,
                data={"reason": state.handoff.value},
            )
        )
    trace_events.append(
        TraceEvent(
            event_type=EventType.MESSAGE_FINAL.value,
            data={
                "message_id": message_id,
                "text": final_text,
                "citations": final_citations,
            },
        )
    )
    update["messages"] = [reply]
    update["execution_trace"] = trace_events
    if state.prompt_versions:
        update["prompt_version_history"] = [
            {
                "message_id": message_id,
                "sub_agent_id": effective_sub_agent_id,
                "versions": dict(state.prompt_versions),
            }
        ]
    return update


def make_guardrails_out_node(
    *,
    guardrails: GuardrailsPort | None = None,
    conversation_manager: ConversationManagerPort | None = None,
) -> Callable[[AgentState], dict[str, Any] | Awaitable[dict[str, Any]]]:
    """Build the output guardrails node that emits final messages and trace events."""

    if conversation_manager is None:

        def guardrails_out_node(state: AgentState) -> dict[str, Any]:
            if _is_silent_mode(state.conversation_mode):
                return {
                    **_cleared_candidate_fields(),
                    "draft_answer": None,
                    "citations": [],
                    "handoff": None,
                }
            return _build_guardrails_out_update(
                state,
                guardrails=guardrails,
                effective_sub_agent_id=state.sub_agent_id,
            )

        return guardrails_out_node

    async def async_guardrails_out_node(state: AgentState) -> dict[str, Any]:
        thread = None
        if state.conversation_id.strip():
            thread = await conversation_manager.get_thread(
                WorkspaceContext(workspace_id=state.workspace_id),
                state.conversation_id,
            )
        effective_mode = (
            thread.mode.value if thread is not None else state.conversation_mode
        )
        effective_sub_agent_id = (
            thread.active_sub_agent_id if thread is not None else state.sub_agent_id
        )
        if _is_silent_mode(effective_mode):
            update: dict[str, Any] = {
                **_cleared_candidate_fields(),
                "draft_answer": None,
                "citations": [],
                "conversation_mode": effective_mode,
                "handoff": None,
            }
            if thread is not None:
                update["sub_agent_id"] = thread.active_sub_agent_id
            return update

        update = _build_guardrails_out_update(
            state,
            guardrails=guardrails,
            effective_sub_agent_id=effective_sub_agent_id,
        )
        if thread is not None and "messages" in update:
            update["sub_agent_id"] = thread.active_sub_agent_id
        return update

    return async_guardrails_out_node


guardrails_in = make_guardrails_in_node()
guardrails_out = make_guardrails_out_node()

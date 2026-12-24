"""Router node — intent classification with deterministic EN+AR fallback.

Reads the latest ``HumanMessage`` (scanning backwards, because assistant
messages stay in the thread) and writes only the ``route`` channel plus an
optional ``handoff`` for human-assistance requests, optional refreshed
``conversation_mode``/``sub_agent_id``, and optional ``prompt_versions``.

When ``intent_router`` is provided, active non-empty turns call
``IntentRouterPort.classify`` with bounded prior history excluding the latest
human turn; silent modes (``human_control``, ``closed``) short-circuit with zero
``intent_router`` and zero ``prompt_store`` calls, and blank input short-circuits
with zero ``intent_router`` and zero ``prompt_store`` calls.  Any exception
raised by ``intent_router.classify`` logs sanitized metadata only and falls back
to ``felops.domain.router.classify_intent_deterministic``.

No trace event is emitted; tests intentionally prohibit a router event.

Import rule: only felops.domain, felops.ports, orchestrator helpers,
langchain_core, and stdlib are imported here.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from felops.domain.agent import HandoffReason
from felops.domain.conversation import ConversationMode
from felops.domain.router import (
    RouterIntent,
    RouterMessage,
    RouterRequest,
    classify_intent_deterministic,
    contains_any_term,
    normalize_router_text,
    sanitize_log_value,
)
from felops.domain.state import AgentState
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.nodes._message_utils import content_to_text, latest_human_text
from felops.ports.conversations import ConversationManagerPort
from felops.ports.prompts import PromptNotFound, PromptStore
from felops.ports.router import IntentRouterPort

logger = logging.getLogger(__name__)

_SILENT_MODES: tuple[str, ...] = (
    ConversationMode.HUMAN_CONTROL.value,
    ConversationMode.CLOSED.value,
)

# Module-level compatibility alias for callers/tests importing _contains_any.
_contains_any = contains_any_term


def _latest_human_text(state: AgentState) -> str:
    return normalize_router_text(latest_human_text(state))


def _intent_to_route_update(intent: RouterIntent) -> dict[str, Any]:
    if intent == "assistance_requested":
        return {
            "route": "greeting",
            "handoff": HandoffReason.ASSISTANCE_REQUESTED,
        }
    return {"route": intent}


def _classify_route(state: AgentState) -> dict[str, Any]:
    """Classify the latest human turn into a graph route."""
    if state.conversation_mode in _SILENT_MODES:
        return {"route": "human_control"}
    intent = classify_intent_deterministic(_latest_human_text(state))
    return _intent_to_route_update(intent)


def _build_router_history(
    messages: Sequence[BaseMessage], *, max_messages: int
) -> tuple[RouterMessage, ...]:
    """Extract bounded prior human/assistant turns excluding the latest human turn."""
    if max_messages <= 0:
        return ()
    conversational = [msg for msg in messages if isinstance(msg, (HumanMessage, AIMessage))]
    last_human_idx: int | None = None
    for idx in range(len(conversational) - 1, -1, -1):
        if isinstance(conversational[idx], HumanMessage):
            last_human_idx = idx
            break
    if last_human_idx is not None:
        conversational = [
            msg for idx, msg in enumerate(conversational) if idx != last_human_idx
        ]
    bounded = conversational[-max_messages:]
    return tuple(
        RouterMessage(
            role="user" if isinstance(msg, HumanMessage) else "assistant",
            content=content_to_text(msg.content, separator="\n"),
        )
        for msg in bounded
    )


def _resolve_router_version(
    prompt_store: PromptStore | None, sub_agent_id: str | None
) -> str | None:
    if prompt_store is None:
        return None
    try:
        resolved = prompt_store.resolve("router", sub_agent_id)
    except PromptNotFound:
        logger.debug("router prompt missing: router")
        return None
    return resolved.version if resolved.template.strip() else None


def router(state: AgentState) -> dict[str, Any]:
    """Classify the latest human turn into a graph route."""
    return _classify_route(state)


def make_router_node(
    conversation_manager: ConversationManagerPort | None = None,
    *,
    prompt_store: PromptStore | None = None,
    intent_router: IntentRouterPort | None = None,
    max_history_messages: int = 6,
) -> Callable[[AgentState], dict[str, Any] | Awaitable[dict[str, Any]]]:
    """Return the sync router or an async router using live mode and/or ``IntentRouterPort``."""
    if (
        isinstance(max_history_messages, bool)
        or not isinstance(max_history_messages, int)
        or max_history_messages < 0
    ):
        raise ValueError(
            f"max_history_messages must be an int >= 0, got {max_history_messages!r}"
        )

    if conversation_manager is None and intent_router is None:
        if prompt_store is None:
            return router

        def sync_router_node(state: AgentState) -> dict[str, Any]:
            update = _classify_route(state)
            if update["route"] == "human_control":
                return update
            version = _resolve_router_version(prompt_store, state.sub_agent_id)
            if version is not None:
                update["prompt_versions"] = {**state.prompt_versions, "router": version}
            return update

        return sync_router_node

    async def router_node(state: AgentState) -> dict[str, Any]:
        thread = None
        if conversation_manager is not None and state.conversation_id.strip():
            thread = await conversation_manager.get_thread(
                WorkspaceContext(workspace_id=state.workspace_id),
                state.conversation_id,
            )
        effective_mode = (
            thread.mode.value if thread is not None else state.conversation_mode
        )
        effective_sub_agent = (
            thread.active_sub_agent_id if thread is not None else state.sub_agent_id
        )
        if effective_mode in _SILENT_MODES:
            if thread is not None:
                return {
                    "route": "human_control",
                    "conversation_mode": effective_mode,
                    "sub_agent_id": effective_sub_agent,
                }
            return {"route": "human_control"}

        if intent_router is None:
            update = _classify_route(
                state.model_copy(update={"conversation_mode": effective_mode})
            )
            if thread is not None:
                update["conversation_mode"] = effective_mode
                update["sub_agent_id"] = effective_sub_agent
            version = _resolve_router_version(prompt_store, effective_sub_agent)
            if version is not None:
                update["prompt_versions"] = {**state.prompt_versions, "router": version}
            return update

        text = _latest_human_text(state)
        if not text:
            update = {"route": "greeting"}
            if thread is not None:
                update["conversation_mode"] = effective_mode
                update["sub_agent_id"] = effective_sub_agent
            return update

        request = RouterRequest(
            workspace_id=state.workspace_id,
            agent_id=state.agent_id,
            sub_agent_id=effective_sub_agent,
            audience=state.audience,
            conversation_id=state.conversation_id,
            locale=state.locale,
            user_message=text,
            history=_build_router_history(
                state.messages, max_messages=max_history_messages
            ),
        )
        try:
            result = await intent_router.classify(request)
        except Exception as exc:
            logger.warning(
                "router intent classification failed; falling back to deterministic rules "
                "workspace_id=%s conversation_id=%s sub_agent_id=%s error_type=%s",
                sanitize_log_value(state.workspace_id),
                sanitize_log_value(state.conversation_id),
                sanitize_log_value(effective_sub_agent),
                sanitize_log_value(type(exc).__name__),
            )
            update = _classify_route(
                state.model_copy(update={"conversation_mode": effective_mode})
            )
            if thread is not None:
                update["conversation_mode"] = effective_mode
                update["sub_agent_id"] = effective_sub_agent
            return update

        update = _intent_to_route_update(result.intent)
        if thread is not None:
            update["conversation_mode"] = effective_mode
            update["sub_agent_id"] = effective_sub_agent
        result_versions = dict(result.prompt_versions)
        if not result_versions and result.prompt_version:
            result_versions["router"] = result.prompt_version
        if result_versions:
            update["prompt_versions"] = {**state.prompt_versions, **result_versions}
        return update

    return router_node

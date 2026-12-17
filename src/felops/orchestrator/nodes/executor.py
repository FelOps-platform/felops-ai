"""executor node — run an authorised call through the Executor (§6.2, §4 Executor).

Defence in depth: the node re-checks that the policy decision is ``ALLOW``
before touching the executor, so a routing mistake can never execute a denied
or approval-gated call.  The Backend verifies every execution (ADR-0004), so a
``failed`` outcome hands off with ``tool_failed`` (or
``connector_not_connected``) and the agent never claims success.

``tool.started`` / ``tool.completed`` events are streamed live per call through
``emit_to_stream`` onto LangGraph's ``custom`` stream so the message service
publishes them on the conversation's SSE stream as execution progresses.

Import rule: only felops.domain, felops.ports, and orchestrator helpers are imported here.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from felops.domain.agent import HandoffReason
from felops.domain.events import EventType
from felops.domain.policy import PolicyDecision
from felops.domain.state import AgentState
from felops.domain.tools import ExecutionScope
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.nodes._plan_utils import fail_active_plan, has_active_running_step
from felops.orchestrator.stream_events import emit_to_stream
from felops.ports.tools import ToolExecutor

logger = logging.getLogger(__name__)

_CONNECTOR_NOT_CONNECTED = "connector_not_connected"


def _failure(state: AgentState, handoff: HandoffReason) -> dict[str, Any]:
    return {
        "selected_tool_call": None,
        "policy_decision": None,
        "approved_by": None,
        "handoff": handoff,
        "draft_answer": None,
        "citations": [],
        **fail_active_plan(state),
    }


def make_executor_node(
    tool_executor: ToolExecutor | None = None,
) -> Callable[[AgentState], Awaitable[dict[str, Any]]]:
    """Build the executor node around an optional ``ToolExecutor``."""

    async def executor_node(state: AgentState) -> dict[str, Any]:
        call = state.selected_tool_call
        decision = state.policy_decision
        if (
            tool_executor is None
            or call is None
            or decision is None
            or decision.decision is not PolicyDecision.ALLOW
        ):
            return _failure(state, HandoffReason.TOOL_FAILED)
        if not state.preview and not state.conversation_id.strip():
            return _failure(state, HandoffReason.TOOL_FAILED)

        has_started = False
        has_completed = False
        initiated_by = (
            state.approved_by.strip()
            if isinstance(state.approved_by, str) and state.approved_by.strip()
            else "auto"
        )

        def emit_live(event_type: EventType, data: dict[str, Any]) -> None:
            nonlocal has_started, has_completed
            if event_type is EventType.TOOL_STARTED:
                has_started = True
            elif event_type is EventType.TOOL_COMPLETED:
                has_completed = True
            emit_to_stream(event_type, dict(data))

        try:
            ctx = WorkspaceContext(workspace_id=state.workspace_id)
            scope = ExecutionScope(
                agent_id=state.agent_id,
                conversation_id=None if state.preview else state.conversation_id,
                preview=state.preview,
                initiated_by=initiated_by,
            )
            run_call = call.model_copy(deep=True)
            outcome = await tool_executor.execute(run_call, ctx, scope, emit=emit_live)
        except Exception as exc:  # the node must never crash the job on a tool fault
            # Type only: exception text can embed arguments or secrets.
            logger.warning("tool execution raised: %s", type(exc).__name__)
            if has_started and not has_completed:
                emit_to_stream(
                    EventType.TOOL_COMPLETED,
                    {
                        "call_id": call.call_id,
                        "status": "failed",
                        "result_summary": "Tool execution failed.",
                        "initiated_by": initiated_by,
                    },
                )
            return _failure(state, HandoffReason.TOOL_FAILED)

        executed = call.model_copy(
            update={"outcome": outcome.result.model_dump(mode="json")}, deep=True
        )
        update: dict[str, Any] = {
            "selected_tool_call": None,
            "policy_decision": None,
            "approved_by": None,
            "tool_calls": [*state.tool_calls, executed],
            "turn_tool_calls": [*state.turn_tool_calls, executed],
        }
        if outcome.result.status == "failed":
            error = outcome.result.error
            update["handoff"] = (
                HandoffReason.CONNECTOR_NOT_CONNECTED
                if error is not None and error.code == _CONNECTOR_NOT_CONNECTED
                else HandoffReason.TOOL_FAILED
            )
            update["draft_answer"] = None
            update["citations"] = []
            update.update(fail_active_plan(state))
        else:
            update["handoff"] = None
            if has_active_running_step(state) and state.plan is not None:
                updated_plan = state.plan.mark_done()
                update["plan"] = updated_plan
                if updated_plan.is_complete():
                    update["plan_started_at"] = None
        return update

    return executor_node


executor = make_executor_node()

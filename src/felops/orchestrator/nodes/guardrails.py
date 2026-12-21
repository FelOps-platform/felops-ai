"""Input guardrails node — P1 pass-through stub (task 1.5).

The P1 contract only requires a deterministic pass so the graph edge
``guardrails_in → router`` exists.  The factory accepts a ``block_predicate``
so focused tests (and the future P4 policy layer) can force a block without
changing the node wiring.

Every invocation resets the per-turn transient channels.  LangGraph checkpoints
state between turns on the same thread, so without an explicit reset a stale
``route``/``retrieved_context``/``draft_answer`` from a previous turn could be
reused when the next turn is short-circuited by a block.

The node emits no trace event: a block decision is an internal state flag, and
raw customer text must never reach ``execution_trace``.

Import rule: only felops.domain and felops.ports are imported here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from felops.domain.state import AgentState
from felops.orchestrator.nodes._message_utils import latest_human_text


def _reset_transient_state() -> dict[str, Any]:
    """Fresh per-turn defaults so checkpointed turns never leak stale values."""
    return {
        "guardrails_blocked": False,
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


def make_guardrails_in_node(
    *, block_predicate: Callable[[str], bool] | None = None
) -> Callable[[AgentState], dict[str, Any]]:
    """Build the input guardrails node.

    Parameters
    ----------
    block_predicate:
        Optional callable receiving the latest human message text.  When it
        returns ``True`` the turn is blocked; ``None`` keeps the P1
        pass-through behavior.
    """

    def guardrails_in_node(state: AgentState) -> dict[str, Any]:
        update = _reset_transient_state()
        if block_predicate is not None:
            text = latest_human_text(state)
            if block_predicate(text):
                update["guardrails_blocked"] = True
        return update

    return guardrails_in_node


guardrails_in = make_guardrails_in_node()

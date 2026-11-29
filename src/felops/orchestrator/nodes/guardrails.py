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

from langchain_core.messages import HumanMessage

from felops.domain.state import AgentState


def _content_to_text(content: Any) -> str:
    """Flatten LangChain message content (string or content-block list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
            else:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return " ".join(parts)
    return ""


def _latest_human_text(state: AgentState) -> str:
    """Return the most recent HumanMessage text, or ``""`` when absent."""
    for message in reversed(state.messages):
        if isinstance(message, HumanMessage):
            return _content_to_text(message.content)
    return ""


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
            text = _latest_human_text(state)
            if block_predicate(text):
                update["guardrails_blocked"] = True
        return update

    return guardrails_in_node


guardrails_in = make_guardrails_in_node()

"""Graph v1 wiring for the grounded support agent."""

from __future__ import annotations

from collections.abc import Callable

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from felops.domain.state import STATE_TYPES, AgentState
from felops.domain.workspace import make_thread_id
from felops.orchestrator.nodes import (
    make_guardrails_in_node,
    make_reasoner_node,
    make_responder_node,
    make_retriever_node,
    router,
)
from felops.ports.llm import LLMProvider
from felops.ports.prompts import PromptStore
from felops.ports.retrieval import RetrievalStrategy


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    llm: LLMProvider | None = None,
    prompt_store: PromptStore | None = None,
    retriever: RetrievalStrategy | None = None,
    confidence_threshold: float = 0.55,
    retrieval_k: int = 5,
    guardrails_block_predicate: Callable[[str], bool] | None = None,
) -> CompiledStateGraph:
    """Compile Graph v1 with optional application-provided adapters."""
    if checkpointer is None:
        checkpointer = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES))

    builder = StateGraph(AgentState)
    builder.add_node(
        "guardrails_in",
        make_guardrails_in_node(block_predicate=guardrails_block_predicate),
    )
    builder.add_node("router", router)
    builder.add_node("retriever", make_retriever_node(retriever, k=retrieval_k))
    builder.add_node(
        "reasoner",
        make_reasoner_node(llm, prompt_store, confidence_threshold=confidence_threshold),
    )
    builder.add_node("responder", make_responder_node(llm_configured=llm is not None))

    builder.add_edge(START, "guardrails_in")
    builder.add_conditional_edges(
        "guardrails_in",
        # When blocked, guardrails_in has already reset route=None;
        # the responder priority chain handles guardrails_blocked first.
        lambda state: "responder" if state.guardrails_blocked else "router",
        {"responder": "responder", "router": "router"},
    )
    # §6.6 seam: insert sub_agent_selector on guardrails_in → router.
    builder.add_conditional_edges(
        "router",
        lambda state: state.route or "question",
        {
            "human_control": END,
            "question": "retriever",
            "task": "responder",  # P1 fallback; planner is a P2/P3 TODO.
            "greeting": "responder",
        },
    )
    builder.add_edge("retriever", "reasoner")
    builder.add_edge("reasoner", "responder")
    builder.add_edge("responder", END)
    return builder.compile(checkpointer=checkpointer)


def make_thread_config(workspace_id: str, conversation_id: str) -> RunnableConfig:
    """Return the canonical ``workspace_id:conversation_id`` thread config."""
    thread_id = make_thread_id(workspace_id, conversation_id)
    return {"configurable": {"thread_id": thread_id}}

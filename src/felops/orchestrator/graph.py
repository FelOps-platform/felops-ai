"""Graph v2 wiring for the tool-capable support agent."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import datetime

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from felops.domain.policy import PolicyDecision
from felops.domain.state import STATE_TYPES, AgentState
from felops.domain.workspace import make_thread_id
from felops.orchestrator.nodes import (
    make_approval_gate_node,
    make_approval_request_node,
    make_executor_node,
    make_guardrails_in_node,
    make_guardrails_out_node,
    make_planner_node,
    make_policy_check_node,
    make_reasoner_node,
    make_responder_node,
    make_retriever_node,
    make_router_node,
    make_tool_selector_node,
)
from felops.ports.conversations import ConversationManagerPort
from felops.ports.guardrails import GuardrailsPort
from felops.ports.llm import LLMProvider
from felops.ports.planner import PlannerPort
from felops.ports.policy import PolicyEvaluator
from felops.ports.prompts import PromptStore
from felops.ports.retrieval import RetrievalStrategy
from felops.ports.tools import ToolExecutor, ToolRegistryPort


def _after_planner(state: AgentState) -> str:
    if state.handoff is not None or (
        state.policy_decision is not None
        and state.policy_decision.decision is PolicyDecision.DENY
    ):
        return "responder"
    if state.proposed_tool_call is not None:
        return "tool_selector"
    if state.plan is None or not state.plan.steps:
        return "responder"
    if state.plan.is_complete():
        return "reasoner"
    step = state.plan.current_step()
    if step is None or step.status == "failed":
        return "responder"
    if step.tool_id is None:
        return "retriever"
    return "reasoner"


def _after_retriever(state: AgentState) -> str:
    if state.handoff is not None:
        return "responder"
    if (
        state.plan is not None
        and not state.plan.is_complete()
        and not state.plan.has_failed_step()
    ):
        return "planner"
    return "reasoner"


def _after_reasoner(state: AgentState) -> str:
    return "tool_selector" if state.proposed_tool_call is not None else "responder"


def _after_policy_check(state: AgentState) -> str:
    decision = state.policy_decision
    if decision is not None and state.selected_tool_call is not None:
        if decision.decision is PolicyDecision.ALLOW:
            return "executor"
        if decision.decision is PolicyDecision.REQUIRE_APPROVAL:
            return "approval_request"
    return "responder"


def _after_approval_request(state: AgentState) -> str:
    if state.active_approval_id is not None and state.selected_tool_call is not None:
        return "approval_gate"
    return "responder"


def _after_approval_gate(state: AgentState) -> str:
    decision = state.policy_decision
    if (
        decision is not None
        and decision.decision is PolicyDecision.ALLOW
        and state.selected_tool_call is not None
    ):
        return "executor"
    return "responder"


def _after_executor(state: AgentState) -> str:
    # A failed or fail-closed execution hands off; active plans re-enter planner
    # while legacy single-step runs return to reasoner for final grounding.
    if state.handoff is not None:
        return "responder"
    if (
        state.plan is not None
        and not state.plan.is_complete()
        and not state.plan.has_failed_step()
    ):
        return "planner"
    return "reasoner"


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    llm: LLMProvider | None = None,
    prompt_store: PromptStore | None = None,
    retriever: RetrievalStrategy | None = None,
    tool_registry: ToolRegistryPort | None = None,
    policy_evaluator: PolicyEvaluator | None = None,
    tool_executor: ToolExecutor | None = None,
    planner: PlannerPort | None = None,
    confidence_threshold: float = 0.55,
    retrieval_k: int = 5,
    max_tool_steps: int | None = None,
    max_plan_steps: int = 2,
    max_plan_duration_seconds: float = 45.0,
    approval_ttl_seconds: float = 86_400.0,
    clock: Callable[[], datetime] | None = None,
    guardrails: GuardrailsPort | None = None,
    guardrails_block_predicate: Callable[[str], bool] | None = None,
    buffer_output_deltas: bool | None = None,
    conversation_manager: ConversationManagerPort | None = None,
) -> CompiledStateGraph:
    """Compile Graph v2 with optional application-provided adapters.

    Without ``tool_registry`` the graph behaves exactly like Graph v1: the model
    is offered no tools and a ``task`` intent takes the safe responder fallback.
    """
    if (
        isinstance(max_plan_steps, bool)
        or not isinstance(max_plan_steps, int)
        or not (1 <= max_plan_steps <= 2)
    ):
        raise ValueError(
            f"max_plan_steps must be an int between 1 and 2, got {max_plan_steps!r}"
        )
    if (
        isinstance(max_plan_duration_seconds, bool)
        or not isinstance(max_plan_duration_seconds, (int, float))
        or not math.isfinite(float(max_plan_duration_seconds))
        or float(max_plan_duration_seconds) <= 0.0
    ):
        raise ValueError(
            "max_plan_duration_seconds must be a finite positive float, "
            f"got {max_plan_duration_seconds!r}"
        )
    effective_max_tool_steps = (
        max_tool_steps
        if max_tool_steps is not None
        else (max_plan_steps if planner is not None else 1)
    )
    if (
        isinstance(effective_max_tool_steps, bool)
        or not isinstance(effective_max_tool_steps, int)
        or effective_max_tool_steps < 1
    ):
        raise ValueError(
            f"max_tool_steps must be an int >= 1, got {effective_max_tool_steps!r}"
        )

    if checkpointer is None:
        checkpointer = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES))

    tools_enabled = llm is not None and tool_registry is not None
    task_target = (
        "planner"
        if (tools_enabled and planner is not None)
        else ("reasoner" if tools_enabled else "responder")
    )

    should_buffer_deltas = (
        (guardrails is not None) if buffer_output_deltas is None else buffer_output_deltas
    )
    builder = StateGraph(AgentState)
    builder.add_node(
        "guardrails_in",
        make_guardrails_in_node(
            guardrails=guardrails,
            block_predicate=guardrails_block_predicate,
            conversation_manager=conversation_manager,
        ),
    )
    builder.add_node(
        "router",
        make_router_node(
            conversation_manager=conversation_manager,
            prompt_store=prompt_store,
        ),
    )
    builder.add_node(
        "planner",
        make_planner_node(
            planner,
            tool_registry,
            max_plan_steps=max_plan_steps,
            max_tool_steps=effective_max_tool_steps,
            max_plan_duration_seconds=max_plan_duration_seconds,
            has_retriever=retriever is not None,
            clock=clock,
        ),
    )
    builder.add_node("retriever", make_retriever_node(retriever, k=retrieval_k))
    builder.add_node(
        "reasoner",
        make_reasoner_node(
            llm,
            prompt_store,
            tool_registry=tool_registry,
            confidence_threshold=confidence_threshold,
            max_tool_steps=effective_max_tool_steps,
            buffer_deltas_for_guardrails=should_buffer_deltas,
        ),
    )
    builder.add_node("tool_selector", make_tool_selector_node(tool_registry))
    builder.add_node("policy_check", make_policy_check_node(policy_evaluator))
    builder.add_node(
        "approval_request",
        make_approval_request_node(
            tool_registry,
            approval_ttl_seconds=approval_ttl_seconds,
            clock=clock,
        ),
    )
    builder.add_node(
        "approval_gate",
        make_approval_gate_node(tool_registry, clock=clock),
    )
    builder.add_node("executor", make_executor_node(tool_executor))
    builder.add_node(
        "responder",
        make_responder_node(
            llm_configured=llm is not None,
            prompt_store=prompt_store,
            conversation_manager=conversation_manager,
            defer_final_emission=True,
        ),
    )
    builder.add_node(
        "guardrails_out",
        make_guardrails_out_node(
            guardrails=guardrails,
            conversation_manager=conversation_manager,
        ),
    )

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
            "task": task_target,
            "greeting": "responder",
        },
    )
    builder.add_conditional_edges(
        "planner",
        _after_planner,
        {
            "tool_selector": "tool_selector",
            "retriever": "retriever",
            "reasoner": "reasoner",
            "responder": "responder",
        },
    )
    builder.add_conditional_edges(
        "retriever",
        _after_retriever,
        {
            "planner": "planner",
            "reasoner": "reasoner",
            "responder": "responder",
        },
    )
    builder.add_conditional_edges(
        "reasoner",
        _after_reasoner,
        {"tool_selector": "tool_selector", "responder": "responder"},
    )
    builder.add_edge("tool_selector", "policy_check")
    builder.add_conditional_edges(
        "policy_check",
        _after_policy_check,
        {
            "executor": "executor",
            "approval_request": "approval_request",
            "responder": "responder",
        },
    )
    builder.add_conditional_edges(
        "approval_request",
        _after_approval_request,
        {"approval_gate": "approval_gate", "responder": "responder"},
    )
    builder.add_conditional_edges(
        "approval_gate",
        _after_approval_gate,
        {"executor": "executor", "responder": "responder"},
    )
    builder.add_conditional_edges(
        "executor",
        _after_executor,
        {"planner": "planner", "reasoner": "reasoner", "responder": "responder"},
    )
    builder.add_edge("responder", "guardrails_out")
    builder.add_edge("guardrails_out", END)
    return builder.compile(checkpointer=checkpointer)


def make_thread_config(workspace_id: str, conversation_id: str) -> RunnableConfig:
    """Return the canonical ``workspace_id:conversation_id`` thread config."""
    thread_id = make_thread_id(workspace_id, conversation_id)
    return {"configurable": {"thread_id": thread_id}}

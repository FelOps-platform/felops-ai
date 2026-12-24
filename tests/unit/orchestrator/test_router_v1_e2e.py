"""End-to-end Graph v2 tests with IntentRouterPort wired into build_graph()."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from felops.adapters.prompts.file_store import FilePromptStore
from felops.domain.agent import AgentConfig, AgentInstructions, AgentToolConfig
from felops.domain.conversation import ConversationMode
from felops.domain.events import EventEnvelope, EventType
from felops.domain.plan import Plan, PlanRequest, PlanResult, PlanStep
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.router import RouterMessage, RouterRequest, RouterResult
from felops.domain.state import AgentState
from felops.domain.tools import (
    CatalogSnapshot,
    SideEffectClass,
    ToolOutcome,
    ToolResult,
)
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import build_graph, make_thread_config
from felops.ports.llm import LLMChunk, LLMRequest, LLMResponse, ProviderCaps
from felops.services.conversation_manager import ConversationManager
from felops.services.message_service import MessageService, SubmitMessageCommand
from felops.services.policy import PolicyEngine
from felops.services.router import LLMIntentRouter
from felops.services.tool_registry import ToolRegistry, load_subagent_specs
from tests.fakes.retriever import FakeRetriever
from tests.fakes.scripted_llm import ScriptedLLM, answer_step

_ROOT = Path(__file__).resolve().parents[3]
_CATALOG = _ROOT / "fixtures" / "catalog" / "catalog.json"
_MANIFESTS = _ROOT / "config" / "subagents"
_PROMPTS = _ROOT / "prompts"


def _registry() -> ToolRegistry:
    payload = json.loads(_CATALOG.read_text(encoding="utf-8"))
    return ToolRegistry(CatalogSnapshot.model_validate(payload), load_subagent_specs(_MANIFESTS))


def _agent_config() -> AgentConfig:
    return AgentConfig(
        name="Dar Nour Support",
        instructions=AgentInstructions(
            role="Help Dar Nour customers with policies, orders, and invoices.",
            language_constraints="Reply in English or Arabic matching the customer.",
        ),
        tools=[AgentToolConfig(tool_id="lookup_order", requires_approval=False)],
    )


def _delivery_retriever() -> FakeRetriever:
    retriever = FakeRetriever()
    retriever.seed(
        [
            RetrievedChunk(
                chunk_id="delivery-1",
                source_id="shipping-delivery",
                content="Standard delivery costs AED 25 for orders below AED 250.",
                score=0.95,
                metadata={"source_name": "Shipping and delivery"},
            )
        ],
        workspace_id="ws-router",
        agent_id="agent-1",
    )
    return retriever


def _state(
    text: str,
    *,
    conversation_id: str,
    locale: str = "en",
) -> tuple[AgentState, dict[str, Any]]:
    state = AgentState(
        workspace_id="ws-router",
        agent_id="agent-1",
        conversation_id=conversation_id,
        locale=locale,
        agent_config=_agent_config(),
        messages=[HumanMessage(content=text)],
    )
    return state, make_thread_config("ws-router", conversation_id)


class _SpyIntentRouter:
    def __init__(self, results: Sequence[RouterResult]) -> None:
        self._results = list(results)
        self.requests: list[RouterRequest] = []

    async def classify(self, request: RouterRequest) -> RouterResult:
        self.requests.append(request)
        if not self._results:
            raise AssertionError("SpyIntentRouter has no more results")
        return self._results.pop(0)


class _ScriptedPlanner:
    def __init__(self, results: Sequence[PlanResult]) -> None:
        self._results = list(results)
        self.requests: list[PlanRequest] = []

    async def plan(self, request: PlanRequest) -> PlanResult:
        self.requests.append(request)
        if not self._results:
            raise AssertionError("ScriptedPlanner has no more results")
        return self._results.pop(0)


class _RecordingExecutor:
    def __init__(self, data: dict[str, dict[str, Any]] | None = None) -> None:
        self.calls: list[Any] = []
        self._data = data or {}

    async def execute(
        self,
        call: Any,
        ctx: WorkspaceContext,
        scope: Any,
        *,
        emit: Callable[[EventType, dict[str, Any]], None] | None = None,
    ) -> ToolOutcome:
        self.calls.append(call)
        if emit is not None:
            emit(EventType.TOOL_STARTED, {"call_id": call.call_id, "tool_id": call.tool_id})
            emit(
                EventType.TOOL_COMPLETED,
                {
                    "call_id": call.call_id,
                    "status": "succeeded",
                    "result_summary": f"Order {call.arguments.get('order_number', '')} · shipped",
                    "initiated_by": scope.initiated_by,
                },
            )
        return ToolOutcome(
            call_id=call.call_id,
            tool_id=call.tool_id,
            side_effect_class=SideEffectClass.READ_ONLY,
            attempts=1,
            result=ToolResult(
                status="succeeded",
                data=self._data.get(call.tool_id, dict(call.arguments)),
            ),
        )


class _SlowRouterLLM:
    def __init__(self, delay: float = 0.25) -> None:
        self.capabilities = ProviderCaps(tools=False, json_mode=True, max_ctx=4096)
        self._delay = delay
        self.requests: list[LLMRequest] = []

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        await asyncio.sleep(self._delay)
        return LLMResponse(text='{"intent": "greeting"}', model="slow-router")

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        raise AssertionError("LLMIntentRouter never streams")
        yield LLMChunk()  # pragma: no cover


def _lookup_plan(order_number: str | None = "#1042") -> PlanResult:
    step_args = (
        {"step_1": {"order_number": order_number}}
        if order_number is not None
        else {}
    )
    return PlanResult(
        plan=Plan(
            steps=[
                PlanStep(
                    step_id="step_1",
                    description="Look up the customer order.",
                    tool_id="lookup_order",
                )
            ]
        ),
        step_arguments=step_args,
        prompt_versions={"planner": "sha256:planner-v1"},
    )


def _clarification_step(question: str) -> dict[str, Any]:
    return {
        "kind": "answer",
        "text": json.dumps(
            {
                "confidence": 0.9,
                "citations": [],
                "needs_clarification": True,
                "answer": question,
            }
        ),
    }


@pytest.mark.asyncio
async def test_greeting_skips_retrieval_and_tools_and_preserves_router_version() -> None:
    registry = _registry()
    retriever = _delivery_retriever()
    llm = ScriptedLLM([])
    executor = _RecordingExecutor()
    intent_router = _SpyIntentRouter(
        [RouterResult(intent="greeting", prompt_versions={"router": "sha256:router-v1"})]
    )
    graph = build_graph(
        llm=llm,
        prompt_store=FilePromptStore(_PROMPTS),
        retriever=retriever,
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=executor,
        intent_router=intent_router,
    )
    state, config = _state("Good morning!", conversation_id="conv-greeting")
    result = await graph.ainvoke(state, config=config)

    assert result["route"] == "greeting"
    assert result["prompt_versions"]["router"] == "sha256:router-v1"
    assert retriever.calls == []
    assert llm.requests == []
    assert executor.calls == []
    assert any(isinstance(msg, AIMessage) and msg.content for msg in result["messages"])
    event_types = [ev.event_type for ev in result["execution_trace"]]
    assert EventType.MESSAGE_FINAL.value in event_types
    assert not any(ev_type.startswith("router.") for ev_type in event_types)


@pytest.mark.asyncio
async def test_question_flows_through_retriever_and_reasoner_with_citations() -> None:
    registry = _registry()
    retriever = _delivery_retriever()
    llm = ScriptedLLM(
        [answer_step("Standard delivery costs AED 25.", confidence=0.95, citations=[1])]
    )
    executor = _RecordingExecutor()
    intent_router = _SpyIntentRouter(
        [RouterResult(intent="question", prompt_versions={"router": "sha256:router-q"})]
    )
    graph = build_graph(
        llm=llm,
        prompt_store=FilePromptStore(_PROMPTS),
        retriever=retriever,
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=executor,
        intent_router=intent_router,
    )
    state, config = _state("How much is standard shipping?", conversation_id="conv-question")
    result = await graph.ainvoke(state, config=config)

    assert result["route"] == "question"
    assert len(retriever.calls) == 1
    assert executor.calls == []
    assert len(result["citations"]) == 1
    assert result["citations"][0]["chunk_id"] == "delivery-1"
    assert result["prompt_versions"]["router"] == "sha256:router-q"
    final_events = [
        ev for ev in result["execution_trace"] if ev.event_type == EventType.MESSAGE_FINAL.value
    ]
    assert len(final_events) == 1
    assert len(final_events[0].data["citations"]) == 1


@pytest.mark.asyncio
async def test_task_flows_through_planner_and_tool_pipeline() -> None:
    registry = _registry()
    retriever = _delivery_retriever()
    planner = _ScriptedPlanner([_lookup_plan("#1042")])
    executor = _RecordingExecutor(
        data={"lookup_order": {"order_number": "#1042", "status": "shipped", "tracking": "TRK8812"}}
    )
    llm = ScriptedLLM([answer_step("Order #1042 has shipped (TRK8812).", confidence=0.95)])
    intent_router = _SpyIntentRouter(
        [RouterResult(intent="task", prompt_versions={"router": "sha256:router-task"})]
    )
    graph = build_graph(
        llm=llm,
        prompt_store=FilePromptStore(_PROMPTS),
        retriever=retriever,
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=executor,
        planner=planner,
        intent_router=intent_router,
    )
    state, config = _state("Could you peek at order 1042 for me?", conversation_id="conv-task")
    result = await graph.ainvoke(state, config=config)

    assert result["route"] == "task"
    assert len(planner.requests) == 1
    assert len(executor.calls) == 1
    assert executor.calls[0].tool_id == "lookup_order"
    assert executor.calls[0].arguments == {"order_number": "#1042"}
    assert result["prompt_versions"]["router"] == "sha256:router-task"
    final_event = next(
        ev for ev in result["execution_trace"] if ev.event_type == EventType.MESSAGE_FINAL.value
    )
    assert "#1042" in final_event.data["text"]


@pytest.mark.asyncio
async def test_multiturn_followup_sends_history_without_duplicating_latest_turn() -> None:
    registry = _registry()
    retriever = _delivery_retriever()
    planner = _ScriptedPlanner([_lookup_plan(None), _lookup_plan("#1042")])
    executor = _RecordingExecutor(
        data={"lookup_order": {"order_number": "#1042", "status": "shipped", "tracking": "TRK8812"}}
    )
    llm = ScriptedLLM(
        [
            _clarification_step("Could you share your order number?"),
            answer_step("Order #1042 is shipped (TRK8812).", confidence=0.95),
        ]
    )
    intent_router = _SpyIntentRouter(
        [
            RouterResult(intent="task", prompt_versions={"router": "sha256:router-t1"}),
            RouterResult(intent="task", prompt_versions={"router": "sha256:router-t2"}),
        ]
    )
    graph = build_graph(
        llm=llm,
        prompt_store=FilePromptStore(_PROMPTS),
        retriever=retriever,
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=executor,
        planner=planner,
        intent_router=intent_router,
    )

    turn1_state, config = _state("Can you check my order?", conversation_id="conv-multiturn")
    turn1_result = await graph.ainvoke(turn1_state, config=config)
    assert turn1_result["messages"][-1].content == "Could you share your order number?"
    assert executor.calls == []

    turn2_result = await graph.ainvoke({"messages": [HumanMessage(content="#1042")]}, config=config)
    assert len(intent_router.requests) == 2
    turn2_req = intent_router.requests[1]
    assert turn2_req.user_message == "#1042"
    assert turn2_req.history == (
        RouterMessage(role="user", content="Can you check my order?"),
        RouterMessage(role="assistant", content="Could you share your order number?"),
    )
    assert all("#1042" not in item.content for item in turn2_req.history)
    assert len(executor.calls) == 1
    assert executor.calls[0].arguments == {"order_number": "#1042"}
    assert turn2_result["route"] == "task"


@pytest.mark.asyncio
async def test_assistance_requested_emits_handoff_before_final_and_transitions_thread() -> None:
    cm = ConversationManager()
    ctx = WorkspaceContext(workspace_id="ws-router")
    await cm.get_or_create_thread(ctx, "conv-assist", agent_id="agent-1")

    registry = _registry()
    retriever = _delivery_retriever()
    llm = ScriptedLLM([])
    executor = _RecordingExecutor()
    intent_router = _SpyIntentRouter(
        [
            RouterResult(
                intent="assistance_requested",
                prompt_versions={"router": "sha256:router-assist"},
            )
        ]
    )
    graph = build_graph(
        llm=llm,
        prompt_store=FilePromptStore(_PROMPTS),
        retriever=retriever,
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=executor,
        conversation_manager=cm,
        intent_router=intent_router,
    )
    service = MessageService(graph, tool_registry=registry, conversation_manager=cm)

    async def collect_until_job_done(conv_id: str) -> list[EventEnvelope]:
        events: list[EventEnvelope] = []
        sub = service.event_bus.subscribe("ws-router", conv_id)
        try:
            async for ev in sub:
                if ev is None:
                    continue
                events.append(ev)
                if ev.type is EventType.JOB_COMPLETED:
                    return events
        finally:
            await sub.aclose()
        return events

    collector = asyncio.create_task(collect_until_job_done("conv-assist"))
    await asyncio.sleep(0)

    await service.submit_message(
        SubmitMessageCommand(
            workspace=ctx,
            conversation_id="conv-assist",
            idempotency_key="idem-assist-1",
            agent_id="agent-1",
            channel="widget",
            content="Connect me with someone who can actually fix this",
            locale="en",
            sender=None,
            agent_config=_agent_config(),
        )
    )
    events = await asyncio.wait_for(collector, timeout=3)

    event_types = [ev.type for ev in events]
    handoff_idx = event_types.index(EventType.HANDOFF_REQUESTED)
    final_idx = event_types.index(EventType.MESSAGE_FINAL)
    assert handoff_idx < final_idx
    assert events[handoff_idx].data["reason"] == "assistance_requested"
    snapshot = await graph.aget_state(make_thread_config("ws-router", "conv-assist"))
    assert snapshot.values["conversation_mode"] == ConversationMode.ASSISTANCE_REQUESTED.value
    thread = await cm.get_thread(ctx, "conv-assist")
    assert thread is not None
    assert thread.mode == ConversationMode.ASSISTANCE_REQUESTED
    assert retriever.calls == []
    assert llm.requests == []
    assert executor.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED])
async def test_silent_modes_make_zero_downstream_calls(mode: ConversationMode) -> None:
    cm = ConversationManager()
    ctx = WorkspaceContext(workspace_id="ws-router")
    conv_id = f"conv-{mode.value}"
    await cm.set_mode(ctx, conv_id, mode, actor="op-1", agent_id="agent-1")

    registry = _registry()
    retriever = _delivery_retriever()
    llm = ScriptedLLM([])
    planner = _ScriptedPlanner([])
    executor = _RecordingExecutor()
    intent_router = _SpyIntentRouter([])

    graph = build_graph(
        llm=llm,
        prompt_store=FilePromptStore(_PROMPTS),
        retriever=retriever,
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=executor,
        planner=planner,
        conversation_manager=cm,
        intent_router=intent_router,
    )
    state, config = _state("Where is my order #1042?", conversation_id=conv_id)
    result = await graph.ainvoke(state, config=config)

    assert result["route"] == "human_control"
    assert intent_router.requests == []
    assert llm.requests == []
    assert retriever.calls == []
    assert planner.requests == []
    assert executor.calls == []
    assert not any(isinstance(msg, AIMessage) for msg in result["messages"])
    assert not any(
        ev.event_type == EventType.MESSAGE_FINAL.value for ev in result["execution_trace"]
    )


@pytest.mark.asyncio
async def test_llm_timeout_falls_back_deterministically_through_real_llm_intent_router(
    caplog: pytest.LogCaptureFixture,
) -> None:
    prompt_store = FilePromptStore(_PROMPTS)
    expected_router_version = prompt_store.resolve("router", "customer_support").version
    slow_llm = _SlowRouterLLM(delay=0.25)
    real_router = LLMIntentRouter(
        slow_llm,
        prompt_store=prompt_store,
        timeout_seconds=0.05,
    )
    registry = _registry()
    retriever = _delivery_retriever()
    planner = _ScriptedPlanner([_lookup_plan("#1042")])
    executor = _RecordingExecutor(
        data={"lookup_order": {"order_number": "#1042", "status": "shipped", "tracking": "TRK8812"}}
    )
    answer_llm = ScriptedLLM([answer_step("Order #1042 has shipped (TRK8812).", confidence=0.95)])

    graph = build_graph(
        llm=answer_llm,
        prompt_store=prompt_store,
        retriever=retriever,
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=executor,
        planner=planner,
        intent_router=real_router,
    )
    user_text = "Where is my order #1042?"
    state, config = _state(user_text, conversation_id="conv-timeout")
    with caplog.at_level(logging.WARNING, logger="felops.services.router"):
        result = await graph.ainvoke(state, config=config)

    assert len(slow_llm.requests) == 1
    assert result["route"] == "task"
    assert result["prompt_versions"]["router"] == expected_router_version
    assert len(executor.calls) == 1
    assert executor.calls[0].tool_id == "lookup_order"
    assert "fallback_reason=router_timeout" in caplog.text
    assert user_text not in caplog.text
    assert any(
        ev.event_type == EventType.MESSAGE_FINAL.value for ev in result["execution_trace"]
    )


@pytest.mark.parametrize("bad_limit", [-1, True, False, 1.5, "6"])
def test_build_graph_rejects_invalid_router_max_history_messages(bad_limit: Any) -> None:
    with pytest.raises(ValueError, match="router_max_history_messages"):
        build_graph(router_max_history_messages=bad_limit)

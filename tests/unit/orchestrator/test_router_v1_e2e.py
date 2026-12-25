"""End-to-end Graph v2 tests with IntentRouterPort wired into build_graph()."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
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
from felops.domain.tools import CatalogSnapshot, SideEffectClass, ToolOutcome, ToolResult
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
_PROMPTS = _ROOT / "prompts"
_ORDER_ARGS = {"order_number": "#1042"}
_ORDER_DATA = {"lookup_order": {**_ORDER_ARGS, "status": "shipped", "tracking": "TRK8812"}}
_SHIPPED_STEP = answer_step("Order #1042 has shipped (TRK8812).", confidence=0.95)

def _registry() -> ToolRegistry:
    data = json.loads((_ROOT / "fixtures/catalog/catalog.json").read_text(encoding="utf-8"))
    return ToolRegistry(
        CatalogSnapshot.model_validate(data), load_subagent_specs(_ROOT / "config/subagents"))

def _agent_config() -> AgentConfig:
    return AgentConfig(
        name="Dar Nour Support",
        instructions=AgentInstructions(
            role="Help Dar Nour customers with policies, orders, and invoices.",
            language_constraints="Reply in English or Arabic matching the customer."),
        tools=[AgentToolConfig(tool_id="lookup_order", requires_approval=False)])

def _delivery_retriever() -> FakeRetriever:
    r = FakeRetriever()
    chunk = RetrievedChunk(
        chunk_id="delivery-1", source_id="shipping-delivery",
        content="Standard delivery costs AED 25 for orders below AED 250.", score=0.95,
        metadata={"source_name": "Shipping and delivery"})
    r.seed([chunk], workspace_id="ws-router", agent_id="agent-1")
    return r

def _state(text: str, *, conversation_id: str, locale: str = "en") -> tuple[AgentState, dict]:
    st = AgentState(
        workspace_id="ws-router", agent_id="agent-1", conversation_id=conversation_id,
        locale=locale, agent_config=_agent_config(), messages=[HumanMessage(content=text)])
    return st, make_thread_config("ws-router", conversation_id)

class _QueueDouble:
    def __init__(self, results: Sequence[Any]) -> None:
        self._results, self.requests = list(results), []
    def _next(self, request: Any, name: str) -> Any:
        self.requests.append(request)
        if not self._results:
            raise AssertionError(f"{name} has no more results")
        return self._results.pop(0)

class _SpyIntentRouter(_QueueDouble):
    async def classify(self, request: RouterRequest) -> RouterResult:
        return self._next(request, "SpyIntentRouter")

class _ScriptedPlanner(_QueueDouble):
    async def plan(self, request: PlanRequest) -> PlanResult:
        return self._next(request, "ScriptedPlanner")

class _RecordingExecutor:
    def __init__(self, data: dict[str, dict[str, Any]] | None = None) -> None:
        self.calls: list[Any] = []
        self._data = data or {}
    async def execute(
        self, call: Any, ctx: WorkspaceContext, scope: Any,
        *, emit: Callable[[EventType, dict[str, Any]], None] | None = None) -> ToolOutcome:
        self.calls.append(call)
        if emit is not None:
            emit(EventType.TOOL_STARTED, {"call_id": call.call_id, "tool_id": call.tool_id})
            summary = f"Order {call.arguments.get('order_number', '')} · shipped"
            emit(EventType.TOOL_COMPLETED, {
                "call_id": call.call_id, "status": "succeeded",
                "result_summary": summary, "initiated_by": scope.initiated_by})
        data = self._data.get(call.tool_id, dict(call.arguments))
        return ToolOutcome(
            call_id=call.call_id, tool_id=call.tool_id,
            side_effect_class=SideEffectClass.READ_ONLY, attempts=1,
            result=ToolResult(status="succeeded", data=data))

class _SlowRouterLLM:
    def __init__(self, delay: float = 0.25) -> None:
        self.capabilities = ProviderCaps(tools=False, json_mode=True, max_ctx=4096)
        self._delay, self.requests = delay, []
    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        await asyncio.sleep(self._delay)
        return LLMResponse(text='{"intent": "greeting"}', model="slow-router")
    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        raise AssertionError("LLMIntentRouter never streams")
        yield LLMChunk()  # pragma: no cover

def _lookup_plan(order_number: str | None = "#1042") -> PlanResult:
    args = {"step_1": {"order_number": order_number}} if order_number is not None else {}
    step = PlanStep(step_id="step_1", description="Look up the order.", tool_id="lookup_order")
    return PlanResult(
        plan=Plan(steps=[step]), step_arguments=args,
        prompt_versions={"planner": "sha256:planner-v1"})

def _clarification_step(question: str) -> dict[str, Any]:
    return {"kind": "answer", "text": json.dumps(
        {"confidence": 0.9, "citations": [], "needs_clarification": True, "answer": question})}

def _make_graph(
    *, llm: ScriptedLLM | None = None, intent_router: Any = None,
    planner: _ScriptedPlanner | None = None, executor_data: dict[str, dict[str, Any]] | None = None,
    conversation_manager: ConversationManager | None = None,
    prompt_store: FilePromptStore | None = None) -> SimpleNamespace:
    registry, retriever = _registry(), _delivery_retriever()
    actual_llm = ScriptedLLM([]) if llm is None else llm
    executor = _RecordingExecutor(executor_data)
    graph = build_graph(
        llm=actual_llm, prompt_store=prompt_store or FilePromptStore(_PROMPTS),
        retriever=retriever, tool_registry=registry, policy_evaluator=PolicyEngine(registry),
        tool_executor=executor, planner=planner, conversation_manager=conversation_manager,
        intent_router=intent_router)
    return SimpleNamespace(
        graph=graph, registry=registry, retriever=retriever, llm=actual_llm,
        executor=executor, planner=planner, intent_router=intent_router)

def _finals(result: dict[str, Any]) -> list[Any]:
    return [e for e in result["execution_trace"] if e.event_type == EventType.MESSAGE_FINAL.value]

@pytest.mark.asyncio
async def test_greeting_skips_retrieval_and_tools_and_preserves_router_version() -> None:
    rig = _make_graph(intent_router=_SpyIntentRouter(
        [RouterResult(intent="greeting", prompt_versions={"router": "sha256:router-v1"})]))
    result = await rig.graph.ainvoke(*_state("Good morning!", conversation_id="conv-greeting"))
    assert result["route"] == "greeting"
    assert result["prompt_versions"]["router"] == "sha256:router-v1"
    assert rig.retriever.calls == [] and rig.llm.requests == [] and rig.executor.calls == []
    assert any(isinstance(m, AIMessage) and m.content for m in result["messages"])
    ev_types = [ev.event_type for ev in result["execution_trace"]]
    assert EventType.MESSAGE_FINAL.value in ev_types
    assert not any(t.startswith("router.") for t in ev_types)

@pytest.mark.asyncio
async def test_question_flows_through_retriever_and_reasoner_with_citations() -> None:
    step = answer_step("Standard delivery costs AED 25.", confidence=0.95, citations=[1])
    rig = _make_graph(llm=ScriptedLLM([step]), intent_router=_SpyIntentRouter(
        [RouterResult(intent="question", prompt_versions={"router": "sha256:router-q"})]))
    state, cfg = _state("How much is standard shipping?", conversation_id="conv-question")
    result = await rig.graph.ainvoke(state, config=cfg)
    assert result["route"] == "question" and len(rig.retriever.calls) == 1
    assert rig.executor.calls == [] and len(result["citations"]) == 1
    assert result["citations"][0]["chunk_id"] == "delivery-1"
    assert result["prompt_versions"]["router"] == "sha256:router-q"
    finals = _finals(result)
    assert len(finals) == 1 and len(finals[0].data["citations"]) == 1

@pytest.mark.asyncio
async def test_task_flows_through_planner_and_tool_pipeline() -> None:
    rig = _make_graph(
        llm=ScriptedLLM([_SHIPPED_STEP]), planner=_ScriptedPlanner([_lookup_plan()]),
        executor_data=_ORDER_DATA, intent_router=_SpyIntentRouter(
            [RouterResult(intent="task", prompt_versions={"router": "sha256:router-task"})]))
    state, cfg = _state("Could you peek at order 1042 for me?", conversation_id="conv-task")
    result = await rig.graph.ainvoke(state, config=cfg)
    assert result["route"] == "task" and rig.planner is not None
    assert len(rig.planner.requests) == 1 and len(rig.executor.calls) == 1
    assert rig.executor.calls[0].tool_id == "lookup_order"
    assert rig.executor.calls[0].arguments == _ORDER_ARGS
    assert result["prompt_versions"]["router"] == "sha256:router-task"
    assert "#1042" in _finals(result)[0].data["text"]

@pytest.mark.asyncio
async def test_multiturn_followup_sends_history_without_duplicating_latest_turn() -> None:
    q = "Could you share your order number?"
    rig = _make_graph(
        llm=ScriptedLLM([_clarification_step(q), _SHIPPED_STEP]),
        planner=_ScriptedPlanner([_lookup_plan(None), _lookup_plan()]), executor_data=_ORDER_DATA,
        intent_router=_SpyIntentRouter([
            RouterResult(intent="task", prompt_versions={"router": "sha256:router-t1"}),
            RouterResult(intent="task", prompt_versions={"router": "sha256:router-t2"})]))
    st1, cfg = _state("Can you check my order?", conversation_id="conv-multiturn")
    assert (await rig.graph.ainvoke(st1, config=cfg))["messages"][-1].content == q
    assert rig.executor.calls == []
    turn2 = await rig.graph.ainvoke({"messages": [HumanMessage(content="#1042")]}, config=cfg)
    req = rig.intent_router.requests[1]
    assert len(rig.intent_router.requests) == 2 and req.user_message == "#1042"
    assert req.history == (
        RouterMessage(role="user", content="Can you check my order?"),
        RouterMessage(role="assistant", content=q))
    assert all("#1042" not in item.content for item in req.history)
    assert len(rig.executor.calls) == 1 and rig.executor.calls[0].arguments == _ORDER_ARGS
    assert turn2["route"] == "task"

@pytest.mark.asyncio
async def test_assistance_requested_emits_handoff_before_final_and_transitions_thread() -> None:
    cm, ctx = ConversationManager(), WorkspaceContext(workspace_id="ws-router")
    await cm.get_or_create_thread(ctx, "conv-assist", agent_id="agent-1")
    rig = _make_graph(conversation_manager=cm, intent_router=_SpyIntentRouter([RouterResult(
        intent="assistance_requested", prompt_versions={"router": "sha256:router-assist"})]))
    service = MessageService(rig.graph, tool_registry=rig.registry, conversation_manager=cm)
    async def collect() -> list[EventEnvelope]:
        out: list[EventEnvelope] = []
        sub = service.event_bus.subscribe("ws-router", "conv-assist")
        try:
            async for ev in sub:
                if ev is not None:
                    out.append(ev)
                    if ev.type is EventType.JOB_COMPLETED:
                        return out
        finally:
            await sub.aclose()
        return out
    collector = asyncio.create_task(collect())
    await asyncio.sleep(0)
    await service.submit_message(SubmitMessageCommand(
        workspace=ctx, conversation_id="conv-assist", idempotency_key="idem-assist-1",
        agent_id="agent-1", channel="widget", locale="en", sender=None,
        content="Connect me with someone who can actually fix this", agent_config=_agent_config()))
    events = await asyncio.wait_for(collector, timeout=3)
    types = [ev.type for ev in events]
    h_idx = types.index(EventType.HANDOFF_REQUESTED)
    assert h_idx < types.index(EventType.MESSAGE_FINAL)
    assert events[h_idx].data["reason"] == "assistance_requested"
    snap = await rig.graph.aget_state(make_thread_config("ws-router", "conv-assist"))
    assert snap.values["conversation_mode"] == ConversationMode.ASSISTANCE_REQUESTED.value
    thread = await cm.get_thread(ctx, "conv-assist")
    assert thread is not None and thread.mode == ConversationMode.ASSISTANCE_REQUESTED
    assert rig.retriever.calls == [] and rig.llm.requests == [] and rig.executor.calls == []

@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [ConversationMode.HUMAN_CONTROL, ConversationMode.CLOSED])
async def test_silent_modes_make_zero_downstream_calls(mode: ConversationMode) -> None:
    cm, ctx = ConversationManager(), WorkspaceContext(workspace_id="ws-router")
    conv_id = f"conv-{mode.value}"
    await cm.set_mode(ctx, conv_id, mode, actor="op-1", agent_id="agent-1")
    rig = _make_graph(
        planner=_ScriptedPlanner([]), conversation_manager=cm, intent_router=_SpyIntentRouter([]))
    result = await rig.graph.ainvoke(*_state("Where is my order #1042?", conversation_id=conv_id))
    assert result["route"] == "human_control" and rig.planner is not None
    assert rig.intent_router.requests == [] and rig.llm.requests == []
    assert rig.retriever.calls == [] and rig.planner.requests == [] and rig.executor.calls == []
    assert not any(isinstance(m, AIMessage) for m in result["messages"]) and not _finals(result)

@pytest.mark.asyncio
async def test_llm_timeout_falls_back_deterministically_through_real_llm_intent_router(
    caplog: pytest.LogCaptureFixture) -> None:
    store = FilePromptStore(_PROMPTS)
    slow_llm = _SlowRouterLLM(delay=0.25)
    router = LLMIntentRouter(slow_llm, prompt_store=store, timeout_seconds=0.05)
    rig = _make_graph(
        llm=ScriptedLLM([_SHIPPED_STEP]), planner=_ScriptedPlanner([_lookup_plan()]),
        executor_data=_ORDER_DATA, prompt_store=store, intent_router=router)
    user_text = "Where is my order #1042?"
    with caplog.at_level(logging.WARNING, logger="felops.services.router"):
        result = await rig.graph.ainvoke(*_state(user_text, conversation_id="conv-timeout"))
    expected_ver = store.resolve("router", "customer_support").version
    assert len(slow_llm.requests) == 1 and result["route"] == "task"
    assert result["prompt_versions"]["router"] == expected_ver
    assert len(rig.executor.calls) == 1 and rig.executor.calls[0].tool_id == "lookup_order"
    assert "fallback_reason=router_timeout" in caplog.text and user_text not in caplog.text
    assert _finals(result)

@pytest.mark.parametrize("bad_limit", [-1, True, False, 1.5, "6"])
def test_build_graph_rejects_invalid_router_max_history_messages(bad_limit: Any) -> None:
    with pytest.raises(ValueError, match="router_max_history_messages"):
        build_graph(router_max_history_messages=bad_limit)

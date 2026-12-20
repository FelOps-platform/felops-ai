"""Lean unit coverage for the bounded Planner v0 (task 3.8, ADR-0010)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command

from felops.adapters.prompts.file_store import FilePromptStore
from felops.domain.agent import (
    AgentConfig,
    AgentInstructions,
    AgentRef,
    AgentToolConfig,
    HandoffReason,
)
from felops.domain.events import EventEnvelope, EventType
from felops.domain.plan import Plan, PlanRequest, PlanStep
from felops.domain.policy import Decision, PolicyDecision
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.state import STATE_TYPES, AgentState, TraceEvent
from felops.domain.tools import (
    CatalogSnapshot,
    SideEffectClass,
    ToolError,
    ToolOutcome,
    ToolResult,
    ToolSpec,
)
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import build_graph, make_thread_config
from felops.orchestrator.nodes import make_planner_node, make_retriever_node
from felops.ports.llm import (
    LLMChunk,
    LLMError,
    LLMRequest,
    LLMResponse,
    ProviderCaps,
)
from felops.services.message_service import MessageService, SubmitMessageCommand
from felops.services.planner import Planner
from felops.services.policy import PolicyEngine
from felops.services.tool_registry import ToolRegistry, load_subagent_specs
from tests.fakes.retriever import FakeRetriever
from tests.fakes.scripted_llm import ScriptedLLM, answer_step, raw_step, tool_step

_ROOT = Path(__file__).resolve().parents[3]
_CATALOG = _ROOT / "fixtures" / "catalog" / "catalog.json"
_MANIFESTS = _ROOT / "config" / "subagents"
_PROMPTS = _ROOT / "prompts"

_BASE_TIME = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)

_SEND_INVOICE_ARGS: dict[str, Any] = {
    "invoice_number": "INV-2210",
    "amount": 349.0,
    "recipient_email": "sara.ali@example.com",
    "order_number": "#1042",
}
_CREATE_CASE_ARGS: dict[str, Any] = {
    "subject": "Invoice follow-up",
    "description": "Customer asked for invoice help.",
    "contact_email": "sara.ali@example.com",
    "priority": "normal",
}
_REFUND_ARGS: dict[str, Any] = {
    "order_number": "#1042",
    "amount": 120.0,
    "reason": "damaged_on_arrival",
}
_LOOKUP_DATA: dict[str, Any] = {
    "order_number": "#1042",
    "status": "shipped",
    "tracking_number": "TRK8812",
    "total": 349.0,
    "currency": "AED",
}


def _registry() -> ToolRegistry:
    payload = json.loads(_CATALOG.read_text(encoding="utf-8"))
    return ToolRegistry(
        CatalogSnapshot.model_validate(payload), load_subagent_specs(_MANIFESTS)
    )


def _config(*tools: tuple[str, bool]) -> AgentConfig:
    return AgentConfig(
        name="Dar Nour Support",
        instructions=AgentInstructions(role="Help customers with orders and invoices."),
        tools=[AgentToolConfig(tool_id=tool_id, requires_approval=flag) for tool_id, flag in tools],
    )


def _state(
    text: str,
    agent_config: AgentConfig,
    *,
    conversation_id: str,
    workspace_id: str = "ws-1",
    channel: str = "widget",
) -> tuple[AgentState, dict[str, Any]]:
    state = AgentState(
        workspace_id=workspace_id,
        agent_id="agent-1",
        conversation_id=conversation_id,
        channel=channel,
        agent_config=agent_config,
        messages=[HumanMessage(content=text)],
    )
    return state, make_thread_config(workspace_id, conversation_id)


class _MutableClock:
    def __init__(self, initial: datetime = _BASE_TIME) -> None:
        self.now = initial

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


class _RecordingExecutor:
    """ToolExecutor fake: records calls and emits ``tool.*`` trace events."""

    def __init__(
        self,
        *,
        fail_tools: Sequence[str] = (),
        fail_code: str = "provider_error",
        data: dict[str, dict[str, Any]] | None = None,
        on_execute: Callable[[Any], None] | None = None,
    ) -> None:
        self.calls: list[Any] = []
        self._fail_tools = set(fail_tools)
        self._fail_code = fail_code
        self._data = data or {}
        self._on_execute = on_execute

    async def execute(
        self,
        call: Any,
        ctx: WorkspaceContext,
        scope: Any,
        *,
        emit: Callable[[EventType, dict[str, Any]], None] | None = None,
    ) -> ToolOutcome:
        self.calls.append(call)
        if self._on_execute is not None:
            self._on_execute(call)
        failed = call.tool_id in self._fail_tools
        if emit is not None:
            emit(EventType.TOOL_STARTED, {"call_id": call.call_id, "tool_id": call.tool_id})
            emit(
                EventType.TOOL_COMPLETED,
                {
                    "call_id": call.call_id,
                    "status": "failed" if failed else "succeeded",
                    "result_summary": "failed" if failed else "done",
                    "initiated_by": scope.initiated_by,
                },
            )
        if failed:
            result = ToolResult(
                status="failed",
                error=ToolError(code=self._fail_code, message="mock failure"),
            )
        else:
            result = ToolResult(
                status="succeeded",
                data=self._data.get(call.tool_id, dict(call.arguments)),
            )
        return ToolOutcome(
            call_id=call.call_id,
            tool_id=call.tool_id,
            side_effect_class=SideEffectClass.READ_ONLY,
            attempts=1,
            result=result,
        )


class _SlowLLM:
    """LLM stub that never finishes inside the planner timeout."""

    def __init__(self, delay: float = 0.05) -> None:
        self.capabilities = ProviderCaps(tools=True, json_mode=True, max_ctx=8192)
        self._delay = delay
        self.calls = 0

    async def complete(self, req: LLMRequest) -> LLMResponse:
        self.calls += 1
        await asyncio.sleep(self._delay)
        return LLMResponse(text='{"steps": []}', model="slow")

    async def stream(self, req: LLMRequest) -> AsyncIterator[LLMChunk]:
        raise AssertionError("the planner never streams")
        yield LLMChunk()  # pragma: no cover


def _planner(
    llm: Any, registry: ToolRegistry, *, timeout_seconds: float = 15.0
) -> Planner:
    return Planner(
        llm,
        registry,
        FilePromptStore(_PROMPTS),
        max_steps=2,
        timeout_seconds=timeout_seconds,
    )


def _graph(
    llm: Any,
    registry: ToolRegistry,
    executor: Any,
    *,
    planner: Any = None,
    retriever: Any = None,
    policy_evaluator: Any = None,
    max_plan_steps: int = 2,
    max_tool_steps: int | None = None,
    clock: Callable[[], datetime] | None = None,
    checkpointer: Any = None,
):
    return build_graph(
        checkpointer=checkpointer,
        llm=llm,
        prompt_store=FilePromptStore(_PROMPTS),
        retriever=retriever,
        tool_registry=registry,
        policy_evaluator=policy_evaluator or PolicyEngine(registry),
        tool_executor=executor,
        planner=planner if planner is not None else _planner(llm, registry),
        max_plan_steps=max_plan_steps,
        max_tool_steps=max_tool_steps,
        max_plan_duration_seconds=45.0,
        clock=clock,
    )


def _step(
    step_id: str,
    tool_id: str | None,
    *,
    description: str = "planned step",
    depends_on: list[str] | None = None,
    arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "step_id": step_id,
        "description": description,
        "tool_id": tool_id,
    }
    if depends_on is not None:
        payload["depends_on"] = depends_on
    if arguments is not None:
        payload["arguments"] = arguments
    return payload


def _plan(*steps: dict[str, Any]) -> dict[str, Any]:
    return raw_step(json.dumps({"steps": list(steps)}))


async def _stream(
    graph: Any, input_value: Any, config: dict[str, Any]
) -> tuple[dict[str, Any], list[TraceEvent]]:
    final_state: dict[str, Any] = {}
    traces: list[TraceEvent] = []
    interrupts: Any = None
    async for mode, payload in graph.astream(
        input_value, config=config, stream_mode=["values", "updates", "custom"]
    ):
        if mode == "values":
            final_state = payload
        elif mode == "custom" and isinstance(payload, TraceEvent):
            traces.append(payload)
        elif mode == "updates" and isinstance(payload, dict):
            if "__interrupt__" in payload:
                interrupts = payload["__interrupt__"]
            for node_name, node_output in payload.items():
                if node_name == "__interrupt__" or not isinstance(node_output, dict):
                    continue
                traces.extend(
                    event
                    for event in (node_output.get("execution_trace") or ())
                    if isinstance(event, TraceEvent)
                )
    if interrupts is not None:
        final_state["__interrupt__"] = interrupts
    return final_state, traces


def _event_types(traces: Sequence[TraceEvent]) -> list[str]:
    return [event.event_type for event in traces]


# -- 1. single-step direct dispatch ---------------------------------------


@pytest.mark.asyncio
async def test_single_step_plan_dispatches_directly_without_trace_arguments() -> None:
    registry = _registry()
    executor = _RecordingExecutor()
    sentinel = "trace-leak-8811@example.com"
    args = {**_SEND_INVOICE_ARGS, "recipient_email": sentinel}
    llm = ScriptedLLM(
        [
            _plan(_step("step_1", "send_invoice", arguments=args)),
            answer_step("Invoice INV-2210 has been sent."),
        ]
    )
    graph = _graph(llm, registry, executor)
    state, cfg = _state(
        "Send invoice INV-2210 now", _config(("send_invoice", False)), conversation_id="conv-1"
    )

    result, traces = await _stream(graph, state, cfg)

    assert [request.metadata["node"] for request in llm.requests] == ["planner", "reasoner"]
    assert "Tool execution results" in llm.requests[1].messages[0].content
    assert [call.tool_id for call in executor.calls] == ["send_invoice"]
    assert result["plan"].steps[0].status == "done"
    assert result["handoff"] is None

    plan_events = [event for event in traces if event.event_type == "plan.created"]
    assert len(plan_events) == 1
    assert plan_events[0].data["steps"][0]["status"] == "pending"
    assert "arguments" not in json.dumps(plan_events[0].data)
    assert sentinel not in json.dumps([event.model_dump(mode="json") for event in traces])


# -- 2. dependent steps always go through the reasoner --------------------


@pytest.mark.asyncio
async def test_dependent_tool_step_always_routes_through_reasoner() -> None:
    registry = _registry()
    executor = _RecordingExecutor(data={"lookup_order": _LOOKUP_DATA})
    bogus = {**_REFUND_ARGS, "amount": 1.0}
    llm = ScriptedLLM(
        [
            _plan(
                _step("step_1", "lookup_order", arguments={"order_number": "#1042"}),
                _step(
                    "step_2",
                    "refund_order",
                    depends_on=["step_1"],
                    arguments=bogus,
                ),
            ),
            tool_step(
                "refund_order", {**_REFUND_ARGS, "amount": 349.0}, call_id="call_refund"
            ),
            answer_step("Refund of AED 349.0 issued."),
        ]
    )
    graph = _graph(llm, registry, executor)
    state, cfg = _state(
        "Refund my order #1042",
        _config(("lookup_order", False), ("refund_order", False)),
        conversation_id="conv-2",
    )

    result, _ = await _stream(graph, state, cfg)

    assert [request.metadata["node"] for request in llm.requests] == [
        "planner",
        "reasoner",
        "reasoner",
    ]
    active_prompt = llm.requests[1].messages[0].content
    assert "ACTIVE PLANNED STEP" in active_prompt
    assert "refund_order" in active_prompt
    assert [call.tool_id for call in executor.calls] == ["lookup_order", "refund_order"]
    assert executor.calls[1].arguments["amount"] == 349.0
    assert result["plan_step_args"]["step_2"]["amount"] == 1.0
    assert result["plan"].steps[1].status == "done"


# -- 3. knowledge steps ----------------------------------------------------


@pytest.mark.asyncio
async def test_knowledge_then_tool_plan_advances_through_retriever() -> None:
    registry = _registry()
    executor = _RecordingExecutor()
    retriever = FakeRetriever(
        [
            RetrievedChunk(
                chunk_id="kb-1",
                source_id="refunds",
                content="Refunds require human approval.",
                score=0.9,
                metadata={"source_name": "refunds.md"},
            )
        ]
    )
    llm = ScriptedLLM(
        [
            _plan(
                _step("step_1", None, description="Find refund policy"),
                _step("step_2", "lookup_order", arguments={"order_number": "#1042"}),
            ),
            answer_step("Order #1042 shipped; refunds need approval.", citations=["kb-1"]),
        ]
    )
    graph = _graph(llm, registry, executor, retriever=retriever)
    state, cfg = _state(
        "Look up order #1042 and the refund policy",
        _config(("lookup_order", False)),
        conversation_id="conv-3a",
    )

    result, _ = await _stream(graph, state, cfg)

    assert [call.tool_id for call in executor.calls] == ["lookup_order"]
    assert [step.status for step in result["plan"].steps] == ["done", "done"]
    assert [chunk.chunk_id for chunk in result["retrieved_context"]] == ["kb-1"]
    assert result["handoff"] is None


@pytest.mark.asyncio
async def test_knowledge_only_plan_completes_and_answers_from_chunks() -> None:
    registry = _registry()
    executor = _RecordingExecutor()
    retriever = FakeRetriever(
        [
            RetrievedChunk(
                chunk_id="kb-1",
                source_id="refunds",
                content="Refunds require human approval.",
                score=0.9,
                metadata={"source_name": "refunds.md"},
            )
        ]
    )
    llm = ScriptedLLM(
        [
            _plan(_step("step_1", None, description="Find refund policy")),
            answer_step("Refunds require human approval.", citations=["kb-1"]),
        ]
    )
    graph = _graph(llm, registry, executor, retriever=retriever)
    state, cfg = _state("Look up the refund policy", _config(), conversation_id="conv-3b")

    result, _ = await _stream(graph, state, cfg)

    assert executor.calls == []
    assert result["plan"].is_complete()
    assert result["handoff"] is None
    assert "refund" in result["messages"][-1].content.lower()


@pytest.mark.asyncio
async def test_retriever_none_completes_active_knowledge_step_cleanly() -> None:
    node = make_retriever_node(None)
    state = AgentState(
        workspace_id="ws-1",
        agent_id="agent-1",
        conversation_id="conv-3c",
        agent_config=_config(),
        messages=[HumanMessage(content="What is the refund policy?")],
        plan=Plan(
            steps=[
                PlanStep(
                    step_id="step_1",
                    description="Find refund policy",
                    tool_id=None,
                    status="running",
                )
            ],
            cursor=0,
        ),
        plan_started_at=_BASE_TIME,
    )

    update = await node(state)

    assert update["retrieved_context"] == []
    assert update["plan"].is_complete()
    assert update["plan_started_at"] is None


# -- 4. effective-set enforcement -----------------------------------------


@pytest.mark.asyncio
async def test_out_of_effective_set_past_cap_fails_closed_before_plan_created() -> None:
    registry = _registry()
    executor = _RecordingExecutor()
    llm = ScriptedLLM(
        [
            _plan(
                _step("step_1", "lookup_order", arguments={"order_number": "#1042"}),
                _step("step_2", "get_invoice", arguments={"invoice_number": "INV-2210"}),
                _step("step_3", "refund_order", arguments=_REFUND_ARGS),
            )
        ]
    )
    graph = _graph(llm, registry, executor)
    state, cfg = _state(
        "Look up order #1042",
        _config(("lookup_order", False), ("get_invoice", False)),
        conversation_id="conv-4a",
    )

    result, traces = await _stream(graph, state, cfg)

    assert executor.calls == []
    assert "plan.created" not in _event_types(traces)
    assert result["plan"] is None
    assert result["policy_decision"].decision is PolicyDecision.DENY
    assert result["policy_decision"].reason == "out_of_effective_set"


@pytest.mark.asyncio
async def test_mid_plan_revocation_on_approval_resume_fails_closed() -> None:
    registry = _registry()
    executor = _RecordingExecutor()
    llm = ScriptedLLM(
        [
            _plan(
                _step("step_1", "send_invoice", arguments=_SEND_INVOICE_ARGS),
                _step("step_2", "create_case", arguments=_CREATE_CASE_ARGS),
            )
        ]
    )
    graph = _graph(llm, registry, executor)
    state, cfg = _state(
        "Send invoice INV-2210 now",
        _config(("send_invoice", True), ("create_case", False)),
        conversation_id="conv-4b",
    )

    paused, _ = await _stream(graph, state, cfg)
    assert "__interrupt__" in paused

    await graph.aupdate_state(cfg, {"agent_config": _config(("send_invoice", True))})
    resumed, _ = await _stream(
        graph,
        Command(resume={"decision": "approved", "approver_id": "mem_77"}),
        cfg,
    )

    assert [call.tool_id for call in executor.calls] == ["send_invoice"]
    assert resumed["plan"].steps[0].status == "done"
    assert resumed["plan"].steps[1].status == "failed"
    assert resumed["policy_decision"].decision is PolicyDecision.DENY
    assert resumed["policy_decision"].reason == "out_of_effective_set"


# -- 5. caps and DAG validation -------------------------------------------


@pytest.mark.asyncio
async def test_three_step_plan_is_bounded_to_two() -> None:
    registry = _registry()
    executor = _RecordingExecutor()
    llm = ScriptedLLM(
        [
            _plan(
                _step("step_1", "lookup_order", arguments={"order_number": "#1042"}),
                _step("step_2", "get_invoice", arguments={"invoice_number": "INV-2210"}),
                _step("step_3", "create_case", arguments=_CREATE_CASE_ARGS),
            ),
            answer_step("Order and invoice retrieved."),
        ]
    )
    graph = _graph(llm, registry, executor)
    state, cfg = _state(
        "Look up order #1042",
        _config(("lookup_order", False), ("get_invoice", False), ("create_case", False)),
        conversation_id="conv-5a",
    )

    result, traces = await _stream(graph, state, cfg)

    assert [call.tool_id for call in executor.calls] == ["lookup_order", "get_invoice"]
    assert len(result["plan"].steps) == 2
    plan_events = [event for event in traces if event.event_type == "plan.created"]
    assert len(plan_events[0].data["steps"]) == 2


@pytest.mark.parametrize(
    "steps",
    [
        [
            _step(
                "step_1",
                "lookup_order",
                depends_on=["step_1"],
                arguments={"order_number": "#1042"},
            )
        ],
        [
            _step("step_1", "lookup_order", depends_on=["step_2"]),
            _step("step_2", "get_invoice", arguments={"invoice_number": "INV-2210"}),
        ],
        [
            _step("step_1", "lookup_order", depends_on=["step_2"]),
            _step("step_2", "get_invoice", depends_on=["step_1"]),
        ],
    ],
    ids=["self-reference", "forward-reference", "cycle"],
)
@pytest.mark.asyncio
async def test_invalid_depends_on_is_rejected_before_plan_created(
    steps: list[dict[str, Any]],
) -> None:
    registry = _registry()
    executor = _RecordingExecutor()
    llm = ScriptedLLM([_plan(*steps)])
    graph = _graph(llm, registry, executor)
    state, cfg = _state(
        "Look up order #1042",
        _config(("lookup_order", False), ("get_invoice", False)),
        conversation_id="conv-5b",
    )

    result, traces = await _stream(graph, state, cfg)

    assert executor.calls == []
    assert "plan.created" not in _event_types(traces)
    assert result["plan"] is None
    assert result["handoff"] is HandoffReason.LOW_CONFIDENCE


def test_max_plan_steps_above_two_is_rejected() -> None:
    registry = _registry()
    llm = ScriptedLLM([])

    with pytest.raises(ValueError, match="max_steps"):
        Planner(llm, registry, max_steps=3)
    with pytest.raises(ValueError, match="max_plan_steps"):
        build_graph(max_plan_steps=3)
    with pytest.raises(ValueError, match="max_plan_steps"):
        make_planner_node(max_plan_steps=3)


@pytest.mark.asyncio
async def test_planner_timeout_hands_off_with_low_confidence() -> None:
    registry = _registry()
    executor = _RecordingExecutor()
    slow = _SlowLLM(delay=0.05)
    planner = _planner(slow, registry, timeout_seconds=0.01)
    graph = _graph(slow, registry, executor, planner=planner)
    state, cfg = _state(
        "Look up order #1042", _config(("lookup_order", False)), conversation_id="conv-5c"
    )

    result, traces = await _stream(graph, state, cfg)

    assert slow.calls == 1
    assert executor.calls == []
    assert "plan.created" not in _event_types(traces)
    assert result["plan"] is None
    assert result["handoff"] is HandoffReason.LOW_CONFIDENCE


@pytest.mark.asyncio
async def test_duration_cap_fails_closed_before_step_two() -> None:
    registry = _registry()
    clock = _MutableClock()
    executor = _RecordingExecutor(on_execute=lambda _call: clock.advance(50))
    llm = ScriptedLLM(
        [
            _plan(
                _step("step_1", "lookup_order", arguments={"order_number": "#1042"}),
                _step("step_2", "get_invoice", arguments={"invoice_number": "INV-2210"}),
            )
        ]
    )
    graph = _graph(llm, registry, executor, clock=clock)
    state, cfg = _state(
        "Look up order #1042",
        _config(("lookup_order", False), ("get_invoice", False)),
        conversation_id="conv-5d",
    )

    result, traces = await _stream(graph, state, cfg)

    assert [call.tool_id for call in executor.calls] == ["lookup_order"]
    assert result["plan"].steps[0].status == "done"
    assert result["plan"].steps[1].status == "failed"
    assert result["handoff"] is HandoffReason.TOOL_FAILED
    types = _event_types(traces)
    assert "handoff.requested" in types
    handoff = next(event for event in traces if event.event_type == "handoff.requested")
    assert handoff.data == {"reason": "tool_failed"}
    assert types.index("handoff.requested") < types.index("message.final")
    assert "couldn't complete" in result["messages"][-1].content.lower()


@pytest.mark.asyncio
async def test_approval_pause_time_does_not_count_against_duration_cap() -> None:
    registry = _registry()
    clock = _MutableClock()
    executor = _RecordingExecutor()
    llm = ScriptedLLM(
        [
            _plan(
                _step("step_1", "send_invoice", arguments=_SEND_INVOICE_ARGS),
                _step("step_2", "create_case", arguments=_CREATE_CASE_ARGS),
            ),
            answer_step("Invoice sent and a case was opened."),
        ]
    )
    graph = _graph(llm, registry, executor, clock=clock)
    state, cfg = _state(
        "Send invoice INV-2210 now",
        _config(("send_invoice", True), ("create_case", False)),
        conversation_id="conv-5e",
    )

    paused, _ = await _stream(graph, state, cfg)
    assert paused["plan_started_at"] is None
    assert paused["plan_elapsed_seconds"] == 0.0

    clock.advance(3600)
    resumed, _ = await _stream(
        graph,
        Command(resume={"decision": "approved", "approver_id": "mem_77"}),
        cfg,
    )

    assert [call.tool_id for call in executor.calls] == ["send_invoice", "create_case"]
    assert resumed["plan"].is_complete()
    assert resumed["handoff"] is None


# -- 6. failed steps never claim success ----------------------------------


@pytest.mark.asyncio
async def test_failed_first_step_skips_remaining_and_requests_handoff() -> None:
    registry = _registry()
    executor = _RecordingExecutor(fail_tools={"send_invoice"})
    llm = ScriptedLLM(
        [
            _plan(
                _step("step_1", "send_invoice", arguments=_SEND_INVOICE_ARGS),
                _step("step_2", "create_case", arguments=_CREATE_CASE_ARGS),
            )
        ]
    )
    graph = _graph(llm, registry, executor)
    state, cfg = _state(
        "Send invoice INV-2210 now",
        _config(("send_invoice", False), ("create_case", False)),
        conversation_id="conv-6a",
    )

    result, traces = await _stream(graph, state, cfg)

    assert [call.tool_id for call in executor.calls] == ["send_invoice"]
    assert result["plan"].steps[0].status == "failed"
    assert result["plan"].steps[1].status == "pending"
    assert result["handoff"] is HandoffReason.TOOL_FAILED
    handoff = next(event for event in traces if event.event_type == "handoff.requested")
    assert handoff.data == {"reason": "tool_failed"}
    reply = result["messages"][-1].content.lower()
    assert "couldn't complete" in reply
    assert "sent" not in reply


@pytest.mark.asyncio
async def test_failed_step_after_approval_never_claims_success() -> None:
    registry = _registry()
    executor = _RecordingExecutor(fail_tools={"create_case"})
    llm = ScriptedLLM(
        [
            _plan(
                _step("step_1", "send_invoice", arguments=_SEND_INVOICE_ARGS),
                _step("step_2", "create_case", arguments=_CREATE_CASE_ARGS),
            )
        ]
    )
    graph = _graph(llm, registry, executor)
    state, cfg = _state(
        "Send invoice INV-2210 now",
        _config(("send_invoice", True), ("create_case", False)),
        conversation_id="conv-6b",
    )

    paused, _ = await _stream(graph, state, cfg)
    assert "__interrupt__" in paused
    resumed, traces = await _stream(
        graph,
        Command(resume={"decision": "approved", "approver_id": "mem_77"}),
        cfg,
    )

    assert [call.tool_id for call in executor.calls] == ["send_invoice", "create_case"]
    assert resumed["plan"].steps[0].status == "done"
    assert resumed["plan"].steps[1].status == "failed"
    assert resumed["handoff"] is HandoffReason.TOOL_FAILED
    types = _event_types(traces)
    assert "approval.resolved" in types
    assert "handoff.requested" in types
    reply = resumed["messages"][-1].content.lower()
    assert "couldn't complete" in reply
    assert "sent" not in reply


# -- 7. approval pause/resume, turn reset & SSE envelope ------------------


@pytest.mark.asyncio
async def test_strict_msgpack_pause_resume_and_turn_two_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import langgraph.checkpoint.serde._msgpack as _msgpack

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    monkeypatch.setattr(_msgpack, "STRICT_MSGPACK_ENABLED", True)

    registry = _registry()
    executor = _RecordingExecutor()
    llm = ScriptedLLM(
        [
            _plan(
                _step("step_1", "send_invoice", arguments=_SEND_INVOICE_ARGS),
                _step("step_2", "create_case", arguments=_CREATE_CASE_ARGS),
            ),
            answer_step("Invoice sent and a case was opened."),
            _plan(_step("step_1", "lookup_order", arguments={"order_number": "#1042"})),
            answer_step("Order #1042 has shipped."),
        ]
    )
    saver = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES))
    graph = _graph(llm, registry, executor, checkpointer=saver)
    state, cfg = _state(
        "Send invoice INV-2210 now",
        _config(("send_invoice", True), ("create_case", False)),
        conversation_id="conv-7a",
    )

    paused, pause_traces = await _stream(graph, state, cfg)
    assert "__interrupt__" in paused
    assert paused["plan"].steps[0].status == "running"
    assert paused["plan"].steps[1].status == "pending"
    assert paused["plan_started_at"] is None
    assert _event_types(pause_traces).count("plan.created") == 1
    snapshot = await graph.aget_state(cfg)
    assert snapshot.values["plan"].steps[0].status == "running"

    resumed, resume_traces = await _stream(
        graph,
        Command(resume={"decision": "approved", "approver_id": "mem_77"}),
        cfg,
    )
    completed = next(
        event for event in resume_traces if event.event_type == "tool.completed"
    )
    assert completed.data["initiated_by"] == "mem_77"
    assert resumed["plan"].is_complete()
    assert "plan.created" not in _event_types(resume_traces)

    turn_two_state, _ = _state(
        "Look up order #1042", _config(("lookup_order", False)), conversation_id="conv-7a"
    )
    turn_two, turn_two_traces = await _stream(graph, turn_two_state, cfg)

    assert _event_types(turn_two_traces).count("plan.created") == 1
    assert [step.tool_id for step in turn_two["plan"].steps] == ["lookup_order"]
    assert turn_two["plan_step_args"] == {"step_1": {"order_number": "#1042"}}
    assert "INV-2210" not in json.dumps(turn_two["plan_step_args"])
    assert turn_two["plan_started_at"] is None
    assert turn_two["plan_elapsed_seconds"] == 0.0


@pytest.mark.asyncio
async def test_message_service_publishes_plan_created_with_full_envelope() -> None:
    registry = _registry()
    executor = _RecordingExecutor()
    llm = ScriptedLLM(
        [
            _plan(_step("step_1", "lookup_order", arguments={"order_number": "#1042"})),
            answer_step("Order #1042 has shipped."),
        ]
    )
    service = MessageService(_graph(llm, registry, executor))

    async def collect(conversation_id: str) -> list[EventEnvelope]:
        events: list[EventEnvelope] = []
        subscription = service.event_bus.subscribe("ws-1", conversation_id)
        try:
            async for event in subscription:
                if event is None:
                    continue
                events.append(event)
                if event.type is EventType.JOB_COMPLETED:
                    return events
        finally:
            await subscription.aclose()
        return events

    collector = asyncio.create_task(collect("conv-7b"))
    await asyncio.sleep(0)
    await service.submit_message(
        SubmitMessageCommand(
            workspace=WorkspaceContext(workspace_id="ws-1"),
            conversation_id="conv-7b",
            idempotency_key="idem-7b",
            agent_id="agent-1",
            channel="widget",
            content="Look up order #1042",
            locale="en",
            sender=None,
            agent_config=_config(("lookup_order", False)),
        )
    )
    events = await asyncio.wait_for(collector, timeout=5)

    plan_events = [event for event in events if event.type is EventType.PLAN_CREATED]
    assert len(plan_events) == 1
    envelope = plan_events[0]
    assert set(EventEnvelope.model_fields) == {
        "event_id",
        "seq",
        "ts",
        "type",
        "workspace_id",
        "agent_id",
        "sub_agent_id",
        "conversation_id",
        "job_id",
        "data",
    }
    assert envelope.sub_agent_id == "customer_support"
    assert set(envelope.data) == {"steps"}
    step = envelope.data["steps"][0]
    assert set(step) == {"step_id", "description", "tool_id", "depends_on", "status"}
    assert step["status"] == "pending"
    assert step["tool_id"] == "lookup_order"
    types = [event.type for event in events]
    assert types.index(EventType.PLAN_CREATED) < types.index(EventType.TOOL_STARTED)
    assert types[-1] is EventType.JOB_COMPLETED
    assert [event.seq for event in events] == list(range(1, len(events) + 1))


# -- 8. review gaps & hardening invariants ---------------------------------


class _RaisingLLM(ScriptedLLM):
    """ScriptedLLM variant supporting explicit LLMError steps on complete/stream."""

    async def complete(self, req: LLMRequest) -> LLMResponse:
        if self._steps and self._steps[0].get("kind") == "error":
            self.requests.append(req)
            step = self._next()
            raise LLMError(
                step["message"],
                retryable=bool(step.get("retryable", False)),
                code=step.get("code"),
            )
        return await super().complete(req)

    async def stream(self, req: LLMRequest) -> AsyncIterator[LLMChunk]:
        if self._steps and self._steps[0].get("kind") == "error":
            self.requests.append(req)
            step = self._next()
            raise LLMError(
                step["message"],
                retryable=bool(step.get("retryable", False)),
                code=step.get("code"),
            )
        async for chunk in super().stream(req):
            yield chunk


class _FailingRetriever:
    async def retrieve(self, query: Any, ctx: WorkspaceContext) -> list[RetrievedChunk]:
        raise RuntimeError("qdrant unavailable")


class _AdvancingPolicy:
    """Wrap PolicyEngine to simulate elapsed active work before policy evaluation."""

    def __init__(self, inner: PolicyEngine, clock: _MutableClock, advance_seconds: float) -> None:
        self._inner = inner
        self._clock = clock
        self._advance_seconds = advance_seconds
        self._advanced = False

    def evaluate(
        self, call: Any, agent_ref: AgentRef, agent_config: AgentConfig | None
    ) -> Decision:
        if not self._advanced:
            self._advanced = True
            self._clock.advance(self._advance_seconds)
        return self._inner.evaluate(call, agent_ref, agent_config)


def _error_step(
    message: str, *, code: str, retryable: bool = False
) -> dict[str, Any]:
    return {
        "kind": "error",
        "message": message,
        "code": code,
        "retryable": retryable,
    }


@pytest.mark.asyncio
async def test_has_retriever_false_filters_knowledge_step_and_rejects_dangling_dep() -> None:
    registry = _registry()
    executor = _RecordingExecutor()

    # Filtered knowledge step leaves the runnable tool step executing cleanly.
    llm_ok = ScriptedLLM(
        [
            _plan(
                _step("step_1", None, description="Check KB"),
                _step("step_2", "lookup_order", arguments={"order_number": "#1042"}),
            ),
            answer_step("Order #1042 is shipped."),
        ]
    )
    graph_ok = _graph(llm_ok, registry, executor, retriever=None)
    state, cfg = _state(
        "Look up order #1042", _config(("lookup_order", False)), conversation_id="conv-gap1a"
    )
    res_ok, traces_ok = await _stream(graph_ok, state, cfg)

    plan_evt = next(e for e in traces_ok if e.event_type == "plan.created")
    assert [s["tool_id"] for s in plan_evt.data["steps"]] == ["lookup_order"]
    assert [c.tool_id for c in executor.calls] == ["lookup_order"]
    assert res_ok["plan"].is_complete()

    # Dangling depends_on pointing to omitted knowledge step fails closed.
    executor_bad = _RecordingExecutor()
    llm_bad = ScriptedLLM(
        [
            _plan(
                _step("step_1", None, description="Check KB"),
                _step(
                    "step_2",
                    "lookup_order",
                    depends_on=["step_1"],
                    arguments={"order_number": "#1042"},
                ),
            )
        ]
    )
    graph_bad = _graph(llm_bad, registry, executor_bad, retriever=None)
    state_bad, cfg_bad = _state(
        "Look up order #1042", _config(("lookup_order", False)), conversation_id="conv-gap1b"
    )
    res_bad, traces_bad = await _stream(graph_bad, state_bad, cfg_bad)

    assert executor_bad.calls == []
    assert "plan.created" not in _event_types(traces_bad)
    assert res_bad["plan"] is None
    assert res_bad["handoff"] is HandoffReason.LOW_CONFIDENCE


@pytest.mark.parametrize("channel", ["widget", "whatsapp"])
@pytest.mark.asyncio
async def test_reasoner_clarification_on_active_step_with_prior_tool_result(
    channel: str,
) -> None:
    registry = _registry()
    executor = _RecordingExecutor(data={"lookup_order": _LOOKUP_DATA})
    llm = ScriptedLLM(
        [
            _plan(
                _step("step_1", "lookup_order", arguments={"order_number": "#1042"}),
                _step("step_2", "refund_order", depends_on=["step_1"]),
            ),
            raw_step(
                json.dumps(
                    {
                        "needs_clarification": True,
                        "confidence": 0.9,
                        "citations": [],
                        "answer": "Please share the reason for your refund.",
                    }
                )
            ),
        ]
    )
    graph = _graph(llm, registry, executor)
    state, cfg = _state(
        "Refund my order #1042",
        _config(("lookup_order", False), ("refund_order", False)),
        conversation_id=f"conv-gap2-{channel}",
        channel=channel,
    )

    result, _ = await _stream(graph, state, cfg)

    assert [c.tool_id for c in executor.calls] == ["lookup_order"]
    assert result["needs_clarification"] is True
    assert result["plan_started_at"] is None
    assert result["handoff"] is None
    assert "reason for your refund" in result["messages"][-1].content.lower()


@pytest.mark.parametrize("channel", ["widget", "whatsapp"])
@pytest.mark.asyncio
async def test_reasoner_tool_use_failed_on_active_step_fails_closed(channel: str) -> None:
    registry = _registry()
    executor = _RecordingExecutor(data={"lookup_order": _LOOKUP_DATA})
    llm = _RaisingLLM(
        [
            _plan(
                _step("step_1", "lookup_order", arguments={"order_number": "#1042"}),
                _step("step_2", "refund_order", depends_on=["step_1"]),
            ),
            _error_step("bad tool payload", code="tool_use_failed"),
        ]
    )
    graph = _graph(llm, registry, executor)
    state, cfg = _state(
        "Refund my order #1042",
        _config(("lookup_order", False), ("refund_order", False)),
        conversation_id=f"conv-gap3-{channel}",
        channel=channel,
    )

    result, _ = await _stream(graph, state, cfg)

    assert [r.metadata["node"] for r in llm.requests] == ["planner", "reasoner"]
    assert [c.tool_id for c in executor.calls] == ["lookup_order"]
    assert result["plan"].steps[0].status == "done"
    assert result["plan"].steps[1].status == "failed"
    assert result["plan_started_at"] is None
    assert result["handoff"] is HandoffReason.TOOL_FAILED
    assert result["draft_answer"] is None
    assert "couldn't complete" in result["messages"][-1].content.lower()


@pytest.mark.asyncio
async def test_post_approval_dependent_step_uses_step_continuation_cue() -> None:
    registry = _registry()
    executor = _RecordingExecutor()
    llm = ScriptedLLM(
        [
            _plan(
                _step("step_1", "send_invoice", arguments=_SEND_INVOICE_ARGS),
                _step("step_2", "create_case", depends_on=["step_1"]),
            ),
            tool_step("create_case", _CREATE_CASE_ARGS, call_id="call_case"),
            answer_step("Invoice sent and case opened."),
        ]
    )
    graph = _graph(llm, registry, executor)
    state, cfg = _state(
        "Send invoice INV-2210 now",
        _config(("send_invoice", True), ("create_case", False)),
        conversation_id="conv-gap4",
    )

    paused, _ = await _stream(graph, state, cfg)
    assert "__interrupt__" in paused

    resumed, _ = await _stream(
        graph,
        Command(resume={"decision": "approved", "approver_id": "mem_1"}),
        cfg,
    )

    step2_req = llm.requests[1]
    assert step2_req.metadata["node"] == "reasoner"
    assert step2_req.messages[-1].role == "user"
    assert "execute the next planned step" in step2_req.messages[-1].content
    assert "create_case" in step2_req.messages[-1].content
    assert [tool.name for tool in step2_req.tools] == ["create_case"]
    assert [c.tool_id for c in executor.calls] == ["send_invoice", "create_case"]
    assert resumed["plan"].is_complete()


@pytest.mark.parametrize(
    ("mode", "expected_reason"),
    [
        ("rejected", "approval_rejected"),
        ("expired", "approval_expired"),
        ("revoked", "approval_tool_revoked"),
    ],
)
@pytest.mark.asyncio
async def test_approval_failure_modes_mark_active_step_failed_and_skip_step_two(
    mode: str, expected_reason: str
) -> None:
    registry = _registry()
    clock = _MutableClock()
    executor = _RecordingExecutor()
    llm = ScriptedLLM(
        [
            _plan(
                _step("step_1", "send_invoice", arguments=_SEND_INVOICE_ARGS),
                _step("step_2", "create_case", arguments=_CREATE_CASE_ARGS),
            )
        ]
    )
    graph = _graph(llm, registry, executor, clock=clock)
    state, cfg = _state(
        "Send invoice INV-2210 now",
        _config(("send_invoice", True), ("create_case", False)),
        conversation_id=f"conv-gap5-{mode}",
    )

    paused, _ = await _stream(graph, state, cfg)
    assert "__interrupt__" in paused

    if mode == "rejected":
        resume_payload: dict[str, Any] = {"decision": "rejected", "approver_id": "mem_1"}
    elif mode == "expired":
        clock.advance(86_401)
        resume_payload = {"decision": "approved", "approver_id": "mem_1"}
    else:
        resume_payload = {
            "decision": "approved",
            "approver_id": "mem_1",
            "agent_config": _config(("create_case", False)),
        }

    resumed, _ = await _stream(graph, Command(resume=resume_payload), cfg)

    assert executor.calls == []
    assert resumed["plan"].steps[0].status == "failed"
    assert resumed["plan"].steps[1].status == "pending"
    assert resumed["plan_started_at"] is None
    assert resumed["policy_decision"].decision is PolicyDecision.DENY
    assert resumed["policy_decision"].reason == expected_reason


@pytest.mark.asyncio
async def test_tool_selector_active_step_lock_denies_wrong_tool_and_fails_step() -> None:
    registry = _registry()
    executor = _RecordingExecutor()
    llm = ScriptedLLM(
        [
            _plan(_step("step_1", "lookup_order")),
            tool_step("get_invoice", {"invoice_number": "INV-2210"}),
        ]
    )
    graph = _graph(llm, registry, executor)
    state, cfg = _state(
        "Look up order #1042",
        _config(("lookup_order", False), ("get_invoice", False)),
        conversation_id="conv-gap6",
    )

    result, _ = await _stream(graph, state, cfg)

    assert executor.calls == []
    assert result["plan"].steps[0].status == "failed"
    assert result["plan_started_at"] is None
    assert result["policy_decision"].decision is PolicyDecision.DENY
    assert result["policy_decision"].reason == "out_of_effective_set"


@pytest.mark.asyncio
async def test_max_tool_steps_one_fails_closed_before_step_two() -> None:
    registry = _registry()
    executor = _RecordingExecutor()
    llm = ScriptedLLM(
        [
            _plan(
                _step("step_1", "lookup_order", arguments={"order_number": "#1042"}),
                _step("step_2", "get_invoice", arguments={"invoice_number": "INV-2210"}),
            )
        ]
    )
    graph = _graph(llm, registry, executor, max_plan_steps=2, max_tool_steps=1)
    state, cfg = _state(
        "Look up order #1042",
        _config(("lookup_order", False), ("get_invoice", False)),
        conversation_id="conv-gap7",
    )

    result, _ = await _stream(graph, state, cfg)

    assert [c.tool_id for c in executor.calls] == ["lookup_order"]
    assert result["plan"].steps[0].status == "done"
    assert result["plan"].steps[1].status == "failed"
    assert result["plan_started_at"] is None
    assert result["handoff"] is HandoffReason.TOOL_FAILED


@pytest.mark.parametrize(
    ("post_resume_seconds", "should_exceed"),
    [(30.0, True), (10.0, False)],
)
@pytest.mark.asyncio
async def test_pre_pause_active_duration_accumulates_across_pause(
    post_resume_seconds: float, should_exceed: bool
) -> None:
    registry = _registry()
    clock = _MutableClock()
    policy = _AdvancingPolicy(PolicyEngine(registry), clock, advance_seconds=20.0)
    executor = _RecordingExecutor(
        on_execute=lambda call: (
            clock.advance(post_resume_seconds) if call.tool_id == "send_invoice" else None
        )
    )
    llm = ScriptedLLM(
        [
            _plan(
                _step("step_1", "send_invoice", arguments=_SEND_INVOICE_ARGS),
                _step("step_2", "create_case", arguments=_CREATE_CASE_ARGS),
            ),
            answer_step("Invoice sent and case created."),
        ]
    )
    graph = _graph(llm, registry, executor, policy_evaluator=policy, clock=clock)
    state, cfg = _state(
        "Send invoice INV-2210 now",
        _config(("send_invoice", True), ("create_case", False)),
        conversation_id=f"conv-gap8-{int(post_resume_seconds)}",
    )

    paused, _ = await _stream(graph, state, cfg)
    assert paused["plan_elapsed_seconds"] == pytest.approx(20.0)
    assert paused["plan_started_at"] is None

    clock.advance(3600)
    resumed, _ = await _stream(
        graph,
        Command(resume={"decision": "approved", "approver_id": "mem_1"}),
        cfg,
    )

    if should_exceed:
        assert [c.tool_id for c in executor.calls] == ["send_invoice"]
        assert resumed["plan"].steps[1].status == "failed"
        assert resumed["handoff"] is HandoffReason.TOOL_FAILED
    else:
        assert [c.tool_id for c in executor.calls] == ["send_invoice", "create_case"]
        assert resumed["plan"].is_complete()
        assert resumed["handoff"] is None


@pytest.mark.asyncio
async def test_retriever_error_and_missing_citations_on_knowledge_plan() -> None:
    registry = _registry()
    executor = _RecordingExecutor()

    # Retrieval exception fails active knowledge step and skips Step 2.
    llm_err = ScriptedLLM(
        [
            _plan(
                _step("step_1", None, description="Find refund policy"),
                _step("step_2", "lookup_order", arguments={"order_number": "#1042"}),
            )
        ]
    )
    graph_err = _graph(llm_err, registry, executor, retriever=_FailingRetriever())
    state_err, cfg_err = _state(
        "Look up order #1042", _config(("lookup_order", False)), conversation_id="conv-gap9a"
    )
    res_err, _ = await _stream(graph_err, state_err, cfg_err)

    assert executor.calls == []
    assert res_err["plan"].steps[0].status == "failed"
    assert res_err["plan"].steps[1].status == "pending"
    assert res_err["plan_started_at"] is None
    assert res_err["handoff"] is HandoffReason.LOW_CONFIDENCE

    # Knowledge-only plan missing citations escalates LOW_CONFIDENCE (not task_fallback).
    chunk = RetrievedChunk(
        chunk_id="kb-1",
        source_id="refunds",
        content="Refunds take 5 days.",
        score=0.9,
        metadata={"source_name": "refunds.md"},
    )
    llm_nocite = ScriptedLLM(
        [
            _plan(_step("step_1", None, description="Find refund policy")),
            answer_step("Refunds take 5 days.", citations=[]),
        ]
    )
    graph_nocite = _graph(llm_nocite, registry, executor, retriever=FakeRetriever([chunk]))
    state_nc, cfg_nc = _state("Look up the refund policy", _config(), conversation_id="conv-gap9b")
    res_nc, traces_nc = await _stream(graph_nocite, state_nc, cfg_nc)

    assert res_nc["plan"].is_complete()
    assert res_nc["handoff"] is HandoffReason.LOW_CONFIDENCE
    handoff_evt = next(e for e in traces_nc if e.event_type == "handoff.requested")
    assert handoff_evt.data == {"reason": "low_confidence"}
    assert "verified information" in res_nc["messages"][-1].content.lower()


@pytest.mark.asyncio
async def test_planner_service_direct_validation_matrix(caplog: pytest.LogCaptureFixture) -> None:
    registry = _registry()
    store = FilePromptStore(_PROMPTS)
    cfg = _config(("lookup_order", False), ("get_invoice", False), ("create_case", False))
    req = PlanRequest(
        workspace_id="ws-1",
        agent_id="agent-1",
        user_message="Look up order #1042",
        agent_config=cfg,
        has_retriever=True,
    )

    # 1. finish_reason != "stop"
    class _FinishLLM(ScriptedLLM):
        def __init__(self, finish_reason: str) -> None:
            super().__init__([])
            self._finish_reason = finish_reason

        async def complete(self, req: LLMRequest) -> LLMResponse:
            return LLMResponse(text='{"steps": []}', model="m", finish_reason=self._finish_reason)

    for reason, expected in [
        ("length", "planner_invalid_output"),
        ("tool_calls", "planner_invalid_output"),
        ("error", "planner_error"),
    ]:
        out = await Planner(_FinishLLM(reason), registry, store).plan(req)
        assert out.rejection_reason == expected
        assert out.prompt_version is not None

    # 2. Deprecated catalog tool and unknown tool redaction in logs
    dep_catalog = CatalogSnapshot(
        tools=[
            ToolSpec(tool_id="lookup_order", connector_id="shopify", deprecated=True),
        ]
    )
    dep_reg = ToolRegistry(dep_catalog, load_subagent_specs(_MANIFESTS))
    caplog.clear()
    with caplog.at_level("WARNING"):
        dep_res = await _planner(
            ScriptedLLM([_plan(_step("step_1", "lookup_order"))]), dep_reg
        ).plan(req)
    assert dep_res.rejection_reason == "out_of_effective_set"
    assert "lookup_order" in caplog.text

    caplog.clear()
    with caplog.at_level("WARNING"):
        unk_res = await _planner(
            ScriptedLLM([_plan(_step("step_1", "evil_injected_tool_99"))]), registry
        ).plan(req)
    assert unk_res.rejection_reason == "out_of_effective_set"
    assert "evil_injected_tool_99" not in caplog.text
    assert "tool_id=<unknown> in_catalog=False" in caplog.text

    # 3. Duplicate explicit step_id, Step 3+ invalid depends_on / out-of-set, blank/missing tool_id
    invalid_cases = [
        [_step("dup", "lookup_order"), _step("dup", "get_invoice")],
        [
            _step("step_1", "lookup_order"),
            _step("step_2", "get_invoice"),
            _step("step_1", "create_case"),
        ],
        [
            _step("step_1", "lookup_order"),
            _step("step_2", "get_invoice"),
            _step("step_3", "create_case", depends_on=["step_99"]),
        ],
        [{"step_id": "step_1", "description": "Missing tool_id key"}],
        [_step("step_1", "   ", description="Blank tool_id")],
        [_step("step_1", "lookup_order", description=" \n\t ")],
    ]
    for payload in invalid_cases:
        out = await _planner(ScriptedLLM([_plan(*payload)]), registry).plan(req)
        assert out.rejection_reason == "planner_invalid_output"

    out_set_step3 = await _planner(
        ScriptedLLM(
            [
                _plan(
                    _step("step_1", "lookup_order"),
                    _step("step_2", "get_invoice"),
                    _step("step_3", "refund_order"),
                )
            ]
        ),
        registry,
    ).plan(req)
    assert out_set_step3.rejection_reason == "out_of_effective_set"

    # 4. json_validate_failed retry fallback, whitespace collapse, falsy/NaN args
    class _RetryJsonLLM(ScriptedLLM):
        async def complete(self, req: LLMRequest) -> LLMResponse:
            self.requests.append(req)
            if req.json_mode:
                raise LLMError("json schema failed", code="json_validate_failed")
            return LLMResponse(
                text=json.dumps(
                    {
                        "steps": [
                            {
                                "step_id": "step_1",
                                "description": "Lookup\n  order\t#1042",
                                "tool_id": "lookup_order",
                                "depends_on": [],
                                "arguments": {
                                    "flag": False,
                                    "count": 0,
                                    "note": "",
                                    "dropped_none": None,
                                },
                            },
                            {
                                "step_id": "step_2",
                                "description": "Fetch invoice",
                                "tool_id": "get_invoice",
                                "depends_on": [],
                                "arguments": {"amount": float("nan")},
                            },
                        ]
                    },
                    allow_nan=True,
                ),
                model="retry",
            )

    retry_llm = _RetryJsonLLM([])
    retry_out = await _planner(retry_llm, registry).plan(req)
    assert retry_out.rejection_reason is None
    assert [r.json_mode for r in retry_llm.requests] == [True, False]
    assert retry_out.plan.steps[0].description == "Lookup order #1042"
    assert retry_out.step_arguments == {
        "step_1": {"flag": False, "count": 0, "note": ""},
    }


def _plan_request() -> PlanRequest:
    return PlanRequest(
        workspace_id="ws-1",
        agent_id="agent-1",
        user_message="Look up order #1042",
        agent_config=_config(
            ("lookup_order", False), ("get_invoice", False), ("create_case", False)
        ),
        has_retriever=False,
    )


@pytest.mark.asyncio
async def test_planner_retries_once_after_retryable_llm_error() -> None:
    registry = _registry()
    llm = _RaisingLLM(
        [
            _error_step("transient upstream error", code="provider_error", retryable=True),
            _plan(_step("step_1", "lookup_order", arguments={"order_number": "#1042"})),
        ]
    )

    out = await _planner(llm, registry).plan(_plan_request())

    assert out.rejection_reason is None
    assert out.plan is not None
    assert [step.tool_id for step in out.plan.steps] == ["lookup_order"]
    assert out.step_arguments == {"step_1": {"order_number": "#1042"}}
    assert len(llm.requests) == 2


@pytest.mark.asyncio
async def test_planner_does_not_retry_non_retryable_llm_error() -> None:
    registry = _registry()
    llm = _RaisingLLM(
        [_error_step("permanent provider failure", code="provider_error", retryable=False)]
    )

    out = await _planner(llm, registry).plan(_plan_request())

    assert out.rejection_reason == "planner_error"
    assert len(llm.requests) == 1


@pytest.mark.asyncio
async def test_planner_retries_retryable_llm_error_only_once() -> None:
    registry = _registry()
    llm = _RaisingLLM(
        [
            _error_step("transient error 1", code="provider_error", retryable=True),
            _error_step("transient error 2", code="provider_error", retryable=True),
        ]
    )

    out = await _planner(llm, registry).plan(_plan_request())

    assert out.rejection_reason == "planner_error"
    assert len(llm.requests) == 2


@pytest.mark.asyncio
async def test_planner_transient_retry_reuses_downgraded_json_mode() -> None:
    registry = _registry()
    llm = _RaisingLLM(
        [
            _error_step("json schema rejected", code="json_validate_failed", retryable=False),
            _error_step("transient error", code="provider_error", retryable=True),
            _plan(_step("step_1", "lookup_order", arguments={"order_number": "#1042"})),
        ]
    )

    out = await _planner(llm, registry).plan(_plan_request())

    assert out.rejection_reason is None
    assert out.plan is not None
    assert [step.tool_id for step in out.plan.steps] == ["lookup_order"]
    assert [req.json_mode for req in llm.requests] == [True, False, False]


@pytest.mark.asyncio
async def test_connector_not_connected_arabic_reply_and_workspace_isolation() -> None:
    registry = _registry()

    # connector_not_connected handoff
    exec_cnc = _RecordingExecutor(fail_tools={"lookup_order"}, fail_code="connector_not_connected")
    llm_cnc = ScriptedLLM(
        [_plan(_step("step_1", "lookup_order", arguments={"order_number": "#1042"}))]
    )
    state_cnc, cfg_cnc = _state(
        "Look up order #1042", _config(("lookup_order", False)), conversation_id="conv-cnc"
    )
    res_cnc, traces_cnc = await _stream(
        _graph(llm_cnc, registry, exec_cnc),
        state_cnc,
        cfg_cnc,
    )
    assert res_cnc["plan"].steps[0].status == "failed"
    assert res_cnc["handoff"] is HandoffReason.CONNECTOR_NOT_CONNECTED
    assert next(e for e in traces_cnc if e.event_type == "handoff.requested").data == {
        "reason": "connector_not_connected"
    }

    # Arabic tool_failed localized reply
    exec_ar = _RecordingExecutor(fail_tools={"send_invoice"})
    llm_ar = ScriptedLLM(
        [_plan(_step("step_1", "send_invoice", arguments=_SEND_INVOICE_ARGS))]
    )
    res_ar, _ = await _stream(
        _graph(llm_ar, registry, exec_ar),
        *_state("أرسل لي الفاتورة", _config(("send_invoice", False)), conversation_id="conv-ar"),
    )
    assert res_ar["handoff"] is HandoffReason.TOOL_FAILED
    assert "تعذر إتمام هذا الإجراء" in res_ar["messages"][-1].content

    # Cross-workspace isolation sharing the same conversation_id and checkpointer
    saver = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES))
    exec_iso = _RecordingExecutor()
    llm_iso = ScriptedLLM(
        [
            _plan(_step("step_1", "send_invoice", arguments=_SEND_INVOICE_ARGS)),
            _plan(_step("step_1", "lookup_order", arguments={"order_number": "#1042"})),
            answer_step("Workspace B order #1042 shipped."),
            answer_step("Workspace A invoice sent."),
        ]
    )
    graph_iso = _graph(llm_iso, registry, exec_iso, checkpointer=saver)
    state_a, cfg_a = _state(
        "Send invoice INV-2210 now",
        _config(("send_invoice", True)),
        conversation_id="shared-conv",
        workspace_id="ws-a",
    )
    state_b, cfg_b = _state(
        "Look up order #1042",
        _config(("lookup_order", False)),
        conversation_id="shared-conv",
        workspace_id="ws-b",
    )

    paused_a, _ = await _stream(graph_iso, state_a, cfg_a)
    assert "__interrupt__" in paused_a
    res_b, _ = await _stream(graph_iso, state_b, cfg_b)
    assert res_b["workspace_id"] == "ws-b"
    assert res_b["plan"].steps[0].tool_id == "lookup_order"
    assert res_b["plan"].is_complete()

    res_a, _ = await _stream(
        graph_iso,
        Command(resume={"decision": "approved", "approver_id": "mem_1"}),
        cfg_a,
    )
    assert res_a["workspace_id"] == "ws-a"
    assert res_a["plan"].steps[0].tool_id == "send_invoice"
    assert res_a["plan"].is_complete()


@pytest.mark.asyncio
async def test_initial_dispatch_denial_hides_plan_created_and_complete_checks_done() -> None:
    # Plan.is_complete() requires every step to have status="done"
    incomplete = Plan(
        steps=[PlanStep(step_id="step_1", description="Pending", tool_id=None, status="pending")],
        cursor=1,
    )
    assert incomplete.is_complete() is False

    # Initial-entry _dispatch_step out_of_effective_set denial must not emit plan.created
    registry = _registry()

    class _RevokingRegistryProxy:
        def __init__(self, inner: ToolRegistry) -> None:
            self._inner = inner
            self._calls = 0

        def effective_for(self, agent_ref: AgentRef, cfg: AgentConfig) -> set[str]:
            self._calls += 1
            if self._calls >= 3:
                return set()
            return self._inner.effective_for(agent_ref, cfg)

        def get(self, tool_id: str) -> ToolSpec | None:
            return self._inner.get(tool_id)

        def validate_args(self, call: Any) -> list[str]:
            return self._inner.validate_args(call)

    class _StubPlanner:
        async def plan(self, request: PlanRequest) -> Any:
            from felops.domain.plan import PlanResult

            return PlanResult(
                plan=Plan(
                    steps=[
                        PlanStep(
                            step_id="step_1",
                            description="Lookup order",
                            tool_id="lookup_order",
                        )
                    ]
                )
            )

    node = make_planner_node(_StubPlanner(), _RevokingRegistryProxy(registry))  # type: ignore[arg-type]
    state, _ = _state(
        "Look up order #1042", _config(("lookup_order", False)), conversation_id="conv-disp-deny"
    )
    update = await node(state)

    assert "execution_trace" not in update
    assert update["plan"] is None
    assert update["policy_decision"] == Decision(
        decision=PolicyDecision.DENY, reason="out_of_effective_set"
    )

"""Task 2.6: retrieval.completed and tool.* reach the bus with a complete envelope."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph

from felops.adapters.prompts.file_store import FilePromptStore
from felops.app.container import init_container
from felops.app.settings import Settings
from felops.domain.agent import DEFAULT_SUB_AGENT_ID, AgentToolConfig
from felops.domain.events import EventEnvelope, EventType
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.state import AgentConfig, AgentInstructions, AgentState, TraceEvent
from felops.domain.tools import (
    CatalogSnapshot,
    ExecutionScope,
    ToolCall,
    ToolError,
    ToolResult,
)
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import build_graph
from felops.orchestrator.nodes.executor import make_executor_node
from felops.orchestrator.stream_events import emit_to_stream
from felops.services.event_bus import EventBus
from felops.services.executor import Executor, ExecutorOptions
from felops.services.message_service import MessageService, SubmitMessageCommand
from felops.services.policy import PolicyEngine
from felops.services.tool_registry import ToolRegistry, load_subagent_specs
from tests.fakes.retriever import FakeRetriever
from tests.fakes.scripted_llm import ScriptedLLM, answer_step, raw_step, tool_step

_ROOT = Path(__file__).resolve().parents[3]
_ENVELOPE_FIELDS = {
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
_TOOL_STARTED_KEYS = {
    "call_id",
    "tool_id",
    "tool_version",
    "action",
    "integration",
    "params_summary",
}
_TOOL_COMPLETED_KEYS = {"call_id", "status", "result_summary", "initiated_by"}
_RETRIEVAL_COMPLETED_KEYS = {"sources", "chunk_count"}


class _Connector:
    def __init__(self, result: ToolResult | None = None) -> None:
        self._result = result or ToolResult(
            status="succeeded",
            data={"order_number": "#1042", "status": "shipped", "tracking_number": "TRK8812"},
            error=None,
        )

    async def call(self, request: Any, ctx: WorkspaceContext) -> ToolResult:
        return self._result


def _registry() -> ToolRegistry:
    catalog = CatalogSnapshot.model_validate(
        json.loads((_ROOT / "fixtures/catalog/catalog.json").read_text(encoding="utf-8"))
    )
    return ToolRegistry(catalog, load_subagent_specs(_ROOT / "config/subagents"))


def _executor(connector: Any = None, *, emit: Any = emit_to_stream) -> Executor:
    return Executor(_registry(), connector or _Connector(), ExecutorOptions(emit=emit))


def _tool_graph(connector: Any = None) -> Any:
    executor = _executor(connector)

    async def tool_node(state: AgentState) -> dict[str, Any]:
        call = ToolCall(tool_id="lookup_order", arguments={"order_number": "#1042"}, idem_key="k1")
        scope = ExecutionScope(agent_id=state.agent_id, conversation_id=state.conversation_id)
        await executor.execute(call, WorkspaceContext(workspace_id=state.workspace_id), scope)
        return {}

    builder = StateGraph(AgentState)
    builder.add_node("tool_node", tool_node)
    builder.add_edge(START, "tool_node")
    builder.add_edge("tool_node", END)
    return builder.compile()


def _command(
    channel: str = "widget",
    content: str = "Where is my order?",
    *,
    workspace_id: str = "ws-1",
    conversation_id: str = "conv-1",
    idempotency_key: str | None = None,
    with_tools: bool = False,
) -> SubmitMessageCommand:
    tools = [AgentToolConfig(tool_id="lookup_order", requires_approval=False)] if with_tools else []
    return SubmitMessageCommand(
        workspace=WorkspaceContext(workspace_id=workspace_id),
        conversation_id=conversation_id,
        idempotency_key=idempotency_key or f"key-{workspace_id}-{conversation_id}-{channel}",
        agent_id="agent-1",
        channel=channel,
        content=content,
        locale="en",
        sender=None,
        agent_config=AgentConfig(
            name="CX",
            instructions=AgentInstructions(role="Help."),
            tools=tools,
        ),
    )


def _shipping_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c1",
        source_id="shipping",
        content="Delivery takes 3 days.",
        score=0.9,
        metadata={"source_name": "Shipping policy"},
    )


async def _run(
    graph: Any,
    command: SubmitMessageCommand,
    last: EventType,
    *,
    service: MessageService | None = None,
    after_seq: int = 0,
) -> tuple[Any, list[EventEnvelope]]:
    """Submit one message and collect the bus events up to the first ``last`` event."""
    if service is None:
        bus = EventBus()
        service = MessageService(graph, event_bus=bus)
    else:
        bus = service.event_bus
    events: list[EventEnvelope] = []

    async def collect() -> None:
        async for event in bus.subscribe(
            command.workspace.workspace_id,
            command.conversation_id,
            after_seq=after_seq,
        ):
            if event is not None:
                events.append(event)
                if event.type is last:
                    return

    collector = asyncio.create_task(collect())
    await asyncio.sleep(0)  # let the subscriber attach before the job publishes
    job = await service.submit_message(command)
    await asyncio.wait_for(collector, timeout=5)
    await asyncio.gather(*service._tasks)
    return job, events


def _assert_complete(
    events: list[EventEnvelope], job: Any, *, expected_seqs: list[int] | None = None
) -> None:
    seqs = expected_seqs if expected_seqs is not None else list(range(1, len(events) + 1))
    assert [e.seq for e in events] == seqs
    for event in events:
        assert set(event.model_dump()) == _ENVELOPE_FIELDS
        assert event.workspace_id == job.workspace_id
        assert event.agent_id == job.agent_id
        assert event.sub_agent_id == DEFAULT_SUB_AGENT_ID
        assert event.conversation_id == job.conversation_id
        assert event.job_id == job.job_id


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["widget", "whatsapp"])
async def test_tool_events_carry_complete_envelope_and_contract_keys(channel: str) -> None:
    job, events = await _run(_tool_graph(), _command(channel), EventType.TOOL_COMPLETED)
    assert [e.type for e in events] == [EventType.TOOL_STARTED, EventType.TOOL_COMPLETED]
    _assert_complete(events, job)
    assert set(events[0].data) == _TOOL_STARTED_KEYS
    assert set(events[1].data) == _TOOL_COMPLETED_KEYS
    assert events[0].data["call_id"] == events[1].data["call_id"]


@pytest.mark.asyncio
async def test_retrieval_completed_carries_complete_envelope_and_contract_keys() -> None:
    graph = build_graph(retriever=FakeRetriever([_shipping_chunk()]))
    command = _command(content="How long is delivery?")
    job, events = await _run(graph, command, EventType.JOB_COMPLETED)
    retrieval = [e for e in events if e.type is EventType.RETRIEVAL_COMPLETED]
    assert len(retrieval) == 1
    _assert_complete(events, job)
    assert set(retrieval[0].data) == _RETRIEVAL_COMPLETED_KEYS
    assert retrieval[0].data["chunk_count"] == 1


@pytest.mark.asyncio
async def test_tool_started_reaches_bus_before_connector_call_finishes() -> None:
    started_in_connector = asyncio.Event()
    release_connector = asyncio.Event()

    class _GatedConnector:
        async def call(self, request: Any, ctx: WorkspaceContext) -> ToolResult:
            started_in_connector.set()
            await release_connector.wait()
            return ToolResult(status="succeeded", data={"order_number": "#1042"}, error=None)

    bus = EventBus()
    service = MessageService(_tool_graph(_GatedConnector()), event_bus=bus)
    sub = bus.subscribe("ws-1", "conv-1")
    job_task = asyncio.create_task(service.submit_message(_command()))

    try:
        first_event = await asyncio.wait_for(anext(sub), timeout=3)
        assert first_event is not None
        assert first_event.type is EventType.TOOL_STARTED
        assert started_in_connector.is_set()
        assert not release_connector.is_set()

        release_connector.set()
        second_event = await asyncio.wait_for(anext(sub), timeout=3)
        assert second_event is not None
        assert second_event.type is EventType.TOOL_COMPLETED
        assert second_event.seq == 2
        assert second_event.data["call_id"] == first_event.data["call_id"]
    finally:
        release_connector.set()
        await sub.aclose()
        await job_task
        await asyncio.gather(*service._tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["widget", "whatsapp"])
async def test_graph_v2_and_message_service_emit_once_with_complete_envelopes(
    channel: str,
) -> None:
    registry = _registry()
    llm = ScriptedLLM(
        [
            tool_step("lookup_order", {"order_number": "#1042"}, call_id="call-v2"),
            answer_step("Your order #1042 shipped (TRK8812).", confidence=0.96),
        ]
    )
    graph = build_graph(
        llm=llm,
        prompt_store=FilePromptStore(_ROOT / "prompts"),
        retriever=FakeRetriever([_shipping_chunk()]),
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=Executor(registry, _Connector()),
    )
    command = _command(channel, "How can I track my order #1042?", with_tools=True)
    job, events = await _run(graph, command, EventType.JOB_COMPLETED)

    types = [e.type for e in events]
    _assert_complete(events, job)
    for single_type in (
        EventType.RETRIEVAL_COMPLETED,
        EventType.TOOL_STARTED,
        EventType.TOOL_COMPLETED,
        EventType.MESSAGE_FINAL,
        EventType.JOB_COMPLETED,
    ):
        assert types.count(single_type) == 1

    if channel == "whatsapp":
        assert EventType.MESSAGE_DELTA not in types
    else:
        assert EventType.MESSAGE_DELTA in types
        assert types.index(EventType.TOOL_COMPLETED) < types.index(EventType.MESSAGE_DELTA)

    retrieval = next(e for e in events if e.type is EventType.RETRIEVAL_COMPLETED)
    started = next(e for e in events if e.type is EventType.TOOL_STARTED)
    completed = next(e for e in events if e.type is EventType.TOOL_COMPLETED)
    assert set(retrieval.data) == _RETRIEVAL_COMPLETED_KEYS
    assert set(started.data) == _TOOL_STARTED_KEYS
    assert set(completed.data) == _TOOL_COMPLETED_KEYS
    assert started.data["call_id"] == completed.data["call_id"] == "call-v2"


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["widget", "whatsapp"])
async def test_rag_only_emits_retrieval_completed_with_channel_delta_rules(channel: str) -> None:
    graph = build_graph(retriever=FakeRetriever([_shipping_chunk()]))
    job, events = await _run(
        graph,
        _command(channel, "How long is delivery?"),
        EventType.JOB_COMPLETED,
    )
    types = [e.type for e in events]
    _assert_complete(events, job)
    assert types.count(EventType.RETRIEVAL_COMPLETED) == 1
    assert types.count(EventType.MESSAGE_FINAL) == 1
    assert types.count(EventType.JOB_COMPLETED) == 1
    if channel == "whatsapp":
        assert EventType.MESSAGE_DELTA not in types
    else:
        assert EventType.MESSAGE_DELTA in types


@pytest.mark.asyncio
async def test_init_container_wired_graph_emits_tool_events_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in list(os.environ):
        if key.startswith(
            ("LLM__", "EMBEDDING__", "VECTOR__", "BACKEND__", "AUTH__", "TOOLS__", "DATABASE__")
        ):
            monkeypatch.delenv(key, raising=False)

    llm = ScriptedLLM(
        [
            raw_step(
                json.dumps(
                    {
                        "steps": [
                            {
                                "step_id": "step_1",
                                "description": "Look up order #1042",
                                "tool_id": "lookup_order",
                                "depends_on": [],
                                "arguments": {"order_number": "#1042"},
                            }
                        ]
                    }
                )
            ),
            answer_step("Order #1042 has shipped (TRK8812).", confidence=0.95),
        ]
    )
    container = init_container(
        Settings(_env_file=None, router={"enabled": False}),
        connector=_Connector(),
        llm=llm,
        retriever=FakeRetriever([_shipping_chunk()]),
    )
    command = _command("widget", "Where is my order #1042?", with_tools=True)
    job, events = await _run(
        container.graph,
        command,
        EventType.JOB_COMPLETED,
        service=container.message_service,
    )
    types = [e.type for e in events]
    assert types.count(EventType.PLAN_CREATED) == 1
    assert types.count(EventType.TOOL_STARTED) == 1
    assert types.count(EventType.TOOL_COMPLETED) == 1
    _assert_complete(events, job)


@pytest.mark.asyncio
async def test_failed_tool_execution_emits_complete_tool_and_handoff_envelopes() -> None:
    registry = _registry()
    failed_connector = _Connector(
        ToolResult(
            status="failed",
            data=None,
            error=ToolError(code="provider_error", message="Shopify 500", retryable=False),
        )
    )
    llm = ScriptedLLM([tool_step("lookup_order", {"order_number": "#1042"}, call_id="call-fail")])
    graph = build_graph(
        llm=llm,
        prompt_store=FilePromptStore(_ROOT / "prompts"),
        retriever=FakeRetriever([_shipping_chunk()]),
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=Executor(registry, failed_connector),
    )
    job, events = await _run(
        graph,
        _command("widget", "Where is my order #1042?", with_tools=True),
        EventType.JOB_COMPLETED,
    )
    types = [e.type for e in events]
    _assert_complete(events, job)
    assert types.count(EventType.TOOL_STARTED) == 1
    assert types.count(EventType.TOOL_COMPLETED) == 1
    assert types.count(EventType.HANDOFF_REQUESTED) == 1
    completed = next(e for e in events if e.type is EventType.TOOL_COMPLETED)
    assert set(completed.data) == _TOOL_COMPLETED_KEYS
    assert completed.data["status"] == "failed"
    assert completed.data["result_summary"] == "Shopify 500"
    assert completed.data["initiated_by"] == "auto"
    handoff = next(e for e in events if e.type is EventType.HANDOFF_REQUESTED)
    assert handoff.data == {"reason": "tool_failed"}


@pytest.mark.asyncio
async def test_crash_after_tool_started_emits_synthetic_failed_completed_envelope() -> None:
    class _CrashAfterStartExecutor:
        async def execute(self, call: Any, ctx: Any, scope: Any, *, emit: Any = None) -> Any:
            if emit is not None:
                emit(
                    EventType.TOOL_STARTED,
                    {
                        "call_id": call.call_id,
                        "tool_id": call.tool_id,
                        "tool_version": "1.0.0",
                        "action": call.tool_id,
                        "integration": "shopify",
                        "params_summary": "order_number=#1042",
                    },
                )
            raise RuntimeError("boom")

    def seed_node(state: AgentState) -> dict[str, Any]:
        from felops.domain.policy import Decision, PolicyDecision

        return {
            "selected_tool_call": ToolCall(
                call_id="call-crash",
                tool_id="lookup_order",
                arguments={"order_number": "#1042"},
                idem_key="idem-crash",
            ),
            "policy_decision": Decision(decision=PolicyDecision.ALLOW, reason="ok"),
        }

    builder = StateGraph(AgentState)
    builder.add_node("seed", seed_node)
    builder.add_node("executor", make_executor_node(_CrashAfterStartExecutor()))  # type: ignore[arg-type]
    builder.add_edge(START, "seed")
    builder.add_edge("seed", "executor")
    builder.add_edge("executor", END)

    job, events = await _run(builder.compile(), _command("whatsapp"), EventType.TOOL_COMPLETED)
    assert [e.type for e in events] == [EventType.TOOL_STARTED, EventType.TOOL_COMPLETED]
    _assert_complete(events, job)
    assert set(events[0].data) == _TOOL_STARTED_KEYS
    assert set(events[1].data) == _TOOL_COMPLETED_KEYS
    assert events[1].data["status"] == "failed"
    assert events[1].data["call_id"] == "call-crash"


@pytest.mark.asyncio
async def test_multi_turn_monotonic_seq_replay_and_workspace_isolation() -> None:
    registry = _registry()
    llm = ScriptedLLM(
        [
            tool_step("lookup_order", {"order_number": "#1042"}, call_id="c-t1"),
            answer_step("Order #1042 shipped.", confidence=0.95),
            tool_step("lookup_order", {"order_number": "#1042"}, call_id="c-t2"),
            answer_step("Still shipped.", confidence=0.95),
            tool_step("lookup_order", {"order_number": "#1042"}, call_id="c-ws2"),
            answer_step("Workspace 2 shipped.", confidence=0.95),
        ]
    )
    graph = build_graph(
        llm=llm,
        prompt_store=FilePromptStore(_ROOT / "prompts"),
        retriever=FakeRetriever([_shipping_chunk()]),
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=Executor(registry, _Connector()),
    )
    bus = EventBus()
    service = MessageService(graph, event_bus=bus)

    job1, events1 = await _run(
        graph,
        _command(
            "widget",
            "How can I track my order #1042?",
            workspace_id="ws-1",
            conversation_id="conv-shared",
            idempotency_key="k-1",
            with_tools=True,
        ),
        EventType.JOB_COMPLETED,
        service=service,
    )
    job2, events2 = await _run(
        graph,
        _command(
            "widget",
            "How can I track my order #1042 again?",
            workspace_id="ws-1",
            conversation_id="conv-shared",
            idempotency_key="k-2",
            with_tools=True,
        ),
        EventType.JOB_COMPLETED,
        service=service,
        after_seq=events1[-1].seq,
    )

    _assert_complete(events1, job1)
    _assert_complete(
        events2,
        job2,
        expected_seqs=list(range(events1[-1].seq + 1, events1[-1].seq + 1 + len(events2))),
    )
    assert job1.job_id != job2.job_id

    # Last-Event-ID replay from end of turn 1 replays turn 2 durable events (no message.delta).
    replayed: list[EventEnvelope] = []
    sub = bus.subscribe("ws-1", "conv-shared", after_seq=events1[-1].seq)
    try:
        while len(replayed) < 5:
            ev = await asyncio.wait_for(anext(sub), timeout=2)
            if ev is not None:
                replayed.append(ev)
    finally:
        await sub.aclose()
    assert [e.type for e in replayed] == [
        EventType.RETRIEVAL_COMPLETED,
        EventType.TOOL_STARTED,
        EventType.TOOL_COMPLETED,
        EventType.MESSAGE_FINAL,
        EventType.JOB_COMPLETED,
    ]
    assert all(e.job_id == job2.job_id and e.workspace_id == "ws-1" for e in replayed)

    # Second workspace with the same conversation_id sees zero events from ws-1.
    ws2_job, ws2_events = await _run(
        graph,
        _command(
            "whatsapp",
            "How can I track my order #1042?",
            workspace_id="ws-2",
            conversation_id="conv-shared",
            idempotency_key="k-ws2",
            with_tools=True,
        ),
        EventType.JOB_COMPLETED,
        service=service,
    )
    _assert_complete(ws2_events, ws2_job)
    assert all(e.workspace_id == "ws-2" for e in ws2_events)


@pytest.mark.parametrize("forbidden", [EventType.MESSAGE_FINAL, EventType.MESSAGE_DELTA])
def test_emit_to_stream_forbids_message_events(forbidden: EventType) -> None:
    with pytest.raises(ValueError, match="forbids"):
        emit_to_stream(forbidden, {"text": "blocked"})


def test_emit_to_stream_noops_outside_graph_context() -> None:
    assert emit_to_stream(EventType.TOOL_STARTED, {"call_id": "c-outside"}) is None


@pytest.mark.asyncio
async def test_emit_to_stream_shallow_copies_data() -> None:
    payload = {"call_id": "c-copy"}

    def node(_state: AgentState) -> dict[str, Any]:
        emit_to_stream(EventType.TOOL_STARTED, payload)
        payload["call_id"] = "mutated"
        return {}

    builder = StateGraph(AgentState)
    builder.add_node("node", node)
    builder.add_edge(START, "node")
    builder.add_edge("node", END)
    graph = builder.compile()

    emitted: list[TraceEvent] = []
    async for mode, chunk in graph.astream(
        AgentState(workspace_id="ws-1", agent_id="agent-1"),
        stream_mode=["custom"],
    ):
        if mode == "custom" and isinstance(chunk, TraceEvent):
            emitted.append(chunk)
    assert len(emitted) == 1
    assert emitted[0].data["call_id"] == "c-copy"


@pytest.mark.asyncio
async def test_custom_trace_event_whatsapp_delta_suppressed_and_final_sets_job_completed() -> None:
    async def custom_stream(*_args: Any, **_kwargs: Any) -> Any:
        yield (
            "custom",
            TraceEvent(event_type=EventType.MESSAGE_DELTA.value, data={"text": "suppressed"}),
        )
        yield (
            "custom",
            TraceEvent(
                event_type=EventType.MESSAGE_FINAL.value,
                data={"message_id": "m1", "text": "Done", "citations": []},
            ),
        )

    class _FakeGraph:
        astream = staticmethod(custom_stream)

    job, events = await _run(
        _FakeGraph(),
        _command("whatsapp", "Hello"),
        EventType.JOB_COMPLETED,
    )
    assert [e.type for e in events] == [EventType.MESSAGE_FINAL, EventType.JOB_COMPLETED]
    _assert_complete(events, job)

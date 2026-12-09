"""Task 2.6: retrieval.completed and tool.* reach the bus with a complete envelope."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph

from felops.domain.agent import DEFAULT_SUB_AGENT_ID
from felops.domain.events import EventEnvelope, EventType
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.state import AgentConfig, AgentInstructions, AgentState
from felops.domain.tools import CatalogSnapshot, ExecutionScope, ToolCall, ToolResult
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import build_graph
from felops.orchestrator.stream_events import emit_to_stream
from felops.services.event_bus import EventBus
from felops.services.executor import Executor, ExecutorOptions
from felops.services.message_service import MessageService, SubmitMessageCommand
from felops.services.tool_registry import ToolRegistry, load_subagent_specs
from tests.fakes.retriever import FakeRetriever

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


class _Connector:
    async def call(self, request: Any, ctx: WorkspaceContext) -> ToolResult:
        return ToolResult(status="succeeded", data={"order_number": "#1042"}, error=None)


def _executor() -> Executor:
    catalog = CatalogSnapshot.model_validate(
        json.loads((_ROOT / "fixtures/catalog/catalog.json").read_text(encoding="utf-8"))
    )
    registry = ToolRegistry(catalog, load_subagent_specs(_ROOT / "config/subagents"))
    return Executor(registry, _Connector(), ExecutorOptions(emit=emit_to_stream))


def _tool_graph() -> Any:
    executor = _executor()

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


def _command(channel: str = "widget", content: str = "Where is my order?") -> SubmitMessageCommand:
    return SubmitMessageCommand(
        workspace=WorkspaceContext(workspace_id="ws-1"),
        conversation_id="conv-1",
        idempotency_key=f"key-{channel}",
        agent_id="agent-1",
        channel=channel,
        content=content,
        locale="en",
        sender=None,
        agent_config=AgentConfig(name="CX", instructions=AgentInstructions(role="Help.")),
    )


async def _run(
    graph: Any, command: SubmitMessageCommand, last: EventType
) -> tuple[Any, list[EventEnvelope]]:
    """Submit one message and collect the bus events up to the first ``last`` event."""
    bus = EventBus()
    service = MessageService(graph, event_bus=bus)
    events: list[EventEnvelope] = []

    async def collect() -> None:
        async for event in bus.subscribe("ws-1", "conv-1"):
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


def _assert_complete(events: list[EventEnvelope], job: Any) -> None:
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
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
    assert set(events[1].data) == {"call_id", "status", "result_summary", "initiated_by"}
    assert events[0].data["call_id"] == events[1].data["call_id"]


@pytest.mark.asyncio
async def test_retrieval_completed_carries_complete_envelope_and_contract_keys() -> None:
    chunk = RetrievedChunk(
        chunk_id="c1",
        source_id="shipping",
        content="Delivery takes 3 days.",
        score=0.9,
        metadata={"source_name": "Shipping policy"},
    )
    graph = build_graph(retriever=FakeRetriever([chunk]))
    command = _command(content="How long is delivery?")
    job, events = await _run(graph, command, EventType.JOB_COMPLETED)
    retrieval = [e for e in events if e.type is EventType.RETRIEVAL_COMPLETED]
    assert len(retrieval) == 1
    _assert_complete(events, job)
    assert set(retrieval[0].data) == {"sources", "chunk_count"}
    assert retrieval[0].data["chunk_count"] == 1

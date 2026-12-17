"""Ledger idempotency across approval pause, resume, and exact-call replay (Task 3.6)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from felops.adapters.prompts.file_store import FilePromptStore
from felops.domain.agent import AgentConfig, AgentInstructions, AgentToolConfig
from felops.domain.events import EventType
from felops.domain.job import JobStatus
from felops.domain.policy import Decision, PolicyDecision
from felops.domain.state import TraceEvent
from felops.domain.tools import (
    CatalogSnapshot,
    ExecutionScope,
    ToolCall,
    ToolCallRequest,
    ToolResult,
)
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import build_graph, make_thread_config
from felops.services.event_bus import EventBus
from felops.services.executor import Executor, ExecutorOptions
from felops.services.ledger import InMemoryLedger
from felops.services.message_service import (
    MessageService,
    ResumeApprovalCommand,
    SubmitMessageCommand,
)
from felops.services.policy import PolicyEngine
from felops.services.tool_registry import ToolRegistry, load_subagent_specs
from tests.fakes.jobs import InMemoryJobRepository
from tests.fakes.scripted_llm import ScriptedLLM, answer_step, tool_step

_ROOT = Path(__file__).resolve().parents[3]
_CATALOG = _ROOT / "fixtures" / "catalog" / "catalog.json"
_MANIFESTS = _ROOT / "config" / "subagents"
_PROMPTS = _ROOT / "prompts"
_REFUND_ARGS: dict[str, Any] = {
    "order_number": "#1042",
    "amount": 120.0,
    "reason": "damaged_on_arrival",
}
_EXPECTED_DATA: dict[str, Any] = {
    "refund_id": "RFD-3081",
    "order_number": "#1042",
    "amount": 120.0,
    "status": "completed",
    "currency": "AED",
}


class _RecordingConnector:
    def __init__(self) -> None:
        self.calls: list[tuple[ToolCallRequest, WorkspaceContext]] = []

    async def call(self, request: ToolCallRequest, ctx: WorkspaceContext) -> ToolResult:
        self.calls.append((request, ctx))
        return ToolResult(status="succeeded", data=dict(_EXPECTED_DATA), error=None)


class _RecordingExecutor:
    """Delegates to the real Executor while recording calls, scopes, and outcomes."""

    def __init__(self, inner: Executor) -> None:
        self._inner = inner
        self.calls: list[ToolCall] = []
        self.scopes: list[ExecutionScope] = []
        self.outcomes: list[Any] = []

    async def execute(
        self,
        call: ToolCall,
        ctx: WorkspaceContext,
        scope: ExecutionScope,
        *,
        emit: Any = None,
    ) -> Any:
        self.calls.append(call)
        self.scopes.append(scope)
        outcome = await self._inner.execute(call, ctx, scope, emit=emit)
        self.outcomes.append(outcome)
        return outcome


def _registry() -> ToolRegistry:
    payload = json.loads(_CATALOG.read_text(encoding="utf-8"))
    return ToolRegistry(
        CatalogSnapshot.model_validate(payload),
        load_subagent_specs(_MANIFESTS),
    )


def _agent_config() -> AgentConfig:
    return AgentConfig(
        name="Dar Nour Support",
        instructions=AgentInstructions(role="Help customers with orders."),
        tools=[AgentToolConfig(tool_id="refund_order", requires_approval=True)],
    )


async def _drain(service: MessageService) -> None:
    if service._tasks:
        await asyncio.gather(*list(service._tasks), return_exceptions=True)


def _events(service: MessageService) -> list[Any]:
    return list(service.event_bus._history.get(("ws-1", "conv-1"), ()))


@pytest.mark.asyncio
async def test_approval_resume_stores_once_and_exact_call_replay_is_deduplicated() -> None:
    llm = ScriptedLLM(
        [
            tool_step("refund_order", _REFUND_ARGS, call_id="call-refund-1"),
            answer_step("Refund RFD-3081 for order #1042 is completed."),
            answer_step("Refund RFD-3081 for order #1042 is completed."),
        ]
    )
    reg = _registry()
    connector = _RecordingConnector()
    ledger = InMemoryLedger()
    inner_executor = Executor(
        reg,
        connector,  # type: ignore[arg-type]
        ExecutorOptions(ledger=ledger),
    )
    recording_executor = _RecordingExecutor(inner_executor)
    graph = build_graph(
        checkpointer=InMemorySaver(),
        llm=llm,
        prompt_store=FilePromptStore(_PROMPTS),
        tool_registry=reg,
        policy_evaluator=PolicyEngine(reg),
        tool_executor=recording_executor,  # type: ignore[arg-type]
    )
    jobs = InMemoryJobRepository()
    service = MessageService(
        graph,
        event_bus=EventBus(),
        tool_registry=reg,
        jobs=jobs,
    )
    agent_config = _agent_config()
    ctx = WorkspaceContext(workspace_id="ws-1")
    cfg = make_thread_config("ws-1", "conv-1")

    # 1. Initial turn pauses at approval_gate before any side effect.
    paused_job = await service.submit_message(
        SubmitMessageCommand(
            workspace=ctx,
            conversation_id="conv-1",
            idempotency_key="idem-msg-1",
            agent_id="agent-1",
            channel="widget",
            content="Please refund order #1042 for AED 120.",
            locale="en",
            sender=None,
            agent_config=agent_config,
        )
    )
    await _drain(service)

    assert paused_job.status is JobStatus.WAITING_APPROVAL
    assert paused_job.approval_id is not None
    assert connector.calls == []
    assert recording_executor.outcomes == []
    initial_events = _events(service)
    assert [event for event in initial_events if event.type is EventType.APPROVAL_REQUIRED]
    assert not [event for event in initial_events if event.type is EventType.TOOL_STARTED]
    assert not [event for event in initial_events if event.type is EventType.TOOL_COMPLETED]
    snapshot = await graph.aget_state(cfg)
    paused_call = snapshot.values["selected_tool_call"]
    assert isinstance(paused_call, ToolCall)
    original_idem = paused_call.idem_key
    assert original_idem.startswith("sha256:")

    # 2. Approved resume executes once, stores the result, and emits tool events.
    resume_job = await service.resume_approval(
        ResumeApprovalCommand(
            workspace=ctx,
            approval_id=paused_job.approval_id,
            decision="approved",
            approver_id="mem_77",
            agent_config=agent_config,
            note="ok",
        )
    )
    await _drain(service)

    stored_paused = await jobs.get(ctx, paused_job.job_id)
    stored_resume = await jobs.get(ctx, resume_job.job_id)
    assert stored_paused is not None and stored_paused.status is JobStatus.DONE
    assert stored_resume is not None and stored_resume.status is JobStatus.DONE
    assert len(connector.calls) == 1
    assert connector.calls[0][0].idem_key == original_idem
    expected_result = ToolResult(
        status="succeeded", data=dict(_EXPECTED_DATA), error=None
    )
    assert await ledger.get("ws-1", original_idem) == expected_result
    assert len(recording_executor.outcomes) == 1
    executed_outcome = recording_executor.outcomes[0]
    assert executed_outcome.attempts == 1
    assert executed_outcome.deduplicated is False
    assert executed_outcome.result == expected_result
    assert recording_executor.scopes[0].initiated_by == "mem_77"

    after_resume = _events(service)
    started = [event for event in after_resume if event.type is EventType.TOOL_STARTED]
    completed = [event for event in after_resume if event.type is EventType.TOOL_COMPLETED]
    assert len(started) == 1
    assert len(completed) == 1
    assert completed[0].data["initiated_by"] == "mem_77"
    assert completed[0].data["status"] == "succeeded"
    assert [event for event in after_resume if event.type is EventType.MESSAGE_FINAL]

    # 3. Replay the exact checkpointed ToolCall (same idem_key) through the graph.
    final_state = await graph.aget_state(cfg)
    executed_call = final_state.values["tool_calls"][-1]
    assert executed_call.idem_key == original_idem
    replay_call = executed_call.model_copy(update={"outcome": None}, deep=True)
    await graph.aupdate_state(
        cfg,
        {
            "selected_tool_call": replay_call,
            "policy_decision": Decision(decision=PolicyDecision.ALLOW, reason="replay"),
            "handoff": None,
            "approved_by": "mem_77",
            "active_approval_id": None,
        },
        as_node="approval_gate",
    )
    replay_traces: list[TraceEvent] = []
    async for mode, payload in graph.astream(
        None, config=cfg, stream_mode=["updates", "custom"]
    ):
        if mode == "custom" and isinstance(payload, TraceEvent):
            replay_traces.append(payload)
    for trace in replay_traces:
        if trace.event_type in {
            EventType.TOOL_STARTED.value,
            EventType.TOOL_COMPLETED.value,
        }:
            service.event_bus.publish(
                event_type=EventType(trace.event_type),
                workspace_id="ws-1",
                agent_id="agent-1",
                conversation_id="conv-1",
                job_id=resume_job.job_id,
                data=dict(trace.data),
            )

    assert len(connector.calls) == 1
    assert len(recording_executor.outcomes) == 2
    replay_outcome = recording_executor.outcomes[1]
    assert replay_outcome.deduplicated is True
    assert replay_outcome.attempts == 0
    assert replay_outcome.result == expected_result
    assert recording_executor.calls[1].idem_key == original_idem

    replay_events = _events(service)
    replay_started = [event for event in replay_events if event.type is EventType.TOOL_STARTED]
    replay_completed = [
        event for event in replay_events if event.type is EventType.TOOL_COMPLETED
    ]
    assert len(replay_started) == 2
    assert len(replay_completed) == 2
    assert replay_started[-1].data["call_id"] == replay_call.call_id
    assert replay_completed[-1].data["call_id"] == replay_call.call_id
    assert replay_completed[-1].data["initiated_by"] == "mem_77"

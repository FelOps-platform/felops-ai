"""Unit tests for MessageService.resume_approval (Task 3.4)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from felops.adapters.prompts.file_store import FilePromptStore
from felops.domain.agent import (
    AgentConfig,
    AgentInstructions,
    AgentToolConfig,
    HandoffReason,
)
from felops.domain.events import EventType
from felops.domain.job import JobSender, JobStatus, JobType
from felops.domain.state import ApprovalStatus
from felops.domain.tools import (
    CatalogSnapshot,
    ExecutionScope,
    ToolCall,
    ToolCallRequest,
    ToolError,
    ToolResult,
)
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import build_graph, make_thread_config
from felops.services.event_bus import EventBus
from felops.services.executor import Executor, ExecutorOptions
from felops.services.message_service import (
    ERROR_CANCELLED,
    ERROR_INTERNAL,
    ApprovalNotFound,
    ApprovalResumeBusy,
    ConversationBusy,
    MessageService,
    ResumeApprovalCommand,
    SubmitMessageCommand,
)
from felops.services.policy import PolicyEngine
from felops.services.tool_registry import ToolRegistry, load_subagent_specs
from tests.fakes.jobs import InMemoryJobRepository
from tests.fakes.scripted_llm import ScriptedLLM, answer_step, tool_step
from tests.fakes.webhooks import FakeWebhookSender

_ROOT = Path(__file__).resolve().parents[3]
_CATALOG = _ROOT / "fixtures" / "catalog" / "catalog.json"
_MANIFESTS = _ROOT / "config" / "subagents"
_PROMPTS = _ROOT / "prompts"
_BASE_TIME = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
_SEND_INVOICE_ARGS: dict[str, Any] = {
    "invoice_number": "INV-2210",
    "amount": 349.0,
    "recipient_email": "sara.ali@example.com",
    "order_number": "#1042",
}


class _MutableClock:
    def __init__(self, initial: datetime = _BASE_TIME) -> None:
        self.now = initial

    def __call__(self) -> datetime:
        return self.now


class _RecordingConnector:
    def __init__(self, result: ToolResult | None = None) -> None:
        self.calls: list[tuple[ToolCallRequest, WorkspaceContext]] = []
        self._result = result

    async def call(self, request: ToolCallRequest, ctx: WorkspaceContext) -> ToolResult:
        self.calls.append((request, ctx))
        if self._result is not None:
            return self._result
        return ToolResult(
            status="succeeded",
            data={
                "invoice_number": request.arguments.get("invoice_number", "INV-2210"),
                "status": "sent",
                "recipient_email": request.arguments.get("recipient_email", "sara@example.com"),
            },
            error=None,
        )


class _BlockingConnector(_RecordingConnector):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.attempts = 0

    async def call(self, request: ToolCallRequest, ctx: WorkspaceContext) -> ToolResult:
        self.attempts += 1
        self.started.set()
        await self.release.wait()
        return await super().call(request, ctx)


class _CapturingExecutor:
    """Executor wrapper that records ExecutionScope (including initiated_by)."""

    def __init__(self, inner: Executor) -> None:
        self._inner = inner
        self.scopes: list[ExecutionScope] = []
        self.calls: list[ToolCall] = []

    async def execute(self, call, ctx, scope, *, emit=None):  # noqa: ANN001
        self.scopes.append(scope)
        self.calls.append(call)
        return await self._inner.execute(call, ctx, scope, emit=emit)


class _FaultInjectingJobRepository(InMemoryJobRepository):
    """In-memory repo with one-shot transition failures for recovery tests."""

    def __init__(self) -> None:
        super().__init__()
        self.fail_running_once = False
        self.fail_done_job_id: str | None = None

    async def transition(
        self,
        ctx: WorkspaceContext,
        job_id: Any,
        to: JobStatus,
        *,
        error: str | None = None,
        approval_id: str | None = None,
    ) -> bool:
        if to is JobStatus.RUNNING and self.fail_running_once:
            self.fail_running_once = False
            raise RuntimeError("injected running transition failure")
        if to is JobStatus.DONE and self.fail_done_job_id == str(job_id):
            self.fail_done_job_id = None
            await asyncio.sleep(0)
            raise RuntimeError("injected done transition failure")
        return await super().transition(
            ctx, job_id, to, error=error, approval_id=approval_id
        )


def _registry() -> ToolRegistry:
    payload = json.loads(_CATALOG.read_text(encoding="utf-8"))
    specs = dict(load_subagent_specs(_MANIFESTS))
    return ToolRegistry(CatalogSnapshot.model_validate(payload), specs)


def _agent_config(*tools: tuple[str, bool]) -> AgentConfig:
    return AgentConfig(
        name="Dar Nour Support",
        instructions=AgentInstructions(role="Help customers with orders and invoices."),
        tools=[AgentToolConfig(tool_id=t, requires_approval=a) for t, a in tools],
    )


def _build_graph(
    llm: ScriptedLLM,
    *,
    connector: _RecordingConnector | None = None,
    clock: _MutableClock | None = None,
    checkpointer: Any = None,
    approval_ttl_seconds: float = 86_400.0,
    max_tool_steps: int = 1,
) -> tuple[Any, ToolRegistry, _RecordingConnector, _CapturingExecutor]:
    reg = _registry()
    conn = connector if connector is not None else _RecordingConnector()
    inner_exec = Executor(reg, conn, ExecutorOptions())  # type: ignore[arg-type]
    cap_exec = _CapturingExecutor(inner_exec)
    graph = build_graph(
        checkpointer=checkpointer if checkpointer is not None else InMemorySaver(),
        llm=llm,
        prompt_store=FilePromptStore(_PROMPTS),
        tool_registry=reg,
        policy_evaluator=PolicyEngine(reg),
        tool_executor=cap_exec,  # type: ignore[arg-type]
        approval_ttl_seconds=approval_ttl_seconds,
        max_tool_steps=max_tool_steps,
        clock=clock,
    )
    return graph, reg, conn, cap_exec


def _service(
    graph: Any,
    *,
    reg: ToolRegistry | None = None,
    jobs: InMemoryJobRepository | None = None,
    event_bus: EventBus | None = None,
    event_sender: Any = None,
) -> MessageService:
    return MessageService(
        graph,
        event_bus=event_bus if event_bus is not None else EventBus(),
        tool_registry=reg,
        jobs=jobs if jobs is not None else InMemoryJobRepository(),
        event_sender=event_sender,
    )


async def _submit_pause(
    service: MessageService,
    *,
    workspace_id: str = "ws-1",
    conversation_id: str = "conv-1",
    agent_config: AgentConfig | None = None,
) -> Any:
    command = SubmitMessageCommand(
        workspace=WorkspaceContext(workspace_id=workspace_id),
        conversation_id=conversation_id,
        idempotency_key="idem-1",
        agent_id="agent-1",
        channel="widget",
        content="Send invoice INV-2210",
        locale="en",
        sender=None,
        agent_config=agent_config
        if agent_config is not None
        else _agent_config(("send_invoice", True)),
    )
    job = await service.submit_message(command)
    await _drain(service)
    return job


async def _drain(service: MessageService) -> None:
    if service._tasks:
        await asyncio.gather(*list(service._tasks), return_exceptions=True)


def _events(service: MessageService, conversation_id: str = "conv-1") -> list[Any]:
    return list(service.event_bus._history.get(("ws-1", conversation_id), ()))


def _command(
    approval_id: str,
    decision: str = "approved",
    *,
    approver_id: str = "mem_77",
    agent_config: AgentConfig | None = None,
    note: str | None = "ok",
    workspace_id: str = "ws-1",
) -> ResumeApprovalCommand:
    return ResumeApprovalCommand(
        workspace=WorkspaceContext(workspace_id=workspace_id),
        approval_id=approval_id,
        decision=decision,
        approver_id=approver_id,
        note=note,
        agent_config=agent_config
        if agent_config is not None
        else _agent_config(("send_invoice", True)),
    )


@pytest.mark.asyncio
async def test_approved_resume_executes_once_with_approver_attribution_and_events() -> None:
    clock = _MutableClock()
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-1"),
            answer_step("Invoice INV-2210 has been sent to sara.ali@example.com."),
        ]
    )
    graph, reg, conn, cap_exec = _build_graph(llm, clock=clock)
    jobs = InMemoryJobRepository()
    service = _service(graph, reg=reg, jobs=jobs)
    paused_job = await _submit_pause(service)
    assert paused_job.status is JobStatus.WAITING_APPROVAL
    assert paused_job.approval_id is not None
    snapshot = await graph.aget_state(make_thread_config("ws-1", "conv-1"))
    original_idem = snapshot.values["selected_tool_call"].idem_key

    resume_job = await service.resume_approval(_command(paused_job.approval_id))
    assert resume_job.job_type is JobType.RESUME
    await _drain(service)

    stored_paused = await jobs.get(WorkspaceContext(workspace_id="ws-1"), paused_job.job_id)
    stored_resume = await jobs.get(WorkspaceContext(workspace_id="ws-1"), resume_job.job_id)
    assert stored_paused is not None and stored_paused.status is JobStatus.DONE
    assert stored_resume is not None and stored_resume.status is JobStatus.DONE
    assert stored_resume.request["approval_id"] == paused_job.approval_id
    assert stored_resume.request["note"] == "ok"

    assert len(conn.calls) == 1
    assert conn.calls[0][0].idem_key == original_idem
    assert cap_exec.scopes[0].initiated_by == "mem_77"
    final_state = await graph.aget_state(make_thread_config("ws-1", "conv-1"))
    assert final_state.values["pending_approvals"][0].status is ApprovalStatus.APPROVED
    assert final_state.values["approved_by"] is None

    events = _events(service)
    approval_required = [e for e in events if e.type == EventType.APPROVAL_REQUIRED]
    resolved = [e for e in events if e.type == EventType.APPROVAL_RESOLVED]
    assert len(approval_required) == 1
    assert len(resolved) == 1
    assert resolved[0].data == {
        "approval_id": paused_job.approval_id,
        "decision": "approved",
        "approver_id": "mem_77",
    }
    assert resolved[0].job_id == resume_job.job_id
    tool_completed = [e for e in events if e.type == EventType.TOOL_COMPLETED]
    assert tool_completed[0].data["initiated_by"] == "mem_77"
    assert tool_completed[0].job_id == resume_job.job_id
    finals = [e for e in events if e.type == EventType.MESSAGE_FINAL]
    assert finals[-1].job_id == resume_job.job_id
    assert "INV-2210" in finals[-1].data["text"]


@pytest.mark.asyncio
async def test_resume_sends_approval_required_once_and_completion_only_for_resume_job() -> None:
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-1"),
            answer_step("Invoice INV-2210 has been sent."),
        ]
    )
    graph, reg, _conn, _exec = _build_graph(llm, clock=_MutableClock())
    sender = FakeWebhookSender()
    service = _service(graph, reg=reg, event_sender=sender)
    paused_job = await _submit_pause(service)
    assert paused_job.status is JobStatus.WAITING_APPROVAL
    assert paused_job.approval_id is not None
    assert [e.type for e in sender.envelopes] == [EventType.APPROVAL_REQUIRED]
    assert sender.envelopes[0].job_id == paused_job.job_id
    assert sender.envelopes[0].data["approval_id"] == paused_job.approval_id

    resume_job = await service.resume_approval(_command(paused_job.approval_id))
    await _drain(service)

    stored_paused = await service.get_job(
        WorkspaceContext(workspace_id="ws-1"), paused_job.job_id
    )
    assert stored_paused is not None and stored_paused.status is JobStatus.DONE
    completed = [e for e in sender.envelopes if e.type is EventType.JOB_COMPLETED]
    assert len(completed) == 1
    assert completed[0].job_id == resume_job.job_id
    assert completed[0].data == {"status": "done"}
    assert all(e.job_id != paused_job.job_id for e in completed)
    approval_events = [e for e in sender.envelopes if e.type is EventType.APPROVAL_REQUIRED]
    assert len(approval_events) == 1


@pytest.mark.asyncio
async def test_rejected_decision_executes_nothing_and_replies_stopped() -> None:
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-rej")])
    graph, reg, conn, _ = _build_graph(llm, clock=_MutableClock())
    jobs = InMemoryJobRepository()
    service = _service(graph, reg=reg, jobs=jobs)
    paused_job = await _submit_pause(service)
    assert paused_job.approval_id is not None

    resume_job = await service.resume_approval(
        _command(paused_job.approval_id, decision="rejected")
    )
    await _drain(service)

    assert conn.calls == []
    stored_paused = await jobs.get(WorkspaceContext(workspace_id="ws-1"), paused_job.job_id)
    stored_resume = await jobs.get(WorkspaceContext(workspace_id="ws-1"), resume_job.job_id)
    assert stored_paused.status is JobStatus.DONE
    assert stored_resume.status is JobStatus.DONE
    final_state = await graph.aget_state(make_thread_config("ws-1", "conv-1"))
    assert final_state.values["pending_approvals"][0].status is ApprovalStatus.REJECTED
    events = _events(service)
    resolved = [e for e in events if e.type == EventType.APPROVAL_RESOLVED]
    assert resolved[0].data["decision"] == "rejected"
    finals = [e for e in events if e.type == EventType.MESSAGE_FINAL]
    assert finals[-1].data["text"]


@pytest.mark.asyncio
async def test_expired_decision_fails_closed_without_execution() -> None:
    clock = _MutableClock()
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-exp")])
    graph, reg, conn, _ = _build_graph(llm, clock=clock, approval_ttl_seconds=60.0)
    service = _service(graph, reg=reg)
    paused_job = await _submit_pause(service)
    assert paused_job.approval_id is not None
    clock.now = _BASE_TIME + timedelta(seconds=61)

    resume_job = await service.resume_approval(_command(paused_job.approval_id))
    await _drain(service)
    assert conn.calls == []
    final_state = await graph.aget_state(make_thread_config("ws-1", "conv-1"))
    assert final_state.values["pending_approvals"][0].status is ApprovalStatus.EXPIRED
    events = _events(service)
    resolved = [e for e in events if e.type == EventType.APPROVAL_RESOLVED]
    assert resolved[0].data["decision"] == "expired"
    stored_resume = await service.get_job(WorkspaceContext(workspace_id="ws-1"), resume_job.job_id)
    assert stored_resume is not None and stored_resume.status is JobStatus.DONE


@pytest.mark.asyncio
async def test_revoked_tool_decision_fails_closed_without_execution() -> None:
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-rev")])
    graph, reg, conn, _ = _build_graph(llm, clock=_MutableClock())
    service = _service(graph, reg=reg)
    paused_job = await _submit_pause(service)
    assert paused_job.approval_id is not None

    resume_job = await service.resume_approval(
        _command(
            paused_job.approval_id,
            agent_config=_agent_config(("lookup_order", False)),
        )
    )
    await _drain(service)
    assert conn.calls == []
    final_state = await graph.aget_state(make_thread_config("ws-1", "conv-1"))
    assert final_state.values["pending_approvals"][0].status is ApprovalStatus.REJECTED
    events = _events(service)
    resolved = [e for e in events if e.type == EventType.APPROVAL_RESOLVED]
    assert resolved[0].data["decision"] == "rejected"
    stored_resume = await service.get_job(WorkspaceContext(workspace_id="ws-1"), resume_job.job_id)
    assert stored_resume is not None and stored_resume.status is JobStatus.DONE


@pytest.mark.asyncio
async def test_duplicate_decision_while_resume_running_is_busy_then_not_found() -> None:
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-dup"),
            answer_step("Invoice INV-2210 has been sent."),
        ]
    )
    conn = _BlockingConnector()
    graph, reg, _, _ = _build_graph(llm, connector=conn, clock=_MutableClock())
    service = _service(graph, reg=reg)
    paused_job = await _submit_pause(service)
    assert paused_job.approval_id is not None

    resume_job = await service.resume_approval(_command(paused_job.approval_id))
    await asyncio.wait_for(conn.started.wait(), timeout=5.0)
    with pytest.raises(ApprovalResumeBusy) as busy:
        await service.resume_approval(_command(paused_job.approval_id))
    assert busy.value.job_id == resume_job.job_id
    assert conn.attempts == 1

    conn.release.set()
    await _drain(service)
    assert len(conn.calls) == 1
    assert conn.attempts == 1
    with pytest.raises(ApprovalNotFound):
        await service.resume_approval(_command(paused_job.approval_id))
    assert len(conn.calls) == 1
    assert conn.attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_error", "expected_handoff"),
    [
        (
            ToolResult(
                status="failed",
                error=ToolError(code="provider_error", message="QuickBooks down", retryable=False),
            ),
            HandoffReason.TOOL_FAILED,
        ),
        (
            ToolResult(
                status="failed",
                error=ToolError(
                    code="connector_not_connected",
                    message="QuickBooks disconnected",
                    retryable=False,
                ),
            ),
            HandoffReason.CONNECTOR_NOT_CONNECTED,
        ),
    ],
)
async def test_approved_resume_tool_failure_hands_off_through_runner(
    tool_error: ToolResult, expected_handoff: HandoffReason
) -> None:
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-fail")])
    conn = _RecordingConnector(result=tool_error)
    graph, reg, _, _ = _build_graph(llm, connector=conn, clock=_MutableClock())
    jobs = InMemoryJobRepository()
    service = _service(graph, reg=reg, jobs=jobs)
    paused_job = await _submit_pause(service)
    assert paused_job.approval_id is not None

    resume_job = await service.resume_approval(_command(paused_job.approval_id))
    await _drain(service)
    assert len(conn.calls) == 1
    final_state = await graph.aget_state(make_thread_config("ws-1", "conv-1"))
    assert final_state.values["handoff"] is expected_handoff
    events = _events(service)
    handoffs = [e for e in events if e.type == EventType.HANDOFF_REQUESTED]
    assert handoffs and handoffs[0].data["reason"] == expected_handoff.value
    assert handoffs[0].job_id == resume_job.job_id
    tool_completed = [e for e in events if e.type == EventType.TOOL_COMPLETED]
    assert tool_completed[0].data["status"] == "failed"
    finals = [e for e in events if e.type == EventType.MESSAGE_FINAL]
    assert "INV-2210 has been sent" not in finals[-1].data["text"]
    stored_resume = await jobs.get(WorkspaceContext(workspace_id="ws-1"), resume_job.job_id)
    assert stored_resume is not None and stored_resume.status is JobStatus.DONE


@pytest.mark.asyncio
async def test_unknown_or_revoked_pause_returns_not_found_without_spawning() -> None:
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-nf")])
    graph, reg, _, _ = _build_graph(llm, clock=_MutableClock())
    jobs = InMemoryJobRepository()
    service = _service(graph, reg=reg, jobs=jobs)
    paused_job = await _submit_pause(service)
    assert paused_job.approval_id is not None

    with pytest.raises(ApprovalNotFound):
        await service.resume_approval(_command("apr_missing"))
    with pytest.raises(ApprovalNotFound):
        await service.resume_approval(
            _command(paused_job.approval_id, workspace_id="ws-other")
        )

    # Checkpoint mismatch: job row is waiting but the checkpoint no longer has the pause.
    await graph.aupdate_state(
        make_thread_config("ws-1", "conv-1"),
        {"active_approval_id": None},
        as_node="approval_gate",
    )
    with pytest.raises(ApprovalNotFound):
        await service.resume_approval(_command(paused_job.approval_id))
    assert jobs._jobs  # repository untouched; no resume job was created
    assert all(job.job_type is not JobType.RESUME for job in jobs._jobs.values())


@pytest.mark.asyncio
async def test_second_approval_in_resumed_turn_reuses_the_pause_lifecycle() -> None:
    second_args = {**_SEND_INVOICE_ARGS, "invoice_number": "INV-2211"}
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-first"),
            tool_step("send_invoice", second_args, call_id="call-second"),
            answer_step("Both invoices have been sent."),
        ]
    )
    graph, reg, conn, cap_exec = _build_graph(
        llm, clock=_MutableClock(), max_tool_steps=2
    )
    jobs = InMemoryJobRepository()
    service = _service(graph, reg=reg, jobs=jobs)
    paused_job = await _submit_pause(service)
    assert paused_job.approval_id is not None

    first_resume = await service.resume_approval(_command(paused_job.approval_id))
    await _drain(service)
    ctx = WorkspaceContext(workspace_id="ws-1")
    stored_paused = await jobs.get(ctx, paused_job.job_id)
    stored_first_resume = await jobs.get(ctx, first_resume.job_id)
    assert stored_paused is not None and stored_paused.status is JobStatus.DONE
    assert stored_first_resume is not None
    assert stored_first_resume.status is JobStatus.WAITING_APPROVAL
    assert stored_first_resume.approval_id is not None
    assert stored_first_resume.approval_id != paused_job.approval_id
    assert len(conn.calls) == 1

    second_resume = await service.resume_approval(
        _command(stored_first_resume.approval_id)
    )
    await _drain(service)
    stored_first_resume = await jobs.get(ctx, first_resume.job_id)
    stored_second_resume = await jobs.get(ctx, second_resume.job_id)
    assert stored_first_resume is not None
    assert stored_first_resume.status is JobStatus.DONE
    assert stored_second_resume is not None and stored_second_resume.status is JobStatus.DONE
    assert len(conn.calls) == 2
    assert conn.calls[1][0].arguments["invoice_number"] == "INV-2211"
    assert [scope.initiated_by for scope in cap_exec.scopes] == ["mem_77", "mem_77"]
    final_state = await graph.aget_state(make_thread_config("ws-1", "conv-1"))
    assert all(
        approval.status is ApprovalStatus.APPROVED
        for approval in final_state.values["pending_approvals"]
    )
    events = _events(service)
    assert len([e for e in events if e.type == EventType.APPROVAL_REQUIRED]) == 2
    resolved = [e for e in events if e.type == EventType.APPROVAL_RESOLVED]
    assert len(resolved) == 2
    assert [event.job_id for event in resolved] == [
        first_resume.job_id,
        second_resume.job_id,
    ]


@pytest.mark.asyncio
async def test_fresh_service_can_resume_after_restart_and_conversation_unlocks() -> None:
    clock = _MutableClock()
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-restart"),
            answer_step("Invoice INV-2210 has been sent."),
            answer_step("You're welcome."),
        ]
    )
    saver = InMemorySaver()
    reg = _registry()
    conn = _RecordingConnector()
    graph_1, _, _, _ = _build_graph(
        llm, connector=conn, clock=clock, checkpointer=saver
    )
    jobs = InMemoryJobRepository()
    service_1 = _service(graph_1, reg=reg, jobs=jobs)
    paused_job = await _submit_pause(service_1)
    assert paused_job.approval_id is not None
    await service_1.shutdown()

    # Simulate a fresh service/graph instance sharing only the durable saver and jobs repo.
    graph_2, _, _, _ = _build_graph(
        llm, connector=conn, clock=clock, checkpointer=saver
    )
    service_2 = _service(graph_2, reg=reg, jobs=jobs)
    resume_job = await service_2.resume_approval(_command(paused_job.approval_id))
    await _drain(service_2)
    assert len(conn.calls) == 1
    # The in-process event bus is fresh after a restart; the original pause event
    # was emitted by the old process, while the resumed turn emits resolution.
    assert len([e for e in _events(service_1) if e.type == EventType.APPROVAL_REQUIRED]) == 1
    events = _events(service_2)
    assert len([e for e in events if e.type == EventType.APPROVAL_RESOLVED]) == 1
    finals = [e for e in events if e.type == EventType.MESSAGE_FINAL]
    assert finals and "INV-2210" in finals[-1].data["text"]

    # A follow-up customer turn is accepted once the resume reached a terminal state.
    next_job = await service_2.submit_message(
        SubmitMessageCommand(
            workspace=WorkspaceContext(workspace_id="ws-1"),
            conversation_id="conv-1",
            idempotency_key="idem-2",
            agent_id="agent-1",
            channel="widget",
            content="Thanks",
            locale="en",
            sender=None,
            agent_config=_agent_config(("send_invoice", True)),
        )
    )
    await _drain(service_2)
    stored_next = await jobs.get(WorkspaceContext(workspace_id="ws-1"), next_job.job_id)
    assert stored_next is not None and stored_next.status is JobStatus.DONE
    assert resume_job.status is JobStatus.DONE


@pytest.mark.asyncio
async def test_retry_after_resume_fails_before_consuming_interrupt() -> None:
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-retry"),
            answer_step("Invoice INV-2210 has been sent."),
            answer_step("You're welcome."),
        ]
    )
    graph, reg, conn, _ = _build_graph(llm, clock=_MutableClock())
    jobs = _FaultInjectingJobRepository()
    service = _service(graph, reg=reg, jobs=jobs)
    paused_job = await _submit_pause(service)
    assert paused_job.approval_id is not None
    snapshot = await graph.aget_state(make_thread_config("ws-1", "conv-1"))
    original_idem = snapshot.values["selected_tool_call"].idem_key

    jobs.fail_running_once = True
    failed_resume = await service.resume_approval(_command(paused_job.approval_id))
    await _drain(service)

    ctx = WorkspaceContext(workspace_id="ws-1")
    stored_failed = await jobs.get(ctx, failed_resume.job_id)
    assert stored_failed is not None and stored_failed.status is JobStatus.FAILED
    assert stored_failed.error == ERROR_INTERNAL
    stored_paused = await jobs.get(ctx, paused_job.job_id)
    assert stored_paused is not None and stored_paused.status is JobStatus.DONE
    assert conn.calls == []
    still_paused = await graph.aget_state(make_thread_config("ws-1", "conv-1"))
    assert still_paused.values["pending_approvals"][0].status is ApprovalStatus.PENDING

    retried = await service.resume_approval(_command(paused_job.approval_id))
    await _drain(service)
    stored_retried = await jobs.get(ctx, retried.job_id)
    assert stored_retried is not None and stored_retried.status is JobStatus.DONE
    assert len(conn.calls) == 1
    assert conn.calls[0][0].idem_key == original_idem

    next_job = await service.submit_message(
        SubmitMessageCommand(
            workspace=ctx,
            conversation_id="conv-1",
            idempotency_key="idem-after-retry",
            agent_id="agent-1",
            channel="widget",
            content="Thanks",
            locale="en",
            sender=None,
            agent_config=_agent_config(("send_invoice", True)),
        )
    )
    await _drain(service)
    stored_next = await jobs.get(ctx, next_job.job_id)
    assert stored_next is not None and stored_next.status is JobStatus.DONE


@pytest.mark.asyncio
async def test_finalize_failure_aborts_resume_and_keeps_approval_retryable() -> None:
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-fin"),
            answer_step("Invoice INV-2210 has been sent."),
        ]
    )
    graph, reg, conn, _ = _build_graph(llm, clock=_MutableClock())
    jobs = _FaultInjectingJobRepository()
    service = _service(graph, reg=reg, jobs=jobs)
    paused_job = await _submit_pause(service)
    assert paused_job.approval_id is not None

    jobs.fail_done_job_id = paused_job.job_id
    with pytest.raises(RuntimeError, match="injected done transition failure"):
        await service.resume_approval(_command(paused_job.approval_id))
    await _drain(service)

    ctx = WorkspaceContext(workspace_id="ws-1")
    stored_paused = await jobs.get(ctx, paused_job.job_id)
    assert stored_paused is not None and stored_paused.status is JobStatus.WAITING_APPROVAL
    resume_jobs = [job for job in jobs._jobs.values() if job.job_type is JobType.RESUME]
    assert len(resume_jobs) == 1
    assert resume_jobs[0].status is JobStatus.FAILED
    assert resume_jobs[0].error == ERROR_INTERNAL
    assert conn.calls == []
    still_paused = await graph.aget_state(make_thread_config("ws-1", "conv-1"))
    assert still_paused.values["pending_approvals"][0].status is ApprovalStatus.PENDING

    retry = await service.resume_approval(_command(paused_job.approval_id))
    await _drain(service)
    stored_retry = await jobs.get(ctx, retry.job_id)
    assert stored_retry is not None and stored_retry.status is JobStatus.DONE
    stored_paused = await jobs.get(ctx, paused_job.job_id)
    assert stored_paused is not None and stored_paused.status is JobStatus.DONE
    assert len(conn.calls) == 1


@pytest.mark.asyncio
async def test_shutdown_fails_resume_job_waiting_for_start() -> None:
    llm = ScriptedLLM([])
    graph, reg, _, _ = _build_graph(llm, clock=_MutableClock())
    jobs = InMemoryJobRepository()
    service = _service(graph, reg=reg, jobs=jobs)
    ctx = WorkspaceContext(workspace_id="ws-1")
    job, _ = await jobs.create(
        ctx,
        job_type=JobType.RESUME,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={"approval_id": "apr_wait"},
        idempotency_key=None,
    )
    job_key = (job.workspace_id, job.job_id)
    start_event = asyncio.Event()
    thread_config: dict[str, Any] = {
        "configurable": {"thread_id": "ws-1:conv-1", "job_id": job.job_id}
    }
    task = asyncio.create_task(
        service._run_resume_graph(
            job,
            {
                "approval_id": "apr_wait",
                "decision": "approved",
                "approver_id": "mem_77",
                "agent_config": {},
            },
            thread_config,
            "widget",
            "customer_support",
            start_event,
        )
    )
    service._in_flight_jobs[job_key] = (ctx, job)
    service._tasks_by_job[job_key] = task
    service._tasks.add(task)
    await asyncio.sleep(0)

    await service.shutdown()
    assert task.done()
    stored = await jobs.get(ctx, job.job_id)
    assert stored is not None and stored.status is JobStatus.FAILED
    assert stored.error == ERROR_CANCELLED


@pytest.mark.asyncio
async def test_consumed_checkpoint_between_check_and_create_aborts_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-toctou")])
    graph, reg, conn, _ = _build_graph(llm, clock=_MutableClock())
    jobs = InMemoryJobRepository()
    service = _service(graph, reg=reg, jobs=jobs)
    paused_job = await _submit_pause(service)
    assert paused_job.approval_id is not None

    original = service._checkpoint_pause_state
    calls = 0

    async def _fake_checkpoint_pause_state(thread_config: Any) -> tuple[None, dict[str, Any]]:
        nonlocal calls
        calls += 1
        if calls == 1:
            approval_id, values = await original(thread_config)
            return approval_id, values  # type: ignore[return-value]
        return (None, {})

    monkeypatch.setattr(service, "_checkpoint_pause_state", _fake_checkpoint_pause_state)
    with pytest.raises(ApprovalNotFound):
        await service.resume_approval(_command(paused_job.approval_id))

    assert calls == 2
    ctx = WorkspaceContext(workspace_id="ws-1")
    stored_paused = await jobs.get(ctx, paused_job.job_id)
    assert stored_paused is not None and stored_paused.status is JobStatus.WAITING_APPROVAL
    resume_jobs = [job for job in jobs._jobs.values() if job.job_type is JobType.RESUME]
    assert len(resume_jobs) == 1
    assert resume_jobs[0].status is JobStatus.FAILED
    assert resume_jobs[0].error == ERROR_CANCELLED
    assert conn.calls == []


@pytest.mark.asyncio
async def test_resume_approval_strips_internal_approval_id() -> None:
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-strip"),
            answer_step("Invoice INV-2210 has been sent."),
        ]
    )
    graph, reg, conn, _ = _build_graph(llm, clock=_MutableClock())
    jobs = InMemoryJobRepository()
    service = _service(graph, reg=reg, jobs=jobs)
    paused_job = await _submit_pause(service)
    assert paused_job.approval_id is not None

    resume_job = await service.resume_approval(
        _command(f"  {paused_job.approval_id}  ")
    )
    await _drain(service)
    stored_resume = await jobs.get(
        WorkspaceContext(workspace_id="ws-1"), resume_job.job_id
    )
    assert stored_resume is not None and stored_resume.status is JobStatus.DONE
    assert stored_resume.request["approval_id"] == paused_job.approval_id
    assert len(conn.calls) == 1


@pytest.mark.asyncio
async def test_submit_message_during_resume_window_reports_active_resume_job() -> None:
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-window")])
    graph, reg, conn, _ = _build_graph(llm, clock=_MutableClock())
    jobs = InMemoryJobRepository()
    service = _service(graph, reg=reg, jobs=jobs)
    paused_job = await _submit_pause(service)
    assert paused_job.approval_id is not None
    ctx = WorkspaceContext(workspace_id="ws-1")
    assert await jobs.transition(ctx, paused_job.job_id, JobStatus.DONE) is True
    resume_job, _ = await jobs.create(
        ctx,
        job_type=JobType.RESUME,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={"approval_id": paused_job.approval_id},
        idempotency_key=None,
    )

    with pytest.raises(ConversationBusy) as busy:
        await service.submit_message(
            SubmitMessageCommand(
                workspace=ctx,
                conversation_id="conv-1",
                idempotency_key="idem-window",
                agent_id="agent-1",
                channel="widget",
                content="Following up",
                locale="en",
                sender=None,
                agent_config=_agent_config(("send_invoice", True)),
            )
        )
    assert busy.value.existing_job is not None
    assert busy.value.existing_job.job_id == resume_job.job_id
    assert conn.calls == []


@pytest.mark.asyncio
async def test_shutdown_awaits_started_running_resume_job_to_completion() -> None:
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-grace"),
            answer_step("Invoice INV-2210 has been sent."),
        ]
    )
    connector = _BlockingConnector()
    graph, reg, _, _ = _build_graph(llm, connector=connector, clock=_MutableClock())
    jobs = InMemoryJobRepository()
    service = _service(graph, reg=reg, jobs=jobs)
    paused_job = await _submit_pause(service)
    assert paused_job.approval_id is not None

    resume_job = await service.resume_approval(_command(paused_job.approval_id))
    await asyncio.wait_for(connector.started.wait(), timeout=5.0)
    assert resume_job.status is JobStatus.RUNNING

    shutdown_task = asyncio.create_task(service.shutdown(resume_grace_seconds=5.0))
    await asyncio.sleep(0.05)
    assert not shutdown_task.done()

    connector.release.set()
    await asyncio.wait_for(shutdown_task, timeout=5.0)
    stored = await jobs.get(WorkspaceContext(workspace_id="ws-1"), resume_job.job_id)
    assert stored is not None and stored.status is JobStatus.DONE
    assert len(connector.calls) == 1


@pytest.mark.asyncio
async def test_cancellation_after_second_interrupt_checkpoint_preserves_waiting_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-1"),
            tool_step(
                "refund_order",
                {
                    "order_number": "#1042",
                    "amount": 50.0,
                    "reason": "other",
                },
                call_id="call-2",
            ),
            answer_step("Done."),
        ]
    )
    graph, reg, conn, _ = _build_graph(
        llm, clock=_MutableClock(), max_tool_steps=2
    )
    jobs = InMemoryJobRepository()
    service = _service(graph, reg=reg, jobs=jobs)
    cfg = _agent_config(("send_invoice", True), ("refund_order", True))
    paused_job = await _submit_pause(service, agent_config=cfg)
    assert paused_job.approval_id is not None

    original_astream = graph.astream
    cancel_target: asyncio.Task[None] | None = None

    async def _cancelling_astream(*args: Any, **kwargs: Any):  # noqa: ANN202
        async for mode, payload in original_astream(*args, **kwargs):
            if mode == "updates" and isinstance(payload, dict) and payload.get("__interrupt__"):
                assert cancel_target is not None
                cancel_target.cancel()
                await asyncio.sleep(0)
            yield mode, payload

    monkeypatch.setattr(graph, "astream", _cancelling_astream)
    resume_job = await service.resume_approval(
        _command(paused_job.approval_id, agent_config=cfg)
    )
    cancel_target = service._tasks_by_job[("ws-1", resume_job.job_id)]
    await _drain(service)

    stored_resume = await jobs.get(WorkspaceContext(workspace_id="ws-1"), resume_job.job_id)
    assert stored_resume is not None
    assert stored_resume.status is JobStatus.WAITING_APPROVAL
    assert stored_resume.approval_id is not None
    assert stored_resume.approval_id != paused_job.approval_id
    assert len(conn.calls) == 1
    assert any(
        e.type is EventType.APPROVAL_REQUIRED
        and e.job_id == resume_job.job_id
        and e.data["approval_id"] == stored_resume.approval_id
        for e in _events(service)
    )


@pytest.mark.asyncio
async def test_resume_job_preserves_paused_locale_and_sender() -> None:
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-meta"),
            answer_step("تم إرسال الفاتورة INV-2210."),
        ]
    )
    graph, reg, _, _ = _build_graph(llm, clock=_MutableClock())
    jobs = InMemoryJobRepository()
    service = _service(graph, reg=reg, jobs=jobs)
    ctx = WorkspaceContext(workspace_id="ws-1")
    sender = JobSender(id="cus_ar_1", name="Sara")
    paused = await service.submit_message(
        SubmitMessageCommand(
            workspace=ctx,
            conversation_id="conv-ar",
            idempotency_key="idem-ar",
            agent_id="agent-1",
            channel="widget",
            content="أرسل الفاتورة INV-2210",
            locale="ar",
            sender=sender,
            agent_config=_agent_config(("send_invoice", True)),
        )
    )
    await _drain(service)
    assert paused.approval_id is not None

    resume_job = await service.resume_approval(_command(paused.approval_id))
    await _drain(service)

    stored_resume = await jobs.get(ctx, resume_job.job_id)
    assert stored_resume is not None
    assert stored_resume.locale == "ar"
    assert stored_resume.sender == sender

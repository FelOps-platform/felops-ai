"""HTTP API tests for POST /workspaces/{workspace_id}/approvals/{id}/decision (Task 3.4)."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from tests.fakes.jobs import InMemoryJobRepository
from tests.fakes.scripted_llm import ScriptedLLM, answer_step, tool_step

from felops.adapters.prompts.file_store import FilePromptStore
from felops.api.main import app
from felops.domain.agent import AgentConfig, AgentInstructions, AgentToolConfig, HandoffReason
from felops.domain.events import EventType
from felops.domain.job import JobStatus, JobType
from felops.domain.state import ApprovalStatus
from felops.domain.tools import (
    CatalogSnapshot,
    ExecutionScope,
    ToolCallRequest,
    ToolError,
    ToolResult,
)
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import build_graph, make_thread_config
from felops.services.event_bus import EventBus
from felops.services.executor import Executor, ExecutorOptions
from felops.services.message_service import MessageService
from felops.services.policy import PolicyEngine
from felops.services.tool_registry import ToolRegistry, load_subagent_specs

_ROOT = Path(__file__).resolve().parents[3]
_CATALOG = _ROOT / "fixtures" / "catalog" / "catalog.json"
_MANIFESTS = _ROOT / "config" / "subagents"
_PROMPTS = _ROOT / "prompts"
_BASE_TIME = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
_TOKEN = "test-backend-token"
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
    def __init__(self, inner: Executor) -> None:
        self._inner = inner
        self.scopes: list[ExecutionScope] = []

    async def execute(self, call, ctx, scope, *, emit=None):  # noqa: ANN001
        self.scopes.append(scope)
        return await self._inner.execute(call, ctx, scope, emit=emit)


@dataclass
class _Harness:
    client: httpx.AsyncClient
    service: MessageService
    repo: InMemoryJobRepository
    bus: EventBus
    graph: Any
    connector: Any
    executor: _CapturingExecutor


def _registry() -> ToolRegistry:
    payload = json.loads(_CATALOG.read_text(encoding="utf-8"))
    specs = dict(load_subagent_specs(_MANIFESTS))
    return ToolRegistry(CatalogSnapshot.model_validate(payload), specs)


def _strict_agent_config(*tools: tuple[str, bool]) -> dict[str, Any]:
    return {
        "name": "Dar Nour Support",
        "instructions": {
            "role": "Help customers with orders and invoices.",
            "language_constraints": "",
            "response_format": "",
        },
        "tools": [
            {"tool_id": tool_id, "requires_approval": requires}
            for tool_id, requires in tools
        ],
    }


def _agent_config(*tools: tuple[str, bool]) -> AgentConfig:
    return AgentConfig(
        name="Dar Nour Support",
        instructions=AgentInstructions(role="Help customers with orders and invoices."),
        tools=[AgentToolConfig(tool_id=t, requires_approval=a) for t, a in tools],
    )


def _auth_headers(token: str | None = _TOKEN) -> dict[str, str]:
    if token is None:
        return {}
    return {"Authorization": f"Bearer {token}"}


def _decision_body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "decision": "approved",
        "approver_id": "mem_77",
        "note": "Approved in console",
        "agent_config": _strict_agent_config(("send_invoice", True)),
    }
    body.update(overrides)
    return body


@asynccontextmanager
async def _harness(
    monkeypatch: pytest.MonkeyPatch,
    *,
    llm: ScriptedLLM | None = None,
    connector: Any = None,
    clock: _MutableClock | None = None,
    approval_ttl_seconds: float = 86_400.0,
    token: str | None = _TOKEN,
) -> AsyncIterator[_Harness]:
    if token is None:
        monkeypatch.delenv("AUTH__BACKEND_IDENTITY_TOKEN", raising=False)
    else:
        monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", token)

    clock = clock if clock is not None else _MutableClock()
    connector = connector if connector is not None else _RecordingConnector()
    reg = _registry()
    executor = _CapturingExecutor(Executor(reg, connector, ExecutorOptions()))
    graph = build_graph(
        checkpointer=InMemorySaver(),
        llm=llm if llm is not None else ScriptedLLM([]),
        prompt_store=FilePromptStore(_PROMPTS),
        tool_registry=reg,
        policy_evaluator=PolicyEngine(reg),
        tool_executor=executor,  # type: ignore[arg-type]
        approval_ttl_seconds=approval_ttl_seconds,
        clock=clock,
    )
    repo = InMemoryJobRepository()
    bus = EventBus()
    service = MessageService(graph, event_bus=bus, tool_registry=reg, jobs=repo)

    async with app.router.lifespan_context(app):
        container = app.state.container
        original_service = container.message_service
        original_jobs = container.jobs
        container.message_service = service
        container.jobs = repo
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                yield _Harness(
                    client=client,
                    service=service,
                    repo=repo,
                    bus=bus,
                    graph=graph,
                    connector=connector,
                    executor=executor,
                )
        finally:
            await service.shutdown()
            container.message_service = original_service
            container.jobs = original_jobs


@pytest.fixture(autouse=True)
def _isolate_database_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.startswith("DATABASE__"):
            monkeypatch.delenv(key, raising=False)


async def _wait_job_status(
    client: httpx.AsyncClient,
    job_id: str,
    target: JobStatus,
    *,
    workspace_id: str = "ws-1",
    timeout: float = 5.0,
) -> str:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    seen: list[str] = []
    while loop.time() < deadline:
        resp = await client.get(
            f"/workspaces/{workspace_id}/jobs/{job_id}",
            headers=_auth_headers(),
        )
        assert resp.status_code == 200
        status = resp.json()["status"]
        seen.append(status)
        if status == target.value:
            return status
        await asyncio.sleep(0.01)
    raise AssertionError(f"Job {job_id} did not reach {target.value}; seen={seen}")


async def _post_message(
    client: httpx.AsyncClient,
    *,
    conversation_id: str = "conv-1",
    idem_key: str = "idem-pause-1",
    content: str = "Send invoice INV-2210 for 349 AED to sara.ali@example.com",
    tools: tuple[tuple[str, bool], ...] = (("send_invoice", True),),
) -> httpx.Response:
    return await client.post(
        f"/workspaces/ws-1/conversations/{conversation_id}/messages",
        headers={**_auth_headers(), "Idempotency-Key": idem_key},
        json={
            "agent_id": "agent-1",
            "channel": "widget",
            "sender": {"id": "cus_123", "name": "Sara Ali"},
            "content": content,
            "locale": "en",
            "agent_config": _strict_agent_config(*tools),
        },
    )


async def _drain(h: _Harness) -> None:
    if h.service._tasks:
        await asyncio.gather(*list(h.service._tasks), return_exceptions=True)


async def _pause(h: _Harness, **kwargs: Any) -> tuple[str, str]:
    resp = await _post_message(h.client, **kwargs)
    assert resp.status_code == 202, resp.text
    paused_job_id = resp.json()["job_id"]
    await _wait_job_status(h.client, paused_job_id, JobStatus.WAITING_APPROVAL)
    await _drain(h)
    job = await h.repo.get(WorkspaceContext(workspace_id="ws-1"), paused_job_id)
    assert job is not None and job.status is JobStatus.WAITING_APPROVAL
    assert job.approval_id is not None
    assert h.connector.calls == []
    return paused_job_id, job.approval_id


async def _post_decision(
    client: httpx.AsyncClient,
    approval_id: str,
    *,
    body: dict[str, Any] | None = None,
    workspace_id: str = "ws-1",
    token: str | None = _TOKEN,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return await client.post(
        f"/workspaces/{workspace_id}/approvals/{approval_id}/decision",
        headers=_auth_headers(token) if headers is None else headers,
        json=_decision_body() if body is None else body,
    )


def _events(h: _Harness, conversation_id: str = "conv-1") -> list[Any]:
    return list(h.bus._history.get(("ws-1", conversation_id), ()))


@pytest.mark.asyncio
async def test_approved_decision_resumes_once_with_events_and_marks_jobs_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-1"),
            answer_step("Invoice INV-2210 has been sent to sara.ali@example.com."),
        ]
    )
    async with _harness(monkeypatch, llm=llm) as h:
        paused_job_id, approval_id = await _pause(h)
        assert h.connector.calls == []
        snapshot = await h.graph.aget_state(make_thread_config("ws-1", "conv-1"))
        original_idem = snapshot.values["selected_tool_call"].idem_key

        resp = await _post_decision(h.client, approval_id)
        assert resp.status_code == 202, resp.text
        body = resp.json()
        assert set(body.keys()) == {"job_id"}
        resume_job_id = body["job_id"]
        assert resume_job_id != paused_job_id
        await _wait_job_status(h.client, resume_job_id, JobStatus.DONE)

        ctx = WorkspaceContext(workspace_id="ws-1")
        stored_paused = await h.repo.get(ctx, paused_job_id)
        stored_resume = await h.repo.get(ctx, resume_job_id)
        assert stored_paused is not None and stored_paused.status is JobStatus.DONE
        assert stored_resume is not None and stored_resume.status is JobStatus.DONE
        assert stored_resume.job_type is JobType.RESUME
        assert stored_resume.request["approval_id"] == approval_id
        assert stored_resume.request["decision"] == "approved"
        assert stored_resume.request["approver_id"] == "mem_77"
        assert stored_resume.request["note"] == "Approved in console"

        assert len(h.connector.calls) == 1
        request, _ = h.connector.calls[0]
        assert request.idem_key == original_idem
        assert request.arguments["invoice_number"] == "INV-2210"
        assert h.executor.scopes[0].initiated_by == "mem_77"

        final_state = await h.graph.aget_state(make_thread_config("ws-1", "conv-1"))
        assert final_state.values["pending_approvals"][0].status is ApprovalStatus.APPROVED
        assert final_state.values["approved_by"] is None

        events = _events(h)
        required = [e for e in events if e.type == EventType.APPROVAL_REQUIRED]
        resolved = [e for e in events if e.type == EventType.APPROVAL_RESOLVED]
        assert len(required) == 1
        assert len(resolved) == 1
        assert resolved[0].data == {
            "approval_id": approval_id,
            "decision": "approved",
            "approver_id": "mem_77",
        }
        assert resolved[0].job_id == resume_job_id
        tool_completed = [e for e in events if e.type == EventType.TOOL_COMPLETED]
        assert tool_completed[0].data["initiated_by"] == "mem_77"
        assert tool_completed[0].job_id == resume_job_id
        finals = [e for e in events if e.type == EventType.MESSAGE_FINAL]
        assert finals[-1].job_id == resume_job_id
        assert "INV-2210" in finals[-1].data["text"]
        job_completed = [e for e in events if e.type == EventType.JOB_COMPLETED]
        assert [e.job_id for e in job_completed] == [resume_job_id]

        event_count = len(events)
        again = await _post_decision(h.client, approval_id)
        assert again.status_code == 404
        assert again.json() == {"detail": "approval_not_found"}
        assert len(h.connector.calls) == 1
        assert len(_events(h)) == event_count


@pytest.mark.asyncio
async def test_rejected_decision_executes_nothing_and_replies_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-rej")])
    async with _harness(monkeypatch, llm=llm) as h:
        _, approval_id = await _pause(h)
        resp = await _post_decision(
            h.client,
            approval_id,
            body=_decision_body(decision="rejected"),
        )
        assert resp.status_code == 202, resp.text
        resume_job_id = resp.json()["job_id"]
        await _wait_job_status(h.client, resume_job_id, JobStatus.DONE)

        assert h.connector.calls == []
        final_state = await h.graph.aget_state(make_thread_config("ws-1", "conv-1"))
        assert final_state.values["pending_approvals"][0].status is ApprovalStatus.REJECTED
        events = _events(h)
        resolved = [e for e in events if e.type == EventType.APPROVAL_RESOLVED]
        assert resolved[0].data["decision"] == "rejected"
        finals = [e for e in events if e.type == EventType.MESSAGE_FINAL]
        assert finals[-1].job_id == resume_job_id
        assert "rejected" in finals[-1].data["text"].casefold()
        job_completed = [e for e in events if e.type == EventType.JOB_COMPLETED]
        assert [e.job_id for e in job_completed] == [resume_job_id]


@pytest.mark.asyncio
async def test_expired_decision_fails_closed_over_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _MutableClock()
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-exp")])
    async with _harness(
        monkeypatch, llm=llm, clock=clock, approval_ttl_seconds=60.0
    ) as h:
        _, approval_id = await _pause(h)
        clock.now = _BASE_TIME + timedelta(seconds=61)
        resp = await _post_decision(h.client, approval_id)
        assert resp.status_code == 202, resp.text
        resume_job_id = resp.json()["job_id"]
        await _wait_job_status(h.client, resume_job_id, JobStatus.DONE)

        assert h.connector.calls == []
        final_state = await h.graph.aget_state(make_thread_config("ws-1", "conv-1"))
        assert final_state.values["pending_approvals"][0].status is ApprovalStatus.EXPIRED
        events = _events(h)
        resolved = [e for e in events if e.type == EventType.APPROVAL_RESOLVED]
        assert resolved[0].data["decision"] == "expired"
        finals = [e for e in events if e.type == EventType.MESSAGE_FINAL]
        assert finals[-1].job_id == resume_job_id
        assert "expired" in finals[-1].data["text"].casefold()
        job_completed = [e for e in events if e.type == EventType.JOB_COMPLETED]
        assert [e.job_id for e in job_completed] == [resume_job_id]


@pytest.mark.asyncio
async def test_revoked_decision_fails_closed_over_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-rev")])
    async with _harness(monkeypatch, llm=llm) as h:
        _, approval_id = await _pause(h)
        resp = await _post_decision(
            h.client,
            approval_id,
            body=_decision_body(
                agent_config=_strict_agent_config(("lookup_order", False))
            ),
        )
        assert resp.status_code == 202, resp.text
        resume_job_id = resp.json()["job_id"]
        await _wait_job_status(h.client, resume_job_id, JobStatus.DONE)

        assert h.connector.calls == []
        final_state = await h.graph.aget_state(make_thread_config("ws-1", "conv-1"))
        assert final_state.values["pending_approvals"][0].status is ApprovalStatus.REJECTED
        events = _events(h)
        resolved = [e for e in events if e.type == EventType.APPROVAL_RESOLVED]
        assert resolved[0].data["decision"] == "rejected"
        finals = [e for e in events if e.type == EventType.MESSAGE_FINAL]
        assert finals[-1].job_id == resume_job_id
        assert finals[-1].data["text"]
        job_completed = [e for e in events if e.type == EventType.JOB_COMPLETED]
        assert [e.job_id for e in job_completed] == [resume_job_id]


@pytest.mark.asyncio
async def test_unknown_and_cross_workspace_approvals_return_404_without_state_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-nf")])
    async with _harness(monkeypatch, llm=llm) as h:
        paused_job_id, approval_id = await _pause(h)
        before = await h.repo.get(WorkspaceContext(workspace_id="ws-1"), paused_job_id)
        assert before is not None
        before_events = _events(h)
        assert before_events

        unknown = await _post_decision(h.client, "apr_missing")
        assert unknown.status_code == 404
        assert unknown.json() == {"detail": "approval_not_found"}

        foreign = await _post_decision(h.client, approval_id, workspace_id="ws-other")
        assert foreign.status_code == 404
        assert foreign.json() == {"detail": "approval_not_found"}

        after = await h.repo.get(WorkspaceContext(workspace_id="ws-1"), paused_job_id)
        assert after is not None and after.status is JobStatus.WAITING_APPROVAL
        assert after.approval_id == approval_id
        assert all(job.job_type is not JobType.RESUME for job in h.repo._jobs.values())
        assert h.connector.calls == []
        assert _events(h) == before_events


@pytest.mark.asyncio
async def test_concurrent_duplicate_decision_returns_409_then_locks_and_unlocks_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-dup"),
            answer_step("Invoice INV-2210 has been sent."),
            answer_step("You're welcome."),
        ]
    )
    connector = _BlockingConnector()
    async with _harness(monkeypatch, llm=llm, connector=connector) as h:
        paused_job_id, approval_id = await _pause(h)

        first, second = await asyncio.gather(
            _post_decision(h.client, approval_id),
            _post_decision(h.client, approval_id),
        )
        responses = sorted((first, second), key=lambda r: r.status_code)
        assert responses[0].status_code == 202, responses[0].text
        resume_job_id = responses[0].json()["job_id"]
        assert responses[1].status_code == 409, responses[1].text
        assert responses[1].json() == {"job_id": resume_job_id}

        await asyncio.wait_for(connector.started.wait(), timeout=5.0)
        assert connector.attempts == 1

        busy_msg = await _post_message(
            h.client,
            idem_key="idem-while-resume",
            content="Following up while resume is running",
        )
        assert busy_msg.status_code == 409, busy_msg.text
        assert busy_msg.json() == {"job_id": resume_job_id}

        connector.release.set()
        await _wait_job_status(h.client, resume_job_id, JobStatus.DONE)
        await _drain(h)
        assert len(connector.calls) == 1
        assert connector.attempts == 1

        stored_paused = await h.repo.get(
            WorkspaceContext(workspace_id="ws-1"), paused_job_id
        )
        assert stored_paused is not None and stored_paused.status is JobStatus.DONE
        resume_jobs = [
            job for job in h.repo._jobs.values() if job.job_type is JobType.RESUME
        ]
        assert len(resume_jobs) == 1
        assert resume_jobs[0].job_id == resume_job_id
        assert resume_jobs[0].request["approver_id"] == "mem_77"
        assert resume_jobs[0].request["decision"] == "approved"
        resolved = [e for e in _events(h) if e.type == EventType.APPROVAL_RESOLVED]
        assert len(resolved) == 1

        stale = await _post_decision(h.client, approval_id)
        assert stale.status_code == 404
        assert stale.json() == {"detail": "approval_not_found"}

        next_msg = await _post_message(
            h.client,
            idem_key="idem-after-resume",
            content="Thanks!",
        )
        assert next_msg.status_code == 202, next_msg.text
        next_job_id = next_msg.json()["job_id"]
        await _wait_job_status(h.client, next_job_id, JobStatus.DONE)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_error", "expected_handoff"),
    [
        (
            ToolResult(
                status="failed",
                error=ToolError(
                    code="provider_error", message="QuickBooks down", retryable=False
                ),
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
async def test_approved_tool_failure_hands_off_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    tool_error: ToolResult,
    expected_handoff: HandoffReason,
) -> None:
    llm = ScriptedLLM([tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-fail")])
    connector = _RecordingConnector(result=tool_error)
    async with _harness(monkeypatch, llm=llm, connector=connector) as h:
        _, approval_id = await _pause(h)
        resp = await _post_decision(h.client, approval_id)
        assert resp.status_code == 202, resp.text
        resume_job_id = resp.json()["job_id"]
        await _wait_job_status(h.client, resume_job_id, JobStatus.DONE)

        assert len(connector.calls) == 1
        final_state = await h.graph.aget_state(make_thread_config("ws-1", "conv-1"))
        assert final_state.values["handoff"] is expected_handoff
        events = _events(h)
        handoffs = [e for e in events if e.type == EventType.HANDOFF_REQUESTED]
        assert handoffs and handoffs[0].data["reason"] == expected_handoff.value
        assert handoffs[0].job_id == resume_job_id
        tool_completed = [e for e in events if e.type == EventType.TOOL_COMPLETED]
        assert tool_completed[0].data["status"] == "failed"
        finals = [e for e in events if e.type == EventType.MESSAGE_FINAL]
        assert "INV-2210 has been sent" not in finals[-1].data["text"]
        job_completed = [e for e in events if e.type == EventType.JOB_COMPLETED]
        assert [e.job_id for e in job_completed] == [resume_job_id]


@pytest.mark.asyncio
async def test_auth_and_validation_failures_leave_approval_pending_and_resumable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-validate"),
            answer_step("Invoice INV-2210 has been sent."),
        ]
    )
    async with _harness(monkeypatch, llm=llm) as h:
        paused_job_id, approval_id = await _pause(h)
        before_events = _events(h)

        no_auth = await _post_decision(h.client, approval_id, headers={})
        assert no_auth.status_code == 401
        wrong_auth = await _post_decision(h.client, approval_id, token="wrong-token")
        assert wrong_auth.status_code == 401

        invalid_bodies = [
            _decision_body(decision="maybe"),
            _decision_body(decision="Approved"),
            _decision_body(approver_id="   "),
            _decision_body(note="x" * 2001),
            {k: v for k, v in _decision_body().items() if k != "decision"},
            {k: v for k, v in _decision_body().items() if k != "approver_id"},
            {k: v for k, v in _decision_body().items() if k != "agent_config"},
            _decision_body(agent_config=None),
            _decision_body(agent_config={}),
            _decision_body(
                agent_config={
                    "name": "n",
                    "instructions": {
                        "role": "r",
                        "language_constraints": "",
                        "response_format": "",
                    },
                    "tools": [],
                    "sub_agents": ["other_agent"],
                }
            ),
        ]
        for body in invalid_bodies:
            bad = await _post_decision(h.client, approval_id, body=body)
            assert bad.status_code == 422, bad.text

        blank_id = await _post_decision(h.client, "%20%20", body=_decision_body())
        assert blank_id.status_code == 400

        stored = await h.repo.get(WorkspaceContext(workspace_id="ws-1"), paused_job_id)
        assert stored is not None and stored.status is JobStatus.WAITING_APPROVAL
        assert all(job.job_type is not JobType.RESUME for job in h.repo._jobs.values())
        assert h.connector.calls == []
        assert _events(h) == before_events
        paused_state = await h.graph.aget_state(make_thread_config("ws-1", "conv-1"))
        assert paused_state.values["pending_approvals"][0].status is ApprovalStatus.PENDING

        corrected = await _post_decision(h.client, approval_id)
        assert corrected.status_code == 202, corrected.text
        resume_job_id = corrected.json()["job_id"]
        await _wait_job_status(h.client, resume_job_id, JobStatus.DONE)
        assert len(h.connector.calls) == 1


@pytest.mark.asyncio
async def test_message_during_resume_window_returns_active_resume_job_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-window"),
            answer_step("Invoice INV-2210 has been sent."),
        ]
    )
    async with _harness(monkeypatch, llm=llm) as h:
        paused_job_id, approval_id = await _pause(h)
        finalize_started = asyncio.Event()
        release_finalize = asyncio.Event()
        original_transition = h.repo.transition

        async def _gated_transition(ctx, job_id, to, *, error=None, approval_id=None):  # noqa: ANN001
            updated = await original_transition(
                ctx, job_id, to, error=error, approval_id=approval_id
            )
            if job_id == paused_job_id and to is JobStatus.DONE:
                finalize_started.set()
                await release_finalize.wait()
            return updated

        monkeypatch.setattr(h.repo, "transition", _gated_transition)
        decision_task = asyncio.create_task(_post_decision(h.client, approval_id))
        await asyncio.wait_for(finalize_started.wait(), timeout=5.0)

        resume_jobs = [j for j in h.repo._jobs.values() if j.job_type is JobType.RESUME]
        assert len(resume_jobs) == 1
        resume_job = resume_jobs[0]

        resp = await _post_message(
            h.client,
            idem_key="idem-window",
            content="Following up while the decision is being applied",
        )
        assert resp.status_code == 409, resp.text
        assert resp.json() == {"job_id": resume_job.job_id}

        release_finalize.set()
        decision_resp = await decision_task
        assert decision_resp.status_code == 202
        assert decision_resp.json() == {"job_id": resume_job.job_id}
        await _wait_job_status(h.client, resume_job.job_id, JobStatus.DONE)


@pytest.mark.asyncio
async def test_approver_whitespace_and_omitted_note_persists_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-trim"),
            answer_step("Invoice INV-2210 has been sent."),
        ]
    )
    async with _harness(monkeypatch, llm=llm) as h:
        _, approval_id = await _pause(h)
        body = {k: v for k, v in _decision_body(approver_id="  mem_77  ").items() if k != "note"}
        resp = await _post_decision(h.client, approval_id, body=body)
        assert resp.status_code == 202, resp.text
        resume_job_id = resp.json()["job_id"]
        await _wait_job_status(h.client, resume_job_id, JobStatus.DONE)

        stored = await h.repo.get(WorkspaceContext(workspace_id="ws-1"), resume_job_id)
        assert stored is not None
        assert stored.request["approver_id"] == "mem_77"
        assert stored.request["note"] is None
        assert h.executor.scopes[0].initiated_by == "mem_77"


@pytest.mark.asyncio
async def test_checkpoint_mismatch_returns_404_over_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = ScriptedLLM(
        [tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call-mismatch")]
    )
    async with _harness(monkeypatch, llm=llm) as h:
        paused_job_id, approval_id = await _pause(
            h, conversation_id="conv-mismatch", idem_key="idem-mismatch"
        )
        await h.graph.aupdate_state(
            make_thread_config("ws-1", "conv-mismatch"),
            {"active_approval_id": None},
        )
        before_events = _events(h, conversation_id="conv-mismatch")
        mismatch_resp = await _post_decision(h.client, approval_id)
        assert mismatch_resp.status_code == 404
        assert mismatch_resp.json() == {"detail": "approval_not_found"}
        assert _events(h, conversation_id="conv-mismatch") == before_events
        assert h.connector.calls == []
        stored = await h.repo.get(WorkspaceContext(workspace_id="ws-1"), paused_job_id)
        assert stored is not None and stored.status is JobStatus.WAITING_APPROVAL


@pytest.mark.asyncio
async def test_decision_returns_500_when_backend_token_is_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _harness(monkeypatch, llm=ScriptedLLM([]), token=None) as h:
        resp = await _post_decision(h.client, "apr_any")
        assert resp.status_code == 500
        assert "AUTH__BACKEND_IDENTITY_TOKEN" in resp.json()["detail"]

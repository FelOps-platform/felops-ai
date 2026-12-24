"""Live Postgres + mock Backend HTTP tests for approval decisions (Task 3.4).

These tests exercise the real FastAPI routes, Postgres checkpointer and jobs
repository, HTTP SSE event stream, and the mock Backend over HTTP with a scripted
LLM. They confirm AC-1..AC-4, AC-6, AC-7, AC-8 (service restart against durable
Postgres), and AC-9 deterministically wherever Postgres is reachable; AC-5
concurrent duplicate 409 is covered by the API/service unit suite.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from felops.app.container import Container, init_container, startup_container
from felops.app.settings import Settings
from felops.domain.agent import HandoffReason
from felops.domain.events import EventEnvelope, EventType
from felops.domain.job import JobStatus, JobType
from felops.domain.state import ApprovalStatus
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import make_thread_config
from felops.services.event_bus import EventBus
from tests.fakes.scripted_llm import ScriptedLLM, answer_step, raw_step
from tests.integration.test_jobs_live import (
    _TEST_AI_TOKEN,
    _TEST_BACKEND_TOKEN,
    _auth_headers,
    _build_test_app,
    _cleanup_workspaces,
    _fetch_job_row,
    _message_payload,
    _poll_job_status,
    _probe_postgres,
    _resolve_postgres_dsn,
    _run_mock_backend_server,
    _shutdown_container,
)

pytestmark = pytest.mark.live

_SEND_INVOICE_ARGS: dict[str, Any] = {
    "invoice_number": "INV-2210",
    "amount": 349.0,
    "recipient_email": "sara.ali@example.com",
    "order_number": "#1042",
}


def _send_invoice_plan_step() -> dict[str, Any]:
    return raw_step(
        json.dumps(
            {
                "steps": [
                    {
                        "step_id": "step_1",
                        "description": "Send invoice INV-2210",
                        "tool_id": "send_invoice",
                        "depends_on": [],
                        "arguments": _SEND_INVOICE_ARGS,
                    }
                ]
            }
        )
    )


def _build_settings(
    dsn: str,
    backend_url: str,
    *,
    approval_ttl_seconds: float = 86_400.0,
) -> Settings:
    return Settings(
        _env_file=None,
        database={"url": dsn, "checkpointer_backend": "postgres"},
        embedding={"url": None},
        vector={"url": None},
        tools={"approval_ttl_seconds": approval_ttl_seconds},
        router={"enabled": False},
        backend={"url": backend_url},
        auth={
            "ai_identity_token": _TEST_AI_TOKEN,
            "backend_identity_token": _TEST_BACKEND_TOKEN,
        },
    )


def _agent_config(tools: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return _message_payload(
        agent_id="agent-cfg",
        content="agent config",
        tools=list(tools),
    )["agent_config"]


def _decision_body(
    tools: Sequence[dict[str, Any]],
    *,
    decision: str = "approved",
    approver_id: str = "mem_live",
    note: str | None = "Approved in the live test",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "decision": decision,
        "approver_id": approver_id,
        "agent_config": _agent_config(tools),
    }
    if note is not None:
        body["note"] = note
    return body


async def _post_decision(
    client: httpx.AsyncClient,
    workspace_id: str,
    approval_id: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return await client.post(
        f"/workspaces/{workspace_id}/approvals/{approval_id}/decision",
        headers=_auth_headers() if headers is None else headers,
        json=body,
    )


async def _pause_turn(
    container: Container,
    client: httpx.AsyncClient,
    *,
    workspace_id: str,
    conversation_id: str,
    agent_id: str,
    idempotency_key: str,
    tools: Sequence[dict[str, Any]],
) -> tuple[str, str]:
    resp = await client.post(
        f"/workspaces/{workspace_id}/conversations/{conversation_id}/messages",
        headers={**_auth_headers(), "Idempotency-Key": idempotency_key},
        json=_message_payload(
            agent_id=agent_id,
            content="Please send invoice INV-2210 for 349 AED to sara.ali@example.com",
            tools=list(tools),
        ),
    )
    assert resp.status_code == 202, resp.text
    paused_job_id = resp.json()["job_id"]
    await _poll_job_status(
        client,
        workspace_id,
        paused_job_id,
        targets={JobStatus.WAITING_APPROVAL.value},
        headers=_auth_headers(),
        timeout_seconds=30.0,
    )
    if container.message_service._tasks:
        await asyncio.gather(*list(container.message_service._tasks))
    job = await container.jobs.get(WorkspaceContext(workspace_id=workspace_id), paused_job_id)
    assert job is not None
    assert job.status is JobStatus.WAITING_APPROVAL
    assert job.approval_id is not None
    paused_events = list(
        container.event_bus._history.get((workspace_id, conversation_id), ())
    )
    plan_events = [
        env
        for env in paused_events
        if env.type is EventType.PLAN_CREATED and env.job_id == paused_job_id
    ]
    assert len(plan_events) == 1
    assert plan_events[0].data["steps"] == [
        {
            "step_id": "step_1",
            "description": "Send invoice INV-2210",
            "tool_id": "send_invoice",
            "depends_on": [],
            "status": "pending",
        }
    ]
    return paused_job_id, job.approval_id


async def _wait_done(client: httpx.AsyncClient, workspace_id: str, job_id: str) -> None:
    status_value, _ = await _poll_job_status(
        client,
        workspace_id,
        job_id,
        targets={JobStatus.DONE.value, JobStatus.FAILED.value},
        headers=_auth_headers(),
        timeout_seconds=30.0,
    )
    assert status_value == JobStatus.DONE.value


def _current_seq(event_bus: EventBus, workspace_id: str, conversation_id: str) -> int:
    return int(event_bus._seq.get((workspace_id, conversation_id), 0))


async def _collect_until_final(
    event_bus: EventBus,
    workspace_id: str,
    conversation_id: str,
    *,
    after_seq: int = 0,
    timeout_seconds: float = 30.0,
) -> list[EventEnvelope]:
    collected: list[EventEnvelope] = []

    async def _drain() -> None:
        async for envelope in event_bus.subscribe(
            workspace_id,
            conversation_id,
            after_seq=after_seq,
            keepalive_seconds=0.05,
        ):
            if envelope is None:
                continue
            collected.append(envelope)
            if envelope.type is EventType.JOB_COMPLETED:
                return

    await asyncio.wait_for(_drain(), timeout=timeout_seconds)
    return collected


@asynccontextmanager
async def _event_watcher(
    event_bus: EventBus,
    workspace_id: str,
    conversation_id: str,
    *,
    after_seq: int = 0,
) -> AsyncIterator[asyncio.Task[list[EventEnvelope]]]:
    task = asyncio.create_task(
        _collect_until_final(
            event_bus,
            workspace_id,
            conversation_id,
            after_seq=after_seq,
        )
    )
    await asyncio.sleep(0)
    try:
        yield task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_live_http_approval_decision_pause_restart_execute_and_unlock() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    ws = f"ws-live-decision-{uuid.uuid4().hex[:8]}"
    conv = f"conv-live-decision-{uuid.uuid4().hex[:8]}"
    agent_id = f"agent-live-decision-{uuid.uuid4().hex[:8]}"
    ctx = WorkspaceContext(workspace_id=ws)
    tools = [{"tool_id": "send_invoice", "requires_approval": True}]

    container_1: Container | None = None
    container_2: Container | None = None
    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = _build_settings(dsn, backend_url)
            llm = ScriptedLLM(
                [
                    _send_invoice_plan_step(),
                    answer_step("Invoice INV-2210 has been sent to sara.ali@example.com."),
                ]
            )

            container_1 = init_container(settings, llm=llm)
            await startup_container(container_1)
            assert isinstance(container_1.checkpointer, AsyncPostgresSaver)
            assert container_1.jobs is not None
            assert container_1.planner is not None
            app_1 = _build_test_app(container_1)

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_1),
                base_url="http://testserver",
            ) as client_1:
                paused_job_id, approval_id = await _pause_turn(
                    container_1,
                    client_1,
                    workspace_id=ws,
                    conversation_id=conv,
                    agent_id=agent_id,
                    idempotency_key=f"idem-live-{uuid.uuid4().hex[:8]}",
                    tools=tools,
                )
                assert mock_app.state.mock_backend.tool_calls == []

                snapshot = await container_1.graph.aget_state(make_thread_config(ws, conv))
                assert snapshot.next == ("approval_gate",)
                original_idem_key = snapshot.values["selected_tool_call"].idem_key

                busy_resp = await client_1.post(
                    f"/workspaces/{ws}/conversations/{conv}/messages",
                    headers={
                        **_auth_headers(),
                        "Idempotency-Key": f"idem-busy-{uuid.uuid4().hex[:8]}",
                    },
                    json=_message_payload(
                        agent_id=agent_id,
                        content="Following up while approval is pending",
                        tools=tools,
                    ),
                )
                assert busy_resp.status_code == 409, busy_resp.text
                assert busy_resp.json() == {"job_id": paused_job_id}

                assert (
                    await _post_decision(
                        client_1,
                        ws,
                        approval_id,
                        _decision_body(tools),
                        headers={},
                    )
                ).status_code == 401
                assert (
                    await _post_decision(
                        client_1,
                        ws,
                        approval_id,
                        _decision_body(tools),
                        headers=_auth_headers("wrong-token"),
                    )
                ).status_code == 401
                for invalid_body in (
                    _decision_body(tools, decision="maybe"),
                    _decision_body(tools, approver_id="   "),
                    _decision_body(tools, note="x" * 2001),
                    {k: v for k, v in _decision_body(tools).items() if k != "agent_config"},
                ):
                    assert (
                        await _post_decision(client_1, ws, approval_id, invalid_body)
                    ).status_code == 422
                unknown = await _post_decision(
                    client_1, ws, "apr_live_missing", _decision_body(tools)
                )
                assert unknown.status_code == 404
                assert unknown.json() == {"detail": "approval_not_found"}
                foreign = await _post_decision(
                    client_1, "ws-live-other", approval_id, _decision_body(tools)
                )
                assert foreign.status_code == 404
                assert foreign.json() == {"detail": "approval_not_found"}

                still_paused = await container_1.jobs.get(ctx, paused_job_id)
                assert still_paused is not None
                assert still_paused.status is JobStatus.WAITING_APPROVAL
                assert mock_app.state.mock_backend.tool_calls == []

            # Simulated process restart: the paused run is durable in Postgres.
            await _shutdown_container(container_1)
            container_1 = None
            row_before = await _fetch_job_row(dsn, ws, paused_job_id)
            assert row_before is not None
            assert row_before["status"] == "waiting_approval"
            assert row_before["approval_id"] == approval_id
            assert row_before["finished_at"] is None

            container_2 = init_container(settings, llm=llm)
            await startup_container(container_2)
            assert isinstance(container_2.checkpointer, AsyncPostgresSaver)
            assert container_2.jobs is not None
            assert container_2.planner is not None
            app_2 = _build_test_app(container_2)

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_2),
                base_url="http://testserver",
            ) as client_2, _event_watcher(
                container_2.event_bus, ws, conv
            ) as events_task:
                resp = await _post_decision(
                    client_2,
                    ws,
                    approval_id,
                    _decision_body(tools, note="Approved after restart"),
                )
                assert resp.status_code == 202, resp.text
                assert set(resp.json().keys()) == {"job_id"}
                resume_job_id = resp.json()["job_id"]
                assert resume_job_id != paused_job_id

                await _wait_done(client_2, ws, resume_job_id)
                events = await asyncio.wait_for(events_task, timeout=30.0)

                assert not any(
                    env.type is EventType.APPROVAL_REQUIRED for env in events
                )
                assert not any(
                    env.type is EventType.PLAN_CREATED for env in events
                )
                resolved = [
                    env for env in events if env.type is EventType.APPROVAL_RESOLVED
                ]
                assert len(resolved) == 1
                assert resolved[0].job_id == resume_job_id
                assert resolved[0].data == {
                    "approval_id": approval_id,
                    "decision": "approved",
                    "approver_id": "mem_live",
                }
                completed = [
                    env for env in events if env.type is EventType.TOOL_COMPLETED
                ]
                assert len(completed) == 1
                assert completed[0].job_id == resume_job_id
                assert completed[0].data["status"] == "succeeded"
                assert completed[0].data["initiated_by"] == "mem_live"
                finals = [
                    env for env in events if env.type is EventType.MESSAGE_FINAL
                ]
                assert finals[-1].job_id == resume_job_id
                assert "INV-2210" in finals[-1].data["text"]
                job_completed = [
                    env for env in events if env.type is EventType.JOB_COMPLETED
                ]
                assert len(job_completed) == 1
                assert job_completed[0].job_id == resume_job_id

                calls = mock_app.state.mock_backend.tool_calls
                assert len(calls) == 1
                assert calls[0]["workspace_id"] == ws
                assert calls[0]["toolId"] == "send_invoice"
                assert calls[0]["arguments"]["invoice_number"] == "INV-2210"
                assert calls[0]["idempotencyKey"] == original_idem_key

                paused_row = await _fetch_job_row(dsn, ws, paused_job_id)
                assert paused_row is not None
                assert paused_row["status"] == "done"
                assert paused_row["finished_at"] is not None
                resume_row = await _fetch_job_row(dsn, ws, resume_job_id)
                assert resume_row is not None
                assert resume_row["job_type"] == JobType.RESUME.value
                assert resume_row["status"] == "done"
                assert resume_row["finished_at"] is not None
                assert resume_row["request"]["approval_id"] == approval_id
                assert resume_row["request"]["decision"] == "approved"
                assert resume_row["request"]["approver_id"] == "mem_live"
                assert resume_row["request"]["note"] == "Approved after restart"

                restarted_state = await container_2.graph.aget_state(
                    make_thread_config(ws, conv)
                )
                assert restarted_state.values["pending_approvals"][0].status is (
                    ApprovalStatus.APPROVED
                )

                # AC-5 after completion: the decided approval is gone (404), no re-run.
                stale = await _post_decision(
                    client_2, ws, approval_id, _decision_body(tools)
                )
                assert stale.status_code == 404
                assert stale.json() == {"detail": "approval_not_found"}
                assert len(mock_app.state.mock_backend.tool_calls) == 1

                # AC-9: the conversation unlocks after the resume reaches a terminal state.
                next_resp = await client_2.post(
                    f"/workspaces/{ws}/conversations/{conv}/messages",
                    headers={
                        **_auth_headers(),
                        "Idempotency-Key": f"idem-next-{uuid.uuid4().hex[:8]}",
                    },
                    json=_message_payload(
                        agent_id=agent_id,
                        content="Thanks!",
                        tools=tools,
                    ),
                )
                assert next_resp.status_code == 202, next_resp.text
                await _wait_done(client_2, ws, next_resp.json()["job_id"])
                assert len(mock_app.state.mock_backend.tool_calls) == 1
                assert len(llm.requests) == 2
                assert llm._steps == []

                # Confirm the HTTP SSE endpoint replays the resume events cleanly.
                async def _read_sse_replay() -> list[dict[str, Any]]:
                    items: list[dict[str, Any]] = []
                    async with client_2.stream(
                        "GET",
                        f"/workspaces/{ws}/conversations/{conv}/events",
                        headers=_auth_headers(),
                    ) as sse_resp:
                        assert sse_resp.status_code == 200
                        async for line in sse_resp.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            payload = json.loads(line.removeprefix("data: "))
                            items.append(payload)
                            if (
                                payload.get("type") == EventType.JOB_COMPLETED.value
                                and payload.get("job_id") == resume_job_id
                            ):
                                break
                    return items

                sse_task = asyncio.create_task(_read_sse_replay())
                for _ in range(200):
                    if container_2.event_bus._subscribers.get((ws, conv)):
                        break
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.05)
                await container_2.event_bus.close()
                sse_events = await asyncio.wait_for(sse_task, timeout=10.0)
                assert any(
                    ev.get("type") == EventType.APPROVAL_RESOLVED.value
                    and ev.get("job_id") == resume_job_id
                    for ev in sse_events
                )
    finally:
        await _shutdown_container(container_1)
        await _shutdown_container(container_2)
        await _cleanup_workspaces(dsn, [ws])


@pytest.mark.asyncio
async def test_live_http_approval_decision_rejected_revoked_expired_and_tool_failure() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    ws_rejected = f"ws-live-reject-{uuid.uuid4().hex[:8]}"
    ws_revoked = f"ws-live-revoke-{uuid.uuid4().hex[:8]}"
    ws_expired = f"ws-live-expire-{uuid.uuid4().hex[:8]}"
    ws_failure = f"ws-live-fail-{uuid.uuid4().hex[:8]}"
    tools = [{"tool_id": "send_invoice", "requires_approval": True}]

    container: Container | None = None
    expired_container: Container | None = None
    try:
        async with _run_mock_backend_server(
            disconnected_connectors={ws_failure: ["quickbooks"]},
        ) as (mock_app, backend_url):
            settings = _build_settings(dsn, backend_url)
            llm = ScriptedLLM(
                [
                    _send_invoice_plan_step(),
                    _send_invoice_plan_step(),
                    _send_invoice_plan_step(),
                ]
            )
            container = init_container(settings, llm=llm)
            await startup_container(container)
            assert container.jobs is not None
            assert container.planner is not None
            app = _build_test_app(container)

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                # AC-2: rejection executes nothing and replies that the action stopped.
                _, approval_rej = await _pause_turn(
                    container,
                    client,
                    workspace_id=ws_rejected,
                    conversation_id="conv-rej",
                    agent_id="agent-rej",
                    idempotency_key="idem-rej",
                    tools=tools,
                )
                calls_before = len(mock_app.state.mock_backend.tool_calls)
                async with _event_watcher(
                    container.event_bus,
                    ws_rejected,
                    "conv-rej",
                    after_seq=_current_seq(container.event_bus, ws_rejected, "conv-rej"),
                ) as events_task:
                    resp = await _post_decision(
                        client,
                        ws_rejected,
                        approval_rej,
                        _decision_body(tools, decision="rejected"),
                    )
                    assert resp.status_code == 202, resp.text
                    resume_job_id = resp.json()["job_id"]
                    await _wait_done(client, ws_rejected, resume_job_id)
                    events = await asyncio.wait_for(events_task, timeout=30.0)
                assert len(mock_app.state.mock_backend.tool_calls) == calls_before
                resolved = [
                    env
                    for env in events
                    if env.type is EventType.APPROVAL_RESOLVED
                    and env.job_id == resume_job_id
                ]
                assert len(resolved) == 1
                assert resolved[0].data["decision"] == "rejected"
                assert not any(
                    env.type is EventType.TOOL_COMPLETED for env in events
                )
                finals = [
                    env
                    for env in events
                    if env.type is EventType.MESSAGE_FINAL and env.job_id == resume_job_id
                ]
                assert finals and finals[-1].data["text"]
                assert any(
                    env.type is EventType.JOB_COMPLETED and env.job_id == resume_job_id
                    for env in events
                )
                state_rej = await container.graph.aget_state(
                    make_thread_config(ws_rejected, "conv-rej")
                )
                assert state_rej.values["pending_approvals"][0].status is (
                    ApprovalStatus.REJECTED
                )

                # AC-3 revoked: removing the tool from agent_config fails closed.
                _, approval_rev = await _pause_turn(
                    container,
                    client,
                    workspace_id=ws_revoked,
                    conversation_id="conv-rev",
                    agent_id="agent-rev",
                    idempotency_key="idem-rev",
                    tools=tools,
                )
                async with _event_watcher(
                    container.event_bus,
                    ws_revoked,
                    "conv-rev",
                    after_seq=_current_seq(container.event_bus, ws_revoked, "conv-rev"),
                ) as events_task:
                    resp = await _post_decision(
                        client,
                        ws_revoked,
                        approval_rev,
                        _decision_body(
                            [{"tool_id": "lookup_order", "requires_approval": False}]
                        ),
                    )
                    assert resp.status_code == 202, resp.text
                    resume_job_id = resp.json()["job_id"]
                    await _wait_done(client, ws_revoked, resume_job_id)
                    events = await asyncio.wait_for(events_task, timeout=30.0)
                assert len(mock_app.state.mock_backend.tool_calls) == calls_before
                resolved = [
                    env for env in events if env.type is EventType.APPROVAL_RESOLVED
                ]
                assert resolved[0].data["decision"] == "rejected"
                state_rev = await container.graph.aget_state(
                    make_thread_config(ws_revoked, "conv-rev")
                )
                assert state_rev.values["pending_approvals"][0].status is (
                    ApprovalStatus.REJECTED
                )

                # AC-6: post-approval connector failure hands off, never claims success.
                _, approval_fail = await _pause_turn(
                    container,
                    client,
                    workspace_id=ws_failure,
                    conversation_id="conv-fail",
                    agent_id="agent-fail",
                    idempotency_key="idem-fail",
                    tools=tools,
                )
                async with _event_watcher(
                    container.event_bus,
                    ws_failure,
                    "conv-fail",
                    after_seq=_current_seq(container.event_bus, ws_failure, "conv-fail"),
                ) as events_task:
                    resp = await _post_decision(
                        client, ws_failure, approval_fail, _decision_body(tools)
                    )
                    assert resp.status_code == 202, resp.text
                    resume_job_id = resp.json()["job_id"]
                    await _wait_done(client, ws_failure, resume_job_id)
                    events = await asyncio.wait_for(events_task, timeout=30.0)
                calls = mock_app.state.mock_backend.tool_calls
                assert len(calls) == calls_before + 1
                assert calls[-1]["workspace_id"] == ws_failure
                assert not any(
                    env.type is EventType.PLAN_CREATED for env in events
                )
                completed = [
                    env for env in events if env.type is EventType.TOOL_COMPLETED
                ]
                assert completed[-1].data["status"] == "failed"
                handoffs = [
                    env for env in events if env.type is EventType.HANDOFF_REQUESTED
                ]
                assert handoffs[-1].data["reason"] == "connector_not_connected"
                finals = [
                    env
                    for env in events
                    if env.type is EventType.MESSAGE_FINAL and env.job_id == resume_job_id
                ]
                assert finals and "has been sent" not in finals[-1].data["text"].casefold()
                state_fail = await container.graph.aget_state(
                    make_thread_config(ws_failure, "conv-fail")
                )
                assert (
                    HandoffReason(state_fail.values["handoff"])
                    is HandoffReason.CONNECTOR_NOT_CONNECTED
                )
                assert state_fail.values["plan"] is not None
                assert state_fail.values["plan"].has_failed_step()

                row_fail = await _fetch_job_row(dsn, ws_failure, resume_job_id)
                assert row_fail is not None
                assert row_fail["status"] == "done"

            assert len(llm.requests) == 3
            assert llm._steps == []
            await _shutdown_container(container)
            container = None

            # AC-3 expired: a decision at or after expiry fails closed.
            expired_settings = _build_settings(
                dsn, backend_url, approval_ttl_seconds=0.2
            )
            expired_llm = ScriptedLLM([_send_invoice_plan_step()])
            expired_container = init_container(expired_settings, llm=expired_llm)
            await startup_container(expired_container)
            assert expired_container.jobs is not None
            assert expired_container.planner is not None
            expired_app = _build_test_app(expired_container)

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=expired_app),
                base_url="http://testserver",
            ) as client:
                _, approval_exp = await _pause_turn(
                    expired_container,
                    client,
                    workspace_id=ws_expired,
                    conversation_id="conv-exp",
                    agent_id="agent-exp",
                    idempotency_key="idem-exp",
                    tools=tools,
                )
                paused_state = await expired_container.graph.aget_state(
                    make_thread_config(ws_expired, "conv-exp")
                )
                expires_at = paused_state.values["pending_approvals"][0].expires_at
                deadline = asyncio.get_running_loop().time() + 5.0
                while datetime.now(timezone.utc) <= expires_at:
                    if asyncio.get_running_loop().time() >= deadline:
                        raise AssertionError("Approval did not expire before deadline")
                    await asyncio.sleep(0.05)
                calls_before = len(mock_app.state.mock_backend.tool_calls)
                async with _event_watcher(
                    expired_container.event_bus,
                    ws_expired,
                    "conv-exp",
                    after_seq=_current_seq(
                        expired_container.event_bus, ws_expired, "conv-exp"
                    ),
                ) as events_task:
                    resp = await _post_decision(
                        client, ws_expired, approval_exp, _decision_body(tools)
                    )
                    assert resp.status_code == 202, resp.text
                    resume_job_id = resp.json()["job_id"]
                    await _wait_done(client, ws_expired, resume_job_id)
                    events = await asyncio.wait_for(events_task, timeout=30.0)
                assert len(mock_app.state.mock_backend.tool_calls) == calls_before
                resolved = [
                    env for env in events if env.type is EventType.APPROVAL_RESOLVED
                ]
                assert resolved[0].data["decision"] == "expired"
                state_exp = await expired_container.graph.aget_state(
                    make_thread_config(ws_expired, "conv-exp")
                )
                assert state_exp.values["pending_approvals"][0].status is (
                    ApprovalStatus.EXPIRED
                )
    finally:
        await _shutdown_container(container)
        await _shutdown_container(expired_container)
        await _cleanup_workspaces(
            dsn, [ws_rejected, ws_revoked, ws_expired, ws_failure]
        )


@pytest.mark.asyncio
async def test_live_http_approval_decision_post_approval_provider_error_handoff() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    ws_provider = f"ws-live-provider-fail-{uuid.uuid4().hex[:8]}"
    conv = "conv-provider-fail"
    agent_id = "agent-provider-fail"
    tools = [{"tool_id": "send_invoice", "requires_approval": True}]

    container: Container | None = None
    try:
        async with _run_mock_backend_server(
            failures={
                "send_invoice": {
                    "code": "provider_error",
                    "message": "QuickBooks did not respond after retries.",
                    "retryable": False,
                }
            },
        ) as (mock_app, backend_url):
            settings = _build_settings(dsn, backend_url)
            llm = ScriptedLLM([_send_invoice_plan_step()])
            container = init_container(settings, llm=llm)
            await startup_container(container)
            assert isinstance(container.checkpointer, AsyncPostgresSaver)
            assert container.jobs is not None
            assert container.planner is not None
            app = _build_test_app(container)

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                paused_job_id, approval_id = await _pause_turn(
                    container,
                    client,
                    workspace_id=ws_provider,
                    conversation_id=conv,
                    agent_id=agent_id,
                    idempotency_key=f"idem-provider-fail-{uuid.uuid4().hex[:8]}",
                    tools=tools,
                )
                assert mock_app.state.mock_backend.tool_calls == []

                async with _event_watcher(
                    container.event_bus,
                    ws_provider,
                    conv,
                    after_seq=_current_seq(container.event_bus, ws_provider, conv),
                ) as events_task:
                    resp = await _post_decision(
                        client, ws_provider, approval_id, _decision_body(tools)
                    )
                    assert resp.status_code == 202, resp.text
                    resume_job_id = resp.json()["job_id"]
                    await _wait_done(client, ws_provider, resume_job_id)
                    events = await asyncio.wait_for(events_task, timeout=30.0)

                calls = mock_app.state.mock_backend.tool_calls
                assert len(calls) == 1
                assert calls[0]["workspace_id"] == ws_provider
                assert calls[0]["toolId"] == "send_invoice"

                resolved = [
                    env
                    for env in events
                    if env.type is EventType.APPROVAL_RESOLVED
                    and env.job_id == resume_job_id
                ]
                assert len(resolved) == 1
                assert resolved[0].data["decision"] == "approved"

                completed = [
                    env
                    for env in events
                    if env.type is EventType.TOOL_COMPLETED
                    and env.job_id == resume_job_id
                ]
                assert len(completed) == 1
                assert completed[0].data["status"] == "failed"

                handoffs = [
                    env
                    for env in events
                    if env.type is EventType.HANDOFF_REQUESTED
                    and env.job_id == resume_job_id
                ]
                assert len(handoffs) == 1
                assert handoffs[0].data["reason"] == "tool_failed"

                assert not any(
                    env.type is EventType.PLAN_CREATED for env in events
                )

                finals = [
                    env
                    for env in events
                    if env.type is EventType.MESSAGE_FINAL
                    and env.job_id == resume_job_id
                ]
                assert finals
                final_text = finals[-1].data["text"]
                assert final_text
                assert "has been sent" not in final_text.casefold()
                assert "invoice inv-2210" not in final_text.casefold()

                job_completed = [
                    env
                    for env in events
                    if env.type is EventType.JOB_COMPLETED
                    and env.job_id == resume_job_id
                ]
                assert len(job_completed) == 1

                state = await container.graph.aget_state(
                    make_thread_config(ws_provider, conv)
                )
                assert HandoffReason(state.values["handoff"]) is HandoffReason.TOOL_FAILED
                assert state.values["plan"] is not None
                assert state.values["plan"].has_failed_step()
                assert state.values["plan"].steps[0].status == "failed"
                assert state.values["pending_approvals"][0].status is (
                    ApprovalStatus.APPROVED
                )
                assert len(llm.requests) == 1
                assert llm._steps == []

                paused_row = await _fetch_job_row(dsn, ws_provider, paused_job_id)
                assert paused_row is not None
                assert paused_row["status"] == "done"
                assert paused_row["finished_at"] is not None
                resume_row = await _fetch_job_row(dsn, ws_provider, resume_job_id)
                assert resume_row is not None
                assert resume_row["status"] == "done"
                assert resume_row["finished_at"] is not None
    finally:
        await _shutdown_container(container)
        await _cleanup_workspaces(dsn, [ws_provider])

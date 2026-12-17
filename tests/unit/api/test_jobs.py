"""HTTP API tests for GET /workspaces/{workspace_id}/jobs/{job_id}, lifecycle, and wiring."""

from __future__ import annotations

import asyncio
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Interrupt
from tests.fakes.jobs import InMemoryJobRepository

from felops.adapters.postgres.jobs import PostgresJobRepository
from felops.api.main import app
from felops.app.container import init_container
from felops.app.settings import DatabaseSettings, Settings
from felops.domain.events import EventType
from felops.domain.job import JobStatus, JobType
from felops.domain.state import TraceEvent
from felops.domain.workspace import WorkspaceContext
from felops.services.message_service import MessageService


def _valid_payload(**overrides) -> dict:
    payload = {
        "agent_id": "agent-1",
        "channel": "widget",
        "sender": {"id": "cus_123", "name": "Sara Ali"},
        "content": "Where is my order?",
        "locale": "en",
        "agent_config": {
            "name": "Customer Experience",
            "instructions": {
                "role": "Help customers.",
                "language_constraints": "",
                "response_format": "",
            },
            "tools": [],
        },
    }
    payload.update(overrides)
    return payload


@pytest.fixture(autouse=True)
def _isolate_database_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.startswith("DATABASE__"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "test-backend-token")
    with TestClient(app) as c:
        yield c


def _auth_headers(token: str = "test-backend-token") -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_get_job_returns_exact_status_shape_and_follows_transitions(
    client: TestClient,
) -> None:
    repo = InMemoryJobRepository()
    container = app.state.container
    original_jobs = container.jobs
    container.jobs = repo
    ctx = WorkspaceContext(workspace_id="ws-a")

    try:
        job, _ = asyncio.run(
            repo.create(
                ctx,
                job_type=JobType.INTERACTIVE,
                conversation_id="conv-1",
                agent_id="agent-1",
                request={},
                idempotency_key="k1",
            )
        )

        resp = client.get(f"/workspaces/ws-a/jobs/{job.job_id}", headers=_auth_headers())
        assert resp.status_code == 200
        assert resp.json() == {"status": "queued"}

        asyncio.run(repo.transition(ctx, job.job_id, JobStatus.RUNNING))
        resp_run = client.get(f"/workspaces/ws-a/jobs/{job.job_id}", headers=_auth_headers())
        assert resp_run.json() == {"status": "running"}

        asyncio.run(
            repo.transition(ctx, job.job_id, JobStatus.WAITING_APPROVAL, approval_id="apr_1")
        )
        resp_wait = client.get(f"/workspaces/ws-a/jobs/{job.job_id}", headers=_auth_headers())
        assert resp_wait.json() == {"status": "waiting_approval"}

        asyncio.run(repo.transition(ctx, job.job_id, JobStatus.DONE))
        resp_done = client.get(f"/workspaces/ws-a/jobs/{job.job_id}", headers=_auth_headers())
        assert resp_done.json() == {"status": "done"}

        job2, _ = asyncio.run(
            repo.create(
                ctx,
                job_type=JobType.INTERACTIVE,
                conversation_id="conv-1",
                agent_id="agent-1",
                request={},
                idempotency_key="k2",
            )
        )
        asyncio.run(repo.transition(ctx, job2.job_id, JobStatus.RUNNING))
        asyncio.run(repo.transition(ctx, job2.job_id, JobStatus.FAILED, error="boom"))
        resp_fail = client.get(f"/workspaces/ws-a/jobs/{job2.job_id}", headers=_auth_headers())
        assert resp_fail.json() == {"status": "failed"}
    finally:
        container.jobs = original_jobs


def test_get_job_unknown_non_uuid_or_other_workspace_returns_404(client: TestClient) -> None:
    repo = InMemoryJobRepository()
    container = app.state.container
    original_jobs = container.jobs
    container.jobs = repo
    ctx_a = WorkspaceContext(workspace_id="ws-a")

    try:
        job, _ = asyncio.run(
            repo.create(
                ctx_a,
                job_type=JobType.INTERACTIVE,
                conversation_id="conv-1",
                agent_id="agent-1",
                request={},
                idempotency_key="k1",
            )
        )

        resp_missing = client.get(f"/workspaces/ws-a/jobs/{uuid4()}", headers=_auth_headers())
        assert resp_missing.status_code == 404
        assert resp_missing.json()["detail"] == "job_not_found"

        resp_non_uuid = client.get("/workspaces/ws-a/jobs/not-a-uuid", headers=_auth_headers())
        assert resp_non_uuid.status_code == 404
        assert resp_non_uuid.json()["detail"] == "job_not_found"

        resp_other = client.get(f"/workspaces/ws-b/jobs/{job.job_id}", headers=_auth_headers())
        assert resp_other.status_code == 404
    finally:
        container.jobs = original_jobs


def test_get_job_invalid_workspace_and_blank_job_id_return_400(client: TestClient) -> None:
    resp_ws = client.get(f"/workspaces/ws%3Abad/jobs/{uuid4()}", headers=_auth_headers())
    assert resp_ws.status_code == 400

    resp_job = client.get("/workspaces/ws-a/jobs/%20%20%20", headers=_auth_headers())
    assert resp_job.status_code == 400


def test_get_job_requires_valid_bearer_token(client: TestClient) -> None:
    job_id = uuid4()
    assert client.get(f"/workspaces/ws-a/jobs/{job_id}").status_code == 401
    assert (
        client.get(
            f"/workspaces/ws-a/jobs/{job_id}",
            headers=_auth_headers("wrong-token"),
        ).status_code
        == 401
    )


class _CountingBlockingGraph:
    def __init__(self, gate: threading.Event) -> None:
        self.calls = 0
        self._gate = gate

    async def astream(self, *args, **kwargs):
        self.calls += 1
        await asyncio.to_thread(self._gate.wait, 5.0)
        if False:
            yield {}


def test_messages_idempotency_runs_once_and_busy_returns_409_with_job_id(
    client: TestClient,
) -> None:
    gate = threading.Event()
    graph = _CountingBlockingGraph(gate)
    repo = InMemoryJobRepository()
    container = app.state.container
    original_service = container.message_service
    original_jobs = container.jobs
    container.jobs = repo
    container.message_service = MessageService(graph, jobs=repo)

    url = "/workspaces/ws-1/conversations/conv-1/messages"
    try:
        r1 = client.post(
            url,
            headers={**_auth_headers(), "Idempotency-Key": "idem-1"},
            json=_valid_payload(),
        )
        r_dup = client.post(
            url,
            headers={**_auth_headers(), "Idempotency-Key": "idem-1"},
            json=_valid_payload(content="Changed body"),
        )
        r_busy = client.post(
            url,
            headers={**_auth_headers(), "Idempotency-Key": "idem-2"},
            json=_valid_payload(),
        )

        assert r1.status_code == 202
        assert r_dup.status_code == 202
        assert r_dup.json()["job_id"] == r1.json()["job_id"]
        assert r_busy.status_code == 409
        assert r_busy.json() == {"job_id": r1.json()["job_id"]}
        assert graph.calls == 1
    finally:
        gate.set()
        container.message_service = original_service
        container.jobs = original_jobs


def test_post_message_to_get_job_reaches_done(client: TestClient) -> None:
    url = "/workspaces/ws-e2e/conversations/conv-done/messages"
    post_resp = client.post(
        url,
        headers={**_auth_headers(), "Idempotency-Key": "idem-done-1"},
        json=_valid_payload(),
    )
    assert post_resp.status_code == 202
    job_id = post_resp.json()["job_id"]

    status_value = None
    for _ in range(200):
        get_resp = client.get(f"/workspaces/ws-e2e/jobs/{job_id}", headers=_auth_headers())
        assert get_resp.status_code == 200
        status_value = get_resp.json()["status"]
        if status_value == "done":
            break
        time.sleep(0.01)
    assert status_value == "done"


class _InterruptingGraph:
    async def astream(self, *args, **kwargs):
        yield (
            "updates",
            {
                "approval_request": {
                    "execution_trace": [
                        TraceEvent(
                            event_type=EventType.APPROVAL_REQUIRED.value,
                            data={"approval_id": "apr_http_1", "action": "send_invoice"},
                        ),
                        TraceEvent(
                            event_type=EventType.MESSAGE_FINAL.value,
                            data={"text": "Approval required."},
                        ),
                    ]
                }
            },
        )
        yield (
            "updates",
            {"__interrupt__": (Interrupt(value={"approval_id": "apr_http_1"}, id="int-http"),)},
        )


def test_post_message_to_get_job_waiting_approval_and_blocks_followup_with_409_job_id(
    client: TestClient,
) -> None:
    repo = InMemoryJobRepository()
    container = app.state.container
    original_service = container.message_service
    original_jobs = container.jobs
    container.jobs = repo
    container.message_service = MessageService(_InterruptingGraph(), jobs=repo)

    url = "/workspaces/ws-apr/conversations/conv-apr/messages"
    try:
        post_resp = client.post(
            url,
            headers={**_auth_headers(), "Idempotency-Key": "idem-apr-1"},
            json=_valid_payload(),
        )
        assert post_resp.status_code == 202
        job_id = post_resp.json()["job_id"]

        status_value = None
        for _ in range(200):
            get_resp = client.get(f"/workspaces/ws-apr/jobs/{job_id}", headers=_auth_headers())
            assert get_resp.status_code == 200
            status_value = get_resp.json()["status"]
            if status_value == "waiting_approval":
                break
            time.sleep(0.01)
        assert status_value == "waiting_approval"

        followup_resp = client.post(
            url,
            headers={**_auth_headers(), "Idempotency-Key": "idem-apr-2"},
            json=_valid_payload(content="Hello again"),
        )
        assert followup_resp.status_code == 409
        assert followup_resp.json() == {"job_id": job_id}
    finally:
        container.message_service = original_service
        container.jobs = original_jobs


def test_init_container_wires_job_repository_by_config() -> None:
    settings_mem = Settings(
        _env_file=None,
        database=DatabaseSettings(checkpointer_backend="memory"),
    )
    mem_container = init_container(settings=settings_mem)
    assert isinstance(mem_container.jobs, InMemoryJobRepository)
    assert mem_container.message_service._jobs is mem_container.jobs

    fake_pool = MagicMock()
    pg_container = init_container(
        settings=settings_mem,
        checkpointer=InMemorySaver(),
        postgres=fake_pool,
    )
    assert isinstance(pg_container.jobs, PostgresJobRepository)
    assert pg_container.message_service._jobs is pg_container.jobs

    custom_repo = InMemoryJobRepository()
    custom_container = init_container(
        settings=settings_mem,
        checkpointer=InMemorySaver(),
        postgres=fake_pool,
        jobs=custom_repo,
    )
    assert custom_container.jobs is custom_repo
    assert custom_container.message_service._jobs is custom_repo

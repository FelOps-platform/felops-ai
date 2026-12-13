"""HTTP API tests for GET /workspaces/{workspace_id}/jobs/{job_id} and job lifecycle."""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from tests.fakes.jobs import InMemoryJobRepository

from felops.api.main import app
from felops.domain.job import JobStatus, JobType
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
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "test-backend-token")
    with TestClient(app) as c:
        yield c


def _auth_headers(token: str = "test-backend-token") -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.asyncio
async def test_get_job_returns_exact_status_shape_and_follows_transitions(
    client: TestClient,
) -> None:
    repo = InMemoryJobRepository()
    app.state.container.jobs = repo
    ctx = WorkspaceContext(workspace_id="ws-a")
    job, _ = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )

    resp = client.get(f"/workspaces/ws-a/jobs/{job.job_id}", headers=_auth_headers())
    assert resp.status_code == 200
    assert resp.json() == {"status": "queued"}

    await repo.transition(ctx, job.job_id, JobStatus.RUNNING)
    assert client.get(f"/workspaces/ws-a/jobs/{job.job_id}", headers=_auth_headers()).json() == {
        "status": "running"
    }

    await repo.transition(ctx, job.job_id, JobStatus.WAITING_APPROVAL, approval_id="apr_1")
    assert client.get(f"/workspaces/ws-a/jobs/{job.job_id}", headers=_auth_headers()).json() == {
        "status": "waiting_approval"
    }

    await repo.transition(ctx, job.job_id, JobStatus.DONE)
    assert client.get(f"/workspaces/ws-a/jobs/{job.job_id}", headers=_auth_headers()).json() == {
        "status": "done"
    }

    job2, _ = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k2",
    )
    await repo.transition(ctx, job2.job_id, JobStatus.RUNNING)
    await repo.transition(ctx, job2.job_id, JobStatus.FAILED, error="boom")
    assert client.get(f"/workspaces/ws-a/jobs/{job2.job_id}", headers=_auth_headers()).json() == {
        "status": "failed"
    }


@pytest.mark.asyncio
async def test_get_job_unknown_or_other_workspace_returns_404(client: TestClient) -> None:
    repo = InMemoryJobRepository()
    app.state.container.jobs = repo
    ctx_a = WorkspaceContext(workspace_id="ws-a")
    job, _ = await repo.create(
        ctx_a,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )

    resp_missing = client.get(f"/workspaces/ws-a/jobs/{uuid4()}", headers=_auth_headers())
    assert resp_missing.status_code == 404
    resp_other = client.get(f"/workspaces/ws-b/jobs/{job.job_id}", headers=_auth_headers())
    assert resp_other.status_code == 404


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

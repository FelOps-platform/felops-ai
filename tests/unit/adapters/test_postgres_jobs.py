"""Offline unit tests for PostgresJobRepository SQL wiring and error mapping."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from psycopg.errors import UniqueViolation

from felops.adapters.postgres.jobs import PostgresJobRepository
from felops.domain.job import ActiveJobExists, DuplicateApprovalId, JobStatus, JobType
from felops.domain.workspace import WorkspaceContext


class _FakeUniqueViolation(UniqueViolation):
    def __init__(self, constraint_name: str | None) -> None:
        super().__init__(f"unique violation: {constraint_name}")
        self._fake_diag = SimpleNamespace(constraint_name=constraint_name)

    @property
    def diag(self) -> Any:
        return self._fake_diag


class _FakeCursor:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn
        self._row: dict[str, Any] | None = None
        self.rowcount = 0

    async def __aenter__(self) -> _FakeCursor:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, query: str, params: dict[str, Any] | None = None) -> None:
        self._conn.calls.append((query, params, self._conn.in_tx))
        self.rowcount, self._row = self._conn.dispatch(query, params or {})

    async def fetchone(self) -> dict[str, Any] | None:
        return self._row


class _FakeConn:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.in_tx = False
        self.calls: list[tuple[str, dict[str, Any] | None, bool]] = []

    def cursor(self, row_factory: Any = None) -> _FakeCursor:
        return _FakeCursor(self)

    def dispatch(self, query: str, params: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        return self._handler(query, params)


class _FakePool:
    def __init__(self, handler) -> None:
        self.conn = _FakeConn(handler)

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[_FakeConn]:
        yield self.conn

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[_FakeConn]:
        self.conn.in_tx = True
        try:
            yield self.conn
        finally:
            self.conn.in_tx = False


def _job_row(**overrides: Any) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    row = {
        "job_id": uuid4(),
        "workspace_id": "ws-1",
        "conversation_id": "conv-1",
        "agent_id": "agent-1",
        "job_type": "interactive",
        "status": "queued",
        "idempotency_key": "k-1",
        "approval_id": None,
        "request": {
            "locale": "ar",
            "sender": {"id": "cus_1", "name": "Sara"},
            "agent_config": {"name": "Support", "instructions": {"role": "Help"}},
        },
        "error": None,
        "created_at": now,
        "updated_at": now,
        "finished_at": None,
    }
    row.update(overrides)
    return row


@pytest.mark.asyncio
async def test_postgres_create_uses_advisory_lock_inside_tx_and_hydrates_metadata() -> None:
    def handler(query: str, params: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        if "INSERT INTO jobs" in query:
            assert "finished_at" in query
            assert "RETURNING" in query
            return 1, _job_row(
                job_id=params["job_id"],
                request=params["request"].obj,
            )
        return 0, None

    pool = _FakePool(handler)
    repo = PostgresJobRepository(pool)  # type: ignore[arg-type]
    ctx = WorkspaceContext(workspace_id="ws-1")
    job, created = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={
            "locale": "ar",
            "sender": {"id": "cus_1", "name": "Sara"},
            "agent_config": {"name": "Support", "instructions": {"role": "Help"}},
        },
        idempotency_key="k-1",
    )
    assert created is True
    assert job.locale == "ar"
    assert job.sender is not None and job.sender.id == "cus_1"
    assert job.agent_config is not None and job.agent_config.name == "Support"
    assert job.finished_at is None

    lock_calls = [
        (q, p, in_tx)
        for q, p, in_tx in pool.conn.calls
        if "pg_advisory_xact_lock" in q
    ]
    assert len(lock_calls) == 1
    assert lock_calls[0][1] == {"lock_key": "ws-1:conv-1"}
    assert lock_calls[0][2] is True


@pytest.mark.asyncio
async def test_postgres_create_rejects_blank_idempotency_key() -> None:
    repo = PostgresJobRepository(_FakePool(lambda _q, _p: (0, None)))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="idempotency_key"):
        await repo.create(
            WorkspaceContext(workspace_id="ws-1"),
            job_type=JobType.INTERACTIVE,
            conversation_id="conv-1",
            agent_id="agent-1",
            request={},
            idempotency_key="   ",
        )


@pytest.mark.asyncio
async def test_postgres_create_raises_runtime_error_when_conflict_row_missing() -> None:
    def handler(query: str, params: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        if "INSERT INTO jobs" in query:
            return 0, None  # simulates ON CONFLICT DO NOTHING with row concurrently vanished
        return 0, None

    repo = PostgresJobRepository(_FakePool(handler))  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="existing row was not found"):
        await repo.create(
            WorkspaceContext(workspace_id="ws-1"),
            job_type=JobType.INTERACTIVE,
            conversation_id="conv-1",
            agent_id="agent-1",
            request={},
            idempotency_key="k-missing",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "constraint_name",
    [
        "jobs_one_active_per_conversation_uq",
        "jobs_one_waiting_approval_per_conversation_uq",
        "jobs_one_interactive_open_per_conversation_uq",
    ],
)
async def test_postgres_create_maps_conversation_unique_violation_to_active_job_exists(
    constraint_name: str,
) -> None:
    blocking_id = uuid4()
    seen_insert = False

    def handler(query: str, params: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        nonlocal seen_insert
        if "INSERT INTO jobs" in query:
            seen_insert = True
            raise _FakeUniqueViolation(constraint_name)
        if seen_insert and "OR status = 'waiting_approval'" in query:
            return 1, _job_row(job_id=blocking_id, status="waiting_approval")
        return 0, None

    repo = PostgresJobRepository(_FakePool(handler))  # type: ignore[arg-type]
    with pytest.raises(ActiveJobExists) as exc_info:
        await repo.create(
            WorkspaceContext(workspace_id="ws-1"),
            job_type=JobType.INTERACTIVE,
            conversation_id="conv-1",
            agent_id="agent-1",
            request={},
            idempotency_key="k-race",
        )
    assert exc_info.value.job_id == str(blocking_id)


@pytest.mark.asyncio
async def test_postgres_create_does_not_leak_unknown_unique_violation() -> None:
    def handler(query: str, params: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        if "INSERT INTO jobs" in query:
            raise _FakeUniqueViolation("jobs_pkey")
        return 0, None

    repo = PostgresJobRepository(_FakePool(handler))  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="jobs_pkey"):
        await repo.create(
            WorkspaceContext(workspace_id="ws-1"),
            job_type=JobType.INTERACTIVE,
            conversation_id="conv-1",
            agent_id="agent-1",
            request={},
            idempotency_key="k-pkey",
        )


@pytest.mark.asyncio
async def test_postgres_transition_maps_unique_violations_and_sets_finished_at() -> None:
    target_id = uuid4()
    other_waiting_id = uuid4()

    def handler_dup_approval(
        query: str, params: dict[str, Any]
    ) -> tuple[int, dict[str, Any] | None]:
        if "UPDATE jobs" in query:
            assert params["approval_id"] == "apr_dup"
            raise _FakeUniqueViolation("jobs_approval_uq")
        return 0, None

    repo1 = PostgresJobRepository(_FakePool(handler_dup_approval))  # type: ignore[arg-type]
    with pytest.raises(DuplicateApprovalId) as exc_apr:
        await repo1.transition(
            WorkspaceContext(workspace_id="ws-1"),
            target_id,
            JobStatus.WAITING_APPROVAL,
            approval_id="  apr_dup  ",
        )
    assert exc_apr.value.approval_id == "apr_dup"

    def handler_dup_wait(
        query: str, params: dict[str, Any]
    ) -> tuple[int, dict[str, Any] | None]:
        if "UPDATE jobs" in query:
            raise _FakeUniqueViolation("jobs_one_waiting_approval_per_conversation_uq")
        if "job_id = %(job_id)s" in query:
            return 1, _job_row(job_id=target_id, conversation_id="conv-wait")
        if "status = 'waiting_approval'" in query:
            return 1, _job_row(job_id=other_waiting_id, status="waiting_approval")
        return 0, None

    repo2 = PostgresJobRepository(_FakePool(handler_dup_wait))  # type: ignore[arg-type]
    with pytest.raises(ActiveJobExists) as exc_wait:
        await repo2.transition(
            WorkspaceContext(workspace_id="ws-1"),
            target_id,
            JobStatus.WAITING_APPROVAL,
            approval_id="apr_2",
        )
    assert exc_wait.value.job_id == str(other_waiting_id)

    def handler_done(query: str, params: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        if "UPDATE jobs" in query:
            assert "finished_at = CASE WHEN %(to)s IN ('done', 'failed') THEN now()" in query
            assert isinstance(params["job_id"], UUID)
            return 1, None
        return 0, None

    repo3 = PostgresJobRepository(_FakePool(handler_done))  # type: ignore[arg-type]
    assert await repo3.transition(WorkspaceContext(workspace_id="ws-1"), target_id, JobStatus.DONE)

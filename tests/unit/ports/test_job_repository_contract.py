"""Contract tests for JobRepository implementations (InMemory and Postgres)."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from uuid import uuid4

import pytest
import pytest_asyncio

from felops.adapters.postgres.config import PostgresConfig
from felops.adapters.postgres.jobs import PostgresJobRepository
from felops.adapters.postgres.migrations import run_migrations
from felops.adapters.postgres.pool import PostgresPool
from felops.domain.job import ActiveJobExists, JobStatus, JobType, validate_transition
from felops.domain.workspace import WorkspaceContext
from felops.ports.jobs import JobRepository
from tests.fakes.jobs import InMemoryJobRepository


def _resolve_database_url() -> str | None:
    return os.environ.get("DATABASE__URL") or os.environ.get("DATABASE_URL")


@pytest_asyncio.fixture(params=["memory", "postgres"])
async def repo(request: pytest.FixtureRequest) -> AsyncIterator[JobRepository]:
    if request.param == "memory":
        yield InMemoryJobRepository()
        return

    dsn = _resolve_database_url()
    if not dsn:
        pytest.skip("DATABASE__URL / DATABASE_URL is not set; skipping Postgres contract tests")

    pool = PostgresPool(PostgresConfig(dsn=dsn))
    await pool.open()
    try:
        await run_migrations(pool)
        yield PostgresJobRepository(pool)
    finally:
        await pool.close()


def _ctx() -> WorkspaceContext:
    return WorkspaceContext(workspace_id=f"ws-{uuid4().hex[:12]}")


@pytest.mark.asyncio
async def test_create_round_trips_request_and_agent_config(repo: JobRepository) -> None:
    ctx = _ctx()
    req = {
        "agent_id": "agent-1",
        "content": "Where is my order?",
        "agent_config": {"name": "Support", "instructions": {"role": "Help."}},
    }
    job, created = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request=req,
        idempotency_key="key-1",
    )
    assert created is True
    assert job.status is JobStatus.QUEUED
    assert job.approval_id is None
    assert job.request == req


@pytest.mark.asyncio
async def test_duplicate_idempotency_key_returns_stored_job_unchanged(repo: JobRepository) -> None:
    ctx = _ctx()
    req1 = {"content": "first", "agent_config": {"name": "A"}}
    req2 = {"content": "second", "agent_config": {"name": "B"}}
    first, created1 = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request=req1,
        idempotency_key="dup-key",
    )
    second, created2 = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request=req2,
        idempotency_key="dup-key",
    )
    assert created1 is True
    assert created2 is False
    assert second.job_id == first.job_id
    assert second.request == req1


@pytest.mark.asyncio
async def test_same_idempotency_key_across_workspaces_creates_distinct_jobs(
    repo: JobRepository,
) -> None:
    ctx_a, ctx_b = _ctx(), _ctx()
    job_a, created_a = await repo.create(
        ctx_a,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={"content": "a"},
        idempotency_key="shared-key",
    )
    job_b, created_b = await repo.create(
        ctx_b,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={"content": "b"},
        idempotency_key="shared-key",
    )
    assert created_a is True
    assert created_b is True
    assert job_a.job_id != job_b.job_id


@pytest.mark.asyncio
async def test_multiple_null_idempotency_keys_allowed_on_different_conversations(
    repo: JobRepository,
) -> None:
    ctx = _ctx()
    job1, c1 = await repo.create(
        ctx,
        job_type=JobType.RESUME,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={"decision": "approved"},
        idempotency_key=None,
    )
    job2, c2 = await repo.create(
        ctx,
        job_type=JobType.RESUME,
        conversation_id="conv-2",
        agent_id="agent-1",
        request={"decision": "approved"},
        idempotency_key=None,
    )
    assert c1 is True
    assert c2 is True
    assert job1.job_id != job2.job_id


@pytest.mark.asyncio
async def test_active_job_on_conversation_raises_active_job_exists(repo: JobRepository) -> None:
    ctx = _ctx()
    first, _ = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-busy",
        agent_id="agent-1",
        request={"content": "1"},
        idempotency_key="k1",
    )
    with pytest.raises(ActiveJobExists) as exc_queued:
        await repo.create(
            ctx,
            job_type=JobType.INTERACTIVE,
            conversation_id="conv-busy",
            agent_id="agent-1",
            request={"content": "2"},
            idempotency_key="k2",
        )
    assert str(exc_queued.value.job_id) == first.job_id

    assert await repo.transition(ctx, first.job_id, JobStatus.RUNNING) is True
    with pytest.raises(ActiveJobExists) as exc_running:
        await repo.create(
            ctx,
            job_type=JobType.INTERACTIVE,
            conversation_id="conv-busy",
            agent_id="agent-1",
            request={"content": "3"},
            idempotency_key="k3",
        )
    assert str(exc_running.value.job_id) == first.job_id


@pytest.mark.asyncio
async def test_new_job_succeeds_after_done_or_waiting_approval(repo: JobRepository) -> None:
    ctx = _ctx()
    first, _ = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={"content": "1"},
        idempotency_key="k1",
    )
    assert await repo.transition(ctx, first.job_id, JobStatus.RUNNING) is True
    assert (
        await repo.transition(ctx, first.job_id, JobStatus.WAITING_APPROVAL, approval_id="apr_1")
        is True
    )
    # waiting_approval does not occupy the active conversation index.
    second, created2 = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={"content": "2"},
        idempotency_key="k2",
    )
    assert created2 is True
    assert await repo.transition(ctx, second.job_id, JobStatus.RUNNING) is True
    assert await repo.transition(ctx, second.job_id, JobStatus.DONE) is True

    third, created3 = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={"content": "3"},
        idempotency_key="k3",
    )
    assert created3 is True
    assert third.job_id != second.job_id


@pytest.mark.asyncio
async def test_get_is_workspace_scoped_and_unknown_returns_none(repo: JobRepository) -> None:
    ctx_a, ctx_b = _ctx(), _ctx()
    job, _ = await repo.create(
        ctx_a,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )
    assert (await repo.get(ctx_a, job.job_id)) is not None
    assert await repo.get(ctx_b, job.job_id) is None
    assert await repo.get(ctx_a, uuid4()) is None


@pytest.mark.asyncio
async def test_valid_transitions_and_illegal_moves(repo: JobRepository) -> None:
    ctx = _ctx()
    job1, _ = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )
    assert await repo.transition(ctx, job1.job_id, JobStatus.DONE) is False
    assert await repo.transition(ctx, job1.job_id, JobStatus.RUNNING) is True
    assert await repo.transition(ctx, job1.job_id, JobStatus.DONE) is True
    assert await repo.transition(ctx, job1.job_id, JobStatus.RUNNING) is False
    assert (await repo.get(ctx, job1.job_id)).status is JobStatus.DONE  # type: ignore[union-attr]

    job2, _ = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-2",
        agent_id="agent-1",
        request={},
        idempotency_key="k2",
    )
    assert await repo.transition(ctx, job2.job_id, JobStatus.RUNNING) is True
    assert await repo.transition(ctx, job2.job_id, JobStatus.FAILED, error="boom") is True
    assert await repo.transition(ctx, job2.job_id, JobStatus.DONE) is False
    stored2 = await repo.get(ctx, job2.job_id)
    assert stored2 is not None
    assert stored2.status is JobStatus.FAILED
    assert stored2.error == "boom"

    assert await repo.transition(ctx, uuid4(), JobStatus.RUNNING) is False


@pytest.mark.asyncio
async def test_find_by_approval_id_is_workspace_scoped(repo: JobRepository) -> None:
    ctx_a, ctx_b = _ctx(), _ctx()
    job, _ = await repo.create(
        ctx_a,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )
    assert await repo.transition(ctx_a, job.job_id, JobStatus.RUNNING) is True
    assert (
        await repo.transition(ctx_a, job.job_id, JobStatus.WAITING_APPROVAL, approval_id="apr_1")
        is True
    )
    found = await repo.find_by_approval_id(ctx_a, "apr_1")
    assert found is not None
    assert found.job_id == job.job_id
    assert found.approval_id == "apr_1"
    assert found.status is JobStatus.WAITING_APPROVAL
    assert await repo.find_by_approval_id(ctx_b, "apr_1") is None


def test_validate_transition_argument_rules() -> None:
    with pytest.raises(ValueError, match="approval_id"):
        validate_transition(JobStatus.WAITING_APPROVAL, None)
    with pytest.raises(ValueError, match="approval_id"):
        validate_transition(JobStatus.DONE, "apr_1")
    with pytest.raises(ValueError, match="cannot transition"):
        validate_transition(JobStatus.QUEUED, None)


@pytest.mark.asyncio
async def test_concurrent_same_idempotency_key_creates_single_job(repo: JobRepository) -> None:
    ctx = _ctx()
    (job1, created1), (job2, created2) = await asyncio.gather(
        repo.create(
            ctx,
            job_type=JobType.INTERACTIVE,
            conversation_id="conv-race",
            agent_id="agent-1",
            request={"content": "hello"},
            idempotency_key="race-key",
        ),
        repo.create(
            ctx,
            job_type=JobType.INTERACTIVE,
            conversation_id="conv-race",
            agent_id="agent-1",
            request={"content": "hello"},
            idempotency_key="race-key",
        ),
    )
    assert job1.job_id == job2.job_id
    assert sorted([created1, created2]) == [False, True]


@pytest.mark.asyncio
async def test_concurrent_same_conversation_creates_one_job_and_one_active_error(
    repo: JobRepository,
) -> None:
    ctx = _ctx()
    results = await asyncio.gather(
        repo.create(
            ctx,
            job_type=JobType.INTERACTIVE,
            conversation_id="conv-race-busy",
            agent_id="agent-1",
            request={"content": "1"},
            idempotency_key="k-1",
        ),
        repo.create(
            ctx,
            job_type=JobType.INTERACTIVE,
            conversation_id="conv-race-busy",
            agent_id="agent-1",
            request={"content": "2"},
            idempotency_key="k-2",
        ),
        return_exceptions=True,
    )
    successes = [r for r in results if not isinstance(r, BaseException)]
    failures = [r for r in results if isinstance(r, ActiveJobExists)]
    assert len(successes) == 1
    assert len(failures) == 1
    created_job, was_created = successes[0]
    assert was_created is True
    assert str(failures[0].job_id) == created_job.job_id


@pytest.mark.asyncio
async def test_postgres_job_persists_across_repository_instances() -> None:
    dsn = _resolve_database_url()
    if not dsn:
        pytest.skip("DATABASE__URL / DATABASE_URL is not set; skipping Postgres persistence test")

    ctx = _ctx()
    pool1 = PostgresPool(PostgresConfig(dsn=dsn))
    await pool1.open()
    try:
        await run_migrations(pool1)
        repo1 = PostgresJobRepository(pool1)
        job, created = await repo1.create(
            ctx,
            job_type=JobType.INTERACTIVE,
            conversation_id="conv-persist",
            agent_id="agent-1",
            request={"content": "persist me"},
            idempotency_key="persist-key",
        )
        assert created is True
        assert await repo1.transition(ctx, job.job_id, JobStatus.RUNNING) is True
    finally:
        await pool1.close()

    pool2 = PostgresPool(PostgresConfig(dsn=dsn))
    await pool2.open()
    try:
        repo2 = PostgresJobRepository(pool2)
        reloaded = await repo2.get(ctx, job.job_id)
        assert reloaded is not None
        assert reloaded.job_id == job.job_id
        assert reloaded.status is JobStatus.RUNNING
        assert reloaded.request == {"content": "persist me"}
    finally:
        await pool2.close()

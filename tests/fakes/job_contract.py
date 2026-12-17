"""Reusable JobRepository contract assertions shared by unit and live suites."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from uuid import uuid4

import pytest

from felops.domain.job import ActiveJobExists, DuplicateApprovalId, JobStatus, JobType
from felops.domain.workspace import WorkspaceContext
from felops.ports.jobs import JobRepository


async def assert_create_round_trips_request_and_metadata_with_immutability(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
    req = {
        "agent_id": "agent-1",
        "content": "Where is my order?",
        "locale": "ar-EG",
        "sender": {"id": "cus_123", "name": "Sara Ali"},
        "agent_config": {
            "name": "Support",
            "instructions": {"role": "Help."},
            "tools": [{"tool_id": "lookup_order", "requires_approval": False}],
        },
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
    assert job.finished_at is None
    assert job.request == req
    assert job.locale == "ar-EG"
    assert job.sender is not None and job.sender.id == "cus_123"
    assert job.agent_config is not None
    assert [t.tool_id for t in job.agent_config.tools] == ["lookup_order"]

    # Mutating caller's request or returned Job must not mutate persisted state.
    req["content"] = "tampered"
    req["agent_config"]["tools"].append({"tool_id": "refund_order", "requires_approval": True})
    job.request["content"] = "mutated-local"
    if job.agent_config is not None:
        job.agent_config.name = "Mutated"

    stored = await repo.get(ctx, job.job_id)
    assert stored is not None
    assert stored.request["content"] == "Where is my order?"
    assert stored.agent_config is not None
    assert stored.agent_config.name == "Support"
    assert [t.tool_id for t in stored.agent_config.tools] == ["lookup_order"]


async def assert_duplicate_idempotency_key_returns_stored_job_unchanged(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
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

    assert await repo.transition(ctx, first.job_id, JobStatus.RUNNING) is True
    third, created3 = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request=req2,
        idempotency_key="dup-key",
    )
    assert created3 is False
    assert third.job_id == first.job_id
    assert third.status is JobStatus.RUNNING


async def assert_same_idempotency_key_across_workspaces_creates_distinct_jobs(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx_a, ctx_b = ctx_factory(), ctx_factory()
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


async def assert_multiple_null_idempotency_keys_allowed(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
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


async def assert_blank_idempotency_key_rejected(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
    for blank_key in ("", "   ", "\t\n"):
        with pytest.raises(ValueError, match="idempotency_key"):
            await repo.create(
                ctx,
                job_type=JobType.INTERACTIVE,
                conversation_id="conv-blank",
                agent_id="agent-1",
                request={"content": "hi"},
                idempotency_key=blank_key,
            )


async def assert_active_job_blocks_interactive_and_resume(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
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

    with pytest.raises(ActiveJobExists) as exc_resume:
        await repo.create(
            ctx,
            job_type=JobType.RESUME,
            conversation_id="conv-busy",
            agent_id="agent-1",
            request={"decision": "approved"},
            idempotency_key=None,
        )
    assert str(exc_resume.value.job_id) == first.job_id


async def assert_waiting_approval_blocks_interactive_allows_resume_and_unlocks_after_terminal(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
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

    # Interactive messages MUST stay blocked while waiting_approval.
    with pytest.raises(ActiveJobExists) as exc_paused:
        await repo.create(
            ctx,
            job_type=JobType.INTERACTIVE,
            conversation_id="conv-1",
            agent_id="agent-1",
            request={"content": "2"},
            idempotency_key="k2",
        )
    assert str(exc_paused.value.job_id) == first.job_id

    # Task 3.4 RESUME job IS allowed while an interactive job is waiting_approval.
    resume_job, created_resume = await repo.create(
        ctx,
        job_type=JobType.RESUME,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={"decision": "approved"},
        idempotency_key=None,
    )
    assert created_resume is True
    assert await repo.transition(ctx, resume_job.job_id, JobStatus.RUNNING) is True

    # While resume is running, another interactive/resume cannot start.
    with pytest.raises(ActiveJobExists) as exc_resume_busy:
        await repo.create(
            ctx,
            job_type=JobType.RESUME,
            conversation_id="conv-1",
            agent_id="agent-1",
            request={"decision": "approved"},
            idempotency_key=None,
        )
    assert str(exc_resume_busy.value.job_id) == resume_job.job_id

    assert await repo.transition(ctx, resume_job.job_id, JobStatus.DONE) is True
    assert await repo.transition(ctx, first.job_id, JobStatus.DONE) is True

    # Once waiting_approval and resume are terminal, new interactive messages succeed.
    third, created3 = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={"content": "3"},
        idempotency_key="k3",
    )
    assert created3 is True
    assert third.job_id != first.job_id


async def assert_second_waiting_approval_on_conversation_raises_active_job_exists(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
    first, _ = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-double-wait",
        agent_id="agent-1",
        request={"content": "1"},
        idempotency_key="dw-1",
    )
    assert await repo.transition(ctx, first.job_id, JobStatus.RUNNING) is True
    assert (
        await repo.transition(
            ctx, first.job_id, JobStatus.WAITING_APPROVAL, approval_id="apr_dw_1"
        )
        is True
    )
    resume_job, _ = await repo.create(
        ctx,
        job_type=JobType.RESUME,
        conversation_id="conv-double-wait",
        agent_id="agent-1",
        request={"decision": "approved"},
        idempotency_key="dw-res",
    )
    assert await repo.transition(ctx, resume_job.job_id, JobStatus.RUNNING) is True
    with pytest.raises(ActiveJobExists) as exc_info:
        await repo.transition(
            ctx,
            resume_job.job_id,
            JobStatus.WAITING_APPROVAL,
            approval_id="apr_dw_2",
        )
    assert str(exc_info.value.job_id) == first.job_id


async def assert_ingest_job_round_trip_and_non_interference(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
    ingest, created_ingest = await repo.create(
        ctx,
        job_type=JobType.INGEST,
        conversation_id="conv-ingest",
        agent_id="agent-1",
        request={"source_id": "src-1"},
        idempotency_key="ing-1",
    )
    assert created_ingest is True
    assert ingest.job_type is JobType.INGEST

    # An active INGEST job does not block an INTERACTIVE turn on the conversation.
    interactive, created_int = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-ingest",
        agent_id="agent-1",
        request={"content": "hi"},
        idempotency_key="int-1",
    )
    assert created_int is True
    assert interactive.job_id != ingest.job_id
    assert await repo.transition(ctx, ingest.job_id, JobStatus.RUNNING) is True
    assert await repo.transition(ctx, ingest.job_id, JobStatus.DONE) is True


async def assert_get_is_workspace_scoped_and_unknown_or_non_uuid_returns_none(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx_a, ctx_b = ctx_factory(), ctx_factory()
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
    assert await repo.get(ctx_a, "not-a-uuid") is None


async def assert_valid_transitions_illegal_moves_and_finished_at_parity(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
    job1, _ = await repo.create(
        ctx,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )
    assert job1.finished_at is None
    assert await repo.transition(ctx, job1.job_id, JobStatus.DONE) is False
    assert await repo.transition(ctx, job1.job_id, JobStatus.RUNNING) is True
    running1 = await repo.get(ctx, job1.job_id)
    assert running1 is not None and running1.finished_at is None

    assert await repo.transition(ctx, job1.job_id, JobStatus.DONE) is True
    assert await repo.transition(ctx, job1.job_id, JobStatus.RUNNING) is False
    done1 = await repo.get(ctx, job1.job_id)
    assert done1 is not None
    assert done1.status is JobStatus.DONE
    assert done1.finished_at is not None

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
    assert stored2.finished_at is not None

    assert await repo.transition(ctx, uuid4(), JobStatus.RUNNING) is False
    assert await repo.transition(ctx, "not-a-uuid", JobStatus.RUNNING) is False


async def assert_cross_workspace_transition_returns_false_and_leaves_job_unchanged(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx_a, ctx_b = ctx_factory(), ctx_factory()
    job, _ = await repo.create(
        ctx_a,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-xws",
        agent_id="agent-1",
        request={"content": "hi"},
        idempotency_key="k-xws",
    )
    assert await repo.transition(ctx_b, job.job_id, JobStatus.RUNNING) is False
    assert await repo.transition(ctx_b, job.job_id, JobStatus.FAILED, error="hijack") is False
    stored = await repo.get(ctx_a, job.job_id)
    assert stored is not None
    assert stored.status is JobStatus.QUEUED
    assert stored.error is None


async def assert_find_by_approval_id_is_workspace_scoped_strips_and_finds_any_status(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx_a, ctx_b = ctx_factory(), ctx_factory()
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
        await repo.transition(
            ctx_a, job.job_id, JobStatus.WAITING_APPROVAL, approval_id="  apr_1  "
        )
        is True
    )
    found = await repo.find_by_approval_id(ctx_a, "apr_1")
    assert found is not None
    assert found.job_id == job.job_id
    assert found.approval_id == "apr_1"
    assert found.status is JobStatus.WAITING_APPROVAL
    assert await repo.find_by_approval_id(ctx_b, "apr_1") is None
    assert await repo.find_by_approval_id(ctx_a, "   ") is None

    assert await repo.transition(ctx_a, job.job_id, JobStatus.DONE) is True
    after_done = await repo.find_by_approval_id(ctx_a, "apr_1")
    assert after_done is not None
    assert after_done.status is JobStatus.DONE


async def assert_find_active_resume_by_approval_id_is_active_and_workspace_scoped(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx_a, ctx_b = ctx_factory(), ctx_factory()
    paused, _ = await repo.create(
        ctx_a,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-resume-lookup",
        agent_id="agent-1",
        request={},
        idempotency_key="k-paused",
    )
    assert await repo.transition(ctx_a, paused.job_id, JobStatus.RUNNING) is True
    assert (
        await repo.transition(
            ctx_a, paused.job_id, JobStatus.WAITING_APPROVAL, approval_id="apr_resume_lookup"
        )
        is True
    )
    assert (
        await repo.find_active_resume_by_approval_id(
            ctx_a, "conv-resume-lookup", "apr_resume_lookup"
        )
        is None
    )

    resume, _ = await repo.create(
        ctx_a,
        job_type=JobType.RESUME,
        conversation_id="conv-resume-lookup",
        agent_id="agent-1",
        request={"approval_id": "apr_resume_lookup"},
        idempotency_key=None,
    )
    found = await repo.find_active_resume_by_approval_id(
        ctx_a, "conv-resume-lookup", "  apr_resume_lookup  "
    )
    assert found is not None
    assert found.job_id == resume.job_id
    assert (
        await repo.find_active_resume_by_approval_id(
            ctx_b, "conv-resume-lookup", "apr_resume_lookup"
        )
        is None
    )
    assert (
        await repo.find_active_resume_by_approval_id(ctx_a, "conv-other", "apr_resume_lookup")
        is None
    )
    assert (
        await repo.find_active_resume_by_approval_id(
            ctx_a, "conv-resume-lookup", "apr_other"
        )
        is None
    )
    assert await repo.find_active_resume_by_approval_id(ctx_a, "conv-resume-lookup", "   ") is None

    assert await repo.transition(ctx_a, resume.job_id, JobStatus.RUNNING) is True
    running = await repo.find_active_resume_by_approval_id(
        ctx_a, "conv-resume-lookup", "apr_resume_lookup"
    )
    assert running is not None and running.job_id == resume.job_id
    assert await repo.transition(ctx_a, resume.job_id, JobStatus.DONE) is True
    assert (
        await repo.find_active_resume_by_approval_id(
            ctx_a, "conv-resume-lookup", "apr_resume_lookup"
        )
        is None
    )

    failed_resume, _ = await repo.create(
        ctx_a,
        job_type=JobType.RESUME,
        conversation_id="conv-resume-lookup",
        agent_id="agent-1",
        request={"approval_id": "apr_resume_lookup"},
        idempotency_key=None,
    )
    assert (
        await repo.transition(
            ctx_a, failed_resume.job_id, JobStatus.FAILED, error="cancelled"
        )
        is True
    )
    assert (
        await repo.find_active_resume_by_approval_id(
            ctx_a, "conv-resume-lookup", "apr_resume_lookup"
        )
        is None
    )


async def assert_duplicate_approval_id_raises_within_workspace_allowed_across_workspaces(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx_a, ctx_b = ctx_factory(), ctx_factory()
    job1, _ = await repo.create(
        ctx_a,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )
    job2, _ = await repo.create(
        ctx_a,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-2",
        agent_id="agent-1",
        request={},
        idempotency_key="k2",
    )
    job_other_ws, _ = await repo.create(
        ctx_b,
        job_type=JobType.INTERACTIVE,
        conversation_id="conv-1",
        agent_id="agent-1",
        request={},
        idempotency_key="k1",
    )
    assert await repo.transition(ctx_a, job1.job_id, JobStatus.RUNNING) is True
    assert await repo.transition(ctx_a, job2.job_id, JobStatus.RUNNING) is True
    assert await repo.transition(ctx_b, job_other_ws.job_id, JobStatus.RUNNING) is True

    assert (
        await repo.transition(
            ctx_a, job1.job_id, JobStatus.WAITING_APPROVAL, approval_id="apr_shared"
        )
        is True
    )
    with pytest.raises(DuplicateApprovalId) as exc_info:
        await repo.transition(
            ctx_a, job2.job_id, JobStatus.WAITING_APPROVAL, approval_id="  apr_shared  "
        )
    assert exc_info.value.approval_id == "apr_shared"

    # Cross-workspace reuse of the same approval_id is allowed.
    assert (
        await repo.transition(
            ctx_b, job_other_ws.job_id, JobStatus.WAITING_APPROVAL, approval_id="apr_shared"
        )
        is True
    )


async def assert_concurrent_same_idempotency_key_creates_single_job(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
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


async def assert_concurrent_same_conversation_creates_one_job_and_one_active_error(
    repo: JobRepository,
    ctx_factory: Callable[[], WorkspaceContext],
) -> None:
    ctx = ctx_factory()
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

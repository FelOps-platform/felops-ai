"""Offline contract and domain validation tests for JobRepository."""

from __future__ import annotations

from uuid import uuid4

import pytest

from felops.domain.job import (
    ActiveJobExists,
    DuplicateApprovalId,
    Job,
    JobStatus,
    hydrate_job_metadata,
    validate_transition,
)
from felops.domain.workspace import WorkspaceContext
from felops.ports.jobs import JobRepository
from tests.fakes.job_contract import (
    assert_active_job_blocks_interactive_and_resume,
    assert_blank_idempotency_key_rejected,
    assert_concurrent_same_conversation_creates_one_job_and_one_active_error,
    assert_concurrent_same_idempotency_key_creates_single_job,
    assert_create_round_trips_request_and_metadata_with_immutability,
    assert_cross_workspace_transition_returns_false_and_leaves_job_unchanged,
    assert_duplicate_approval_id_raises_within_workspace_allowed_across_workspaces,
    assert_duplicate_idempotency_key_returns_stored_job_unchanged,
    assert_find_active_resume_by_approval_id_is_active_and_workspace_scoped,
    assert_find_by_approval_id_is_workspace_scoped_strips_and_finds_any_status,
    assert_get_is_workspace_scoped_and_unknown_or_non_uuid_returns_none,
    assert_ingest_job_round_trip_and_non_interference,
    assert_multiple_null_idempotency_keys_allowed,
    assert_same_idempotency_key_across_workspaces_creates_distinct_jobs,
    assert_second_waiting_approval_on_conversation_raises_active_job_exists,
    assert_valid_transitions_illegal_moves_and_finished_at_parity,
    assert_waiting_approval_blocks_interactive_allows_resume_and_unlocks_after_terminal,
)
from tests.fakes.jobs import InMemoryJobRepository


@pytest.fixture
def repo() -> JobRepository:
    return InMemoryJobRepository()


def _ctx() -> WorkspaceContext:
    return WorkspaceContext(workspace_id=f"ws-{uuid4().hex[:12]}")


@pytest.mark.asyncio
async def test_create_round_trips_request_and_metadata_with_immutability(
    repo: JobRepository,
) -> None:
    await assert_create_round_trips_request_and_metadata_with_immutability(repo, _ctx)


@pytest.mark.asyncio
async def test_duplicate_idempotency_key_returns_stored_job_unchanged(
    repo: JobRepository,
) -> None:
    await assert_duplicate_idempotency_key_returns_stored_job_unchanged(repo, _ctx)


@pytest.mark.asyncio
async def test_same_idempotency_key_across_workspaces_creates_distinct_jobs(
    repo: JobRepository,
) -> None:
    await assert_same_idempotency_key_across_workspaces_creates_distinct_jobs(repo, _ctx)


@pytest.mark.asyncio
async def test_multiple_null_idempotency_keys_allowed(repo: JobRepository) -> None:
    await assert_multiple_null_idempotency_keys_allowed(repo, _ctx)


@pytest.mark.asyncio
async def test_blank_idempotency_key_rejected(repo: JobRepository) -> None:
    await assert_blank_idempotency_key_rejected(repo, _ctx)


@pytest.mark.asyncio
async def test_active_job_blocks_interactive_and_resume(repo: JobRepository) -> None:
    await assert_active_job_blocks_interactive_and_resume(repo, _ctx)


@pytest.mark.asyncio
async def test_waiting_approval_blocks_interactive_allows_resume_and_unlocks_after_terminal(
    repo: JobRepository,
) -> None:
    await assert_waiting_approval_blocks_interactive_allows_resume_and_unlocks_after_terminal(
        repo, _ctx
    )


@pytest.mark.asyncio
async def test_second_waiting_approval_on_conversation_raises_active_job_exists(
    repo: JobRepository,
) -> None:
    await assert_second_waiting_approval_on_conversation_raises_active_job_exists(repo, _ctx)


@pytest.mark.asyncio
async def test_ingest_job_round_trip_and_non_interference(repo: JobRepository) -> None:
    await assert_ingest_job_round_trip_and_non_interference(repo, _ctx)


@pytest.mark.asyncio
async def test_get_is_workspace_scoped_and_unknown_or_non_uuid_returns_none(
    repo: JobRepository,
) -> None:
    await assert_get_is_workspace_scoped_and_unknown_or_non_uuid_returns_none(repo, _ctx)


@pytest.mark.asyncio
async def test_valid_transitions_illegal_moves_and_finished_at_parity(
    repo: JobRepository,
) -> None:
    await assert_valid_transitions_illegal_moves_and_finished_at_parity(repo, _ctx)


@pytest.mark.asyncio
async def test_cross_workspace_transition_returns_false_and_leaves_job_unchanged(
    repo: JobRepository,
) -> None:
    await assert_cross_workspace_transition_returns_false_and_leaves_job_unchanged(repo, _ctx)


@pytest.mark.asyncio
async def test_find_by_approval_id_is_workspace_scoped_strips_and_finds_any_status(
    repo: JobRepository,
) -> None:
    await assert_find_by_approval_id_is_workspace_scoped_strips_and_finds_any_status(repo, _ctx)


@pytest.mark.asyncio
async def test_find_active_resume_by_approval_id_is_active_and_workspace_scoped(
    repo: JobRepository,
) -> None:
    await assert_find_active_resume_by_approval_id_is_active_and_workspace_scoped(repo, _ctx)


@pytest.mark.asyncio
async def test_duplicate_approval_id_raises_within_workspace_allowed_across_workspaces(
    repo: JobRepository,
) -> None:
    await assert_duplicate_approval_id_raises_within_workspace_allowed_across_workspaces(repo, _ctx)


@pytest.mark.asyncio
async def test_concurrent_same_idempotency_key_creates_single_job(
    repo: JobRepository,
) -> None:
    await assert_concurrent_same_idempotency_key_creates_single_job(repo, _ctx)


@pytest.mark.asyncio
async def test_concurrent_same_conversation_creates_one_job_and_one_active_error(
    repo: JobRepository,
) -> None:
    await assert_concurrent_same_conversation_creates_one_job_and_one_active_error(repo, _ctx)


def test_validate_transition_argument_rules() -> None:
    with pytest.raises(ValueError, match="approval_id"):
        validate_transition(JobStatus.WAITING_APPROVAL, None)
    with pytest.raises(ValueError, match="approval_id"):
        validate_transition(JobStatus.WAITING_APPROVAL, "   ")
    with pytest.raises(ValueError, match="approval_id"):
        validate_transition(JobStatus.DONE, "apr_1")
    with pytest.raises(ValueError, match="error is only allowed"):
        validate_transition(JobStatus.DONE, None, error="boom")
    with pytest.raises(ValueError, match="error is only allowed"):
        validate_transition(JobStatus.RUNNING, None, error="boom")
    with pytest.raises(ValueError, match="cannot transition"):
        validate_transition(JobStatus.QUEUED, None)

    validate_transition(JobStatus.WAITING_APPROVAL, "apr_ok")
    validate_transition(JobStatus.FAILED, None, error="boom")
    validate_transition(JobStatus.DONE, None)


def test_active_job_exists_and_duplicate_approval_id_validation() -> None:
    uid = uuid4()
    assert ActiveJobExists(uid).job_id == str(uid)
    assert ActiveJobExists("  fake-job-id  ").job_id == "fake-job-id"
    for bad in ("", "   ", None):
        with pytest.raises(ValueError):
            ActiveJobExists(bad)  # type: ignore[arg-type]

    assert DuplicateApprovalId("  apr_1  ").approval_id == "apr_1"
    for bad_apr in ("", "   ", None):
        with pytest.raises(ValueError):
            DuplicateApprovalId(bad_apr)  # type: ignore[arg-type]


def test_job_coerce_job_id_and_hydrate_metadata() -> None:
    for bad_id in (None, "", "   ", True, False, 123):
        with pytest.raises(ValueError, match="job_id"):
            Job(
                job_id=bad_id,  # type: ignore[arg-type]
                workspace_id="ws-1",
                agent_id="agent-1",
                conversation_id="conv-1",
            )

    locale, sender, cfg = hydrate_job_metadata(
        {
            "locale": "  ",
            "sender": {"id": ""},
            "agent_config": {"tools": "not-a-list"},
        }
    )
    assert locale == "en"
    assert sender is None
    assert cfg is None

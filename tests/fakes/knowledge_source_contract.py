"""Reusable KnowledgeSourceRepository contract assertions shared by unit and live suites."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from felops.domain.ingestion import IngestionStatus, SourceType
from felops.domain.knowledge_source import KnowledgeSource
from felops.ports.knowledge_sources import KnowledgeSourceRepository


def _source(
    *,
    workspace_id: str,
    source_id: str = "101",
    agent_id: str = "12",
    source_type: SourceType = SourceType.TEXT,
    name: str = "faq",
) -> KnowledgeSource:
    return KnowledgeSource(
        workspace_id=workspace_id,
        source_id=source_id,
        agent_id=agent_id,
        type=source_type,
        name=name,
        status=IngestionStatus.PROCESSING,
        job_id="job-1",
    )


async def assert_add_returns_existing_unchanged_without_overwriting(
    repo: KnowledgeSourceRepository,
    workspace_factory: Callable[[], str],
) -> None:
    ws = workspace_factory()
    source = _source(workspace_id=ws)
    stored, created = await repo.add(source)
    assert created is True
    assert stored == source

    conflicting = source.model_copy(update={"name": "other", "job_id": "job-2"})
    again, created_again = await repo.add(conflicting)
    assert created_again is False
    assert again.name == "faq"
    assert again.job_id == "job-1"

    source_copy = await repo.get(ws, "101")
    assert source_copy == stored
    assert source_copy is not stored


async def assert_get_and_delete_are_workspace_scoped(
    repo: KnowledgeSourceRepository,
    workspace_factory: Callable[[], str],
) -> None:
    ws_a, ws_b = workspace_factory(), workspace_factory()
    await repo.add(_source(workspace_id=ws_a))
    await repo.add(_source(workspace_id=ws_b))

    assert await repo.get(ws_a, "101") is not None
    assert await repo.get(ws_a, "missing") is None
    assert await repo.get("ws-missing", "101") is None
    assert await repo.delete(ws_a, "101") is True
    assert await repo.get(ws_a, "101") is None
    assert await repo.get(ws_b, "101") is not None
    assert await repo.delete(ws_a, "101") is False
    assert await repo.delete(ws_b, "101") is True


async def assert_begin_attempt_preserves_dedupe_fields_and_clears_status(
    repo: KnowledgeSourceRepository,
    workspace_factory: Callable[[], str],
) -> None:
    ws = workspace_factory()
    await repo.add(_source(workspace_id=ws))
    ready = await repo.finish_attempt(
        ws,
        "101",
        job_id="job-1",
        status=IngestionStatus.READY,
        chunks=3,
        error=None,
        content_hash="hash-1",
        index_fingerprint="fingerprint-1",
    )
    assert ready is not None
    assert ready.status is IngestionStatus.READY

    assert await repo.begin_attempt(ws, "missing", job_id="job-2") is None
    with pytest.raises(ValueError):
        await repo.begin_attempt(ws, "101", job_id="   ")

    restarted = await repo.begin_attempt(ws, "101", job_id="job-2")
    assert restarted is not None
    assert restarted.status is IngestionStatus.PROCESSING
    assert restarted.chunks == 0
    assert restarted.error is None
    assert restarted.job_id == "job-2"
    assert restarted.content_hash == "hash-1"
    assert restarted.index_fingerprint == "fingerprint-1"
    assert restarted.updated_at >= ready.updated_at


async def assert_finish_attempt_is_job_id_fenced_and_validated(
    repo: KnowledgeSourceRepository,
    workspace_factory: Callable[[], str],
) -> None:
    ws = workspace_factory()
    await repo.add(_source(workspace_id=ws))
    await repo.begin_attempt(ws, "101", job_id="job-2")

    # A late result from the superseded attempt must be ignored.
    fenced = await repo.finish_attempt(
        ws,
        "101",
        job_id="job-1",
        status=IngestionStatus.READY,
        chunks=1,
        error=None,
        content_hash="hash-1",
        index_fingerprint="fingerprint-1",
    )
    assert fenced is None
    still_processing = await repo.get(ws, "101")
    assert still_processing is not None
    assert still_processing.status is IngestionStatus.PROCESSING
    assert still_processing.job_id == "job-2"

    with pytest.raises(ValueError):
        await repo.finish_attempt(
            ws,
            "101",
            job_id="job-2",
            status=IngestionStatus.READY,
            chunks=0,
            error=None,
            content_hash="hash-1",
            index_fingerprint="fingerprint-1",
        )
    with pytest.raises(ValueError):
        await repo.finish_attempt(
            ws,
            "101",
            job_id="job-2",
            status=IngestionStatus.FAILED,
            chunks=0,
            error=None,
            content_hash=None,
            index_fingerprint=None,
        )
    with pytest.raises(ValueError):
        await repo.finish_attempt(
            ws,
            "101",
            job_id="job-2",
            status=IngestionStatus.PROCESSING,
            chunks=0,
            error=None,
            content_hash=None,
            index_fingerprint=None,
        )

    failed = await repo.finish_attempt(
        ws,
        "101",
        job_id="job-2",
        status=IngestionStatus.FAILED,
        chunks=0,
        error="fetch_failed",
        content_hash=None,
        index_fingerprint=None,
    )
    assert failed is not None
    assert failed.status is IngestionStatus.FAILED
    assert failed.error == "fetch_failed"

    # Same job cannot finish a second time after the terminal write? The port fences by job_id
    # and the row remains owned by the same job; the service only finishes each job once.
    missing = await repo.finish_attempt(
        ws,
        "missing",
        job_id="job-2",
        status=IngestionStatus.FAILED,
        chunks=0,
        error="fetch_failed",
        content_hash=None,
        index_fingerprint=None,
    )
    assert missing is None


async def assert_list_for_agent_filters_workspace_and_agent_in_stable_order(
    repo: KnowledgeSourceRepository,
    workspace_factory: Callable[[], str],
) -> None:
    ws_a, ws_b = workspace_factory(), workspace_factory()
    await repo.add(_source(workspace_id=ws_a, source_id="103", agent_id="12"))
    await repo.add(_source(workspace_id=ws_a, source_id="101", agent_id="12"))
    await repo.add(_source(workspace_id=ws_a, source_id="102", agent_id="99"))
    await repo.add(_source(workspace_id=ws_b, source_id="101", agent_id="12"))

    listed = await repo.list_for_agent(ws_a, "12")
    assert [item.source_id for item in listed] == ["101", "103"]
    assert all(item.workspace_id == ws_a and item.agent_id == "12" for item in listed)
    assert await repo.list_for_agent(ws_a, "missing") == []
    other_workspace = await repo.list_for_agent(ws_b, "12")
    assert [item.source_id for item in other_workspace] == ["101"]

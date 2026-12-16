"""Offline unit tests for PostgresKnowledgeSourceRepository SQL wiring."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import pytest

from felops.adapters.postgres.knowledge_sources import PostgresKnowledgeSourceRepository
from felops.domain.ingestion import IngestionStatus, SourceType
from felops.domain.knowledge_source import KnowledgeSource


def _row(**overrides: Any) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    row = {
        "workspace_id": "ws-1",
        "source_id": "101",
        "agent_id": "12",
        "source_type": "text",
        "name": "faq",
        "status": "processing",
        "chunks": 0,
        "error": None,
        "content_hash": None,
        "index_fingerprint": None,
        "job_id": "job-1",
        "created_at": now,
        "updated_at": now,
    }
    row.update(overrides)
    return row


class _FakeCursor:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn
        self.rowcount = 0
        self._one: dict[str, Any] | None = None
        self._many: list[dict[str, Any]] = []

    async def __aenter__(self) -> _FakeCursor:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, query: str, params: dict[str, Any] | None = None) -> None:
        self._conn.calls.append((query, params or {}))
        self.rowcount, self._one, self._many = self._conn.dispatch(query, params or {})

    async def fetchone(self) -> dict[str, Any] | None:
        return self._one

    async def fetchall(self) -> list[dict[str, Any]]:
        return list(self._many)


class _FakeConn:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def cursor(self, row_factory: Any = None) -> _FakeCursor:
        return _FakeCursor(self)

    def dispatch(
        self, query: str, params: dict[str, Any]
    ) -> tuple[int, dict[str, Any] | None, list[dict[str, Any]]]:
        return self._handler(query, params)


class _FakePool:
    def __init__(self, handler) -> None:
        self.conn = _FakeConn(handler)

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[_FakeConn]:
        yield self.conn


def _source(**overrides: Any) -> KnowledgeSource:
    values: dict[str, Any] = {
        "workspace_id": "ws-1",
        "source_id": "101",
        "agent_id": "12",
        "type": SourceType.TEXT,
        "name": "faq",
        "status": IngestionStatus.PROCESSING,
        "job_id": "job-1",
    }
    values.update(overrides)
    return KnowledgeSource(**values)


@pytest.mark.asyncio
async def test_add_returns_created_row_and_conflict_returns_existing() -> None:
    def insert_handler(query: str, params: dict[str, Any]):
        if "INSERT INTO knowledge_sources" in query:
            assert "ON CONFLICT (workspace_id, source_id) DO NOTHING" in query
            assert "RETURNING" in query
            assert params["source_type"] == "text"
            assert params["created_at"] == params["updated_at"]
            return 1, _row(**{**params, "status": "processing"}), []
        raise AssertionError(query)

    pool = _FakePool(insert_handler)
    repo = PostgresKnowledgeSourceRepository(pool)  # type: ignore[arg-type]
    stored, created = await repo.add(_source())
    assert created is True
    assert stored.source_id == "101" and stored.job_id == "job-1"

    def conflict_handler(query: str, params: dict[str, Any]):
        if "INSERT INTO knowledge_sources" in query:
            return 0, None, []
        if "FROM knowledge_sources" in query and "source_id = %(source_id)s" in query:
            return 1, _row(name="existing", job_id="job-existing"), []
        raise AssertionError(query)

    conflict_repo = PostgresKnowledgeSourceRepository(
        _FakePool(conflict_handler)  # type: ignore[arg-type]
    )
    existing, created_again = await conflict_repo.add(_source(name="new"))
    assert created_again is False
    assert existing.name == "existing"
    assert existing.job_id == "job-existing"


@pytest.mark.asyncio
async def test_get_list_for_agent_and_delete_queries() -> None:
    def handler(query: str, params: dict[str, Any]):
        if "ORDER BY source_id ASC" in query:
            assert "workspace_id = %(workspace_id)s" in query
            assert "agent_id = %(agent_id)s" in query
            return 2, None, [_row(source_id="101"), _row(source_id="103")]
        if "DELETE FROM knowledge_sources" in query:
            return 1, None, []
        if "FROM knowledge_sources" in query:
            assert "workspace_id = %(workspace_id)s" in query
            assert "source_id = %(source_id)s" in query
            return 1, _row(), []
        raise AssertionError(query)

    pool = _FakePool(handler)
    repo = PostgresKnowledgeSourceRepository(pool)  # type: ignore[arg-type]
    loaded = await repo.get("ws-1", "101")
    assert loaded is not None and loaded.status is IngestionStatus.PROCESSING
    listed = await repo.list_for_agent("ws-1", "12")
    assert [item.source_id for item in listed] == ["101", "103"]
    assert await repo.delete("ws-1", "101") is True
    assert pool.conn.calls


@pytest.mark.asyncio
async def test_begin_and_finish_attempt_params_and_validation() -> None:
    def handler(query: str, params: dict[str, Any]):
        if "SET status = 'processing'" in query:
            assert params["job_id"] == "job-2"
            return 1, _row(
                status="processing",
                chunks=0,
                content_hash="hash-1",
                index_fingerprint="fp-1",
                job_id="job-2",
            ), []
        if "SET status = %(status)s" in query:
            assert "job_id = %(job_id)s" in query
            assert params["status"] == "ready"
            assert params["chunks"] == 2
            assert params["error"] is None
            assert params["content_hash"] == "hash-1"
            assert params["index_fingerprint"] == "fp-1"
            return 1, _row(
                status="ready",
                chunks=2,
                content_hash="hash-1",
                index_fingerprint="fp-1",
                job_id="job-2",
            ), []
        raise AssertionError(query)

    pool = _FakePool(handler)
    repo = PostgresKnowledgeSourceRepository(pool)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="job_id"):
        await repo.begin_attempt("ws-1", "101", job_id="   ")
    begun = await repo.begin_attempt("ws-1", "101", job_id="job-2")
    assert begun is not None and begun.job_id == "job-2"

    with pytest.raises(ValueError, match="ready"):
        await repo.finish_attempt(
            "ws-1",
            "101",
            job_id="job-2",
            status=IngestionStatus.READY,
            chunks=0,
            error=None,
            content_hash="hash-1",
            index_fingerprint="fp-1",
        )
    with pytest.raises(ValueError, match="ready or failed"):
        await repo.finish_attempt(
            "ws-1",
            "101",
            job_id="job-2",
            status=IngestionStatus.PROCESSING,
            chunks=0,
            error=None,
            content_hash=None,
            index_fingerprint=None,
        )
    finished = await repo.finish_attempt(
        "ws-1",
        "101",
        job_id="job-2",
        status=IngestionStatus.READY,
        chunks=2,
        error=None,
        content_hash="hash-1",
        index_fingerprint="fp-1",
    )
    assert finished is not None and finished.status is IngestionStatus.READY


@pytest.mark.asyncio
async def test_finish_attempt_fenced_returns_none() -> None:
    pool = _FakePool(lambda _q, _p: (0, None, []))
    repo = PostgresKnowledgeSourceRepository(pool)  # type: ignore[arg-type]
    result = await repo.finish_attempt(
        "ws-1",
        "101",
        job_id="stale-job",
        status=IngestionStatus.FAILED,
        chunks=0,
        error="fetch_failed",
        content_hash=None,
        index_fingerprint=None,
    )
    assert result is None
    assert "job_id = %(job_id)s" in pool.conn.calls[0][0]

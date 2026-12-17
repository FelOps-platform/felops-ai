"""Postgres-backed KnowledgeSourceRepository adapter (Task 3.11)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from psycopg.rows import dict_row

from felops.adapters.postgres.pool import PostgresPool
from felops.domain.ingestion import IngestionStatus, SourceType
from felops.domain.knowledge_source import KnowledgeSource, validate_state_invariants

_COLS = (
    "workspace_id, source_id, agent_id, source_type, name, status, chunks, error, "
    "content_hash, index_fingerprint, job_id, created_at, updated_at"
)

_INSERT = f"""
INSERT INTO knowledge_sources ({_COLS})
VALUES (
    %(workspace_id)s, %(source_id)s, %(agent_id)s, %(source_type)s, %(name)s,
    %(status)s, %(chunks)s, %(error)s, %(content_hash)s, %(index_fingerprint)s,
    %(job_id)s, %(created_at)s, %(updated_at)s
)
ON CONFLICT (workspace_id, source_id) DO NOTHING
RETURNING {_COLS}
"""

_GET = f"""
SELECT {_COLS}
  FROM knowledge_sources
 WHERE workspace_id = %(workspace_id)s AND source_id = %(source_id)s
"""

_BEGIN_ATTEMPT = f"""
UPDATE knowledge_sources
   SET status = 'processing',
       chunks = 0,
       error = NULL,
       job_id = %(job_id)s,
       updated_at = now()
 WHERE workspace_id = %(workspace_id)s AND source_id = %(source_id)s
RETURNING {_COLS}
"""

_FINISH_ATTEMPT = f"""
UPDATE knowledge_sources
   SET status = %(status)s,
       chunks = %(chunks)s,
       error = %(error)s,
       content_hash = %(content_hash)s,
       index_fingerprint = %(index_fingerprint)s,
       updated_at = now()
 WHERE workspace_id = %(workspace_id)s
   AND source_id = %(source_id)s
   AND job_id = %(job_id)s
RETURNING {_COLS}
"""

_LIST_FOR_AGENT = f"""
SELECT {_COLS}
  FROM knowledge_sources
 WHERE workspace_id = %(workspace_id)s AND agent_id = %(agent_id)s
 ORDER BY source_id ASC
"""

_DELETE = """
DELETE FROM knowledge_sources
 WHERE workspace_id = %(workspace_id)s AND source_id = %(source_id)s
"""


def _row_to_source(row: Mapping[str, Any]) -> KnowledgeSource:
    return KnowledgeSource(
        workspace_id=row["workspace_id"],
        source_id=row["source_id"],
        agent_id=row["agent_id"],
        type=SourceType(row["source_type"]),
        name=row["name"],
        status=IngestionStatus(row["status"]),
        chunks=row["chunks"],
        error=row["error"],
        content_hash=row["content_hash"],
        index_fingerprint=row["index_fingerprint"],
        job_id=row["job_id"],
        updated_at=row["updated_at"],
    )


def _validate_job_id(job_id: str) -> None:
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("job_id must not be blank")


class PostgresKnowledgeSourceRepository:
    """Postgres implementation of the knowledge-source repository port."""

    def __init__(self, pool: PostgresPool) -> None:
        self._pool = pool

    async def add(self, source: KnowledgeSource) -> tuple[KnowledgeSource, bool]:
        params = {
            "workspace_id": source.workspace_id,
            "source_id": source.source_id,
            "agent_id": source.agent_id,
            "source_type": source.type.value,
            "name": source.name,
            "status": source.status.value,
            "chunks": source.chunks,
            "error": source.error,
            "content_hash": source.content_hash,
            "index_fingerprint": source.index_fingerprint,
            "job_id": source.job_id,
            "created_at": source.updated_at,
            "updated_at": source.updated_at,
        }
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(_INSERT, params)
            inserted = await cur.fetchone()
            if inserted is not None:
                return _row_to_source(inserted), True
            await cur.execute(
                _GET,
                {"workspace_id": source.workspace_id, "source_id": source.source_id},
            )
            existing = await cur.fetchone()
        if existing is None:
            raise RuntimeError(
                "Knowledge source insert conflicted but existing row was not found"
            )
        return _row_to_source(existing), False

    async def get(self, workspace_id: str, source_id: str) -> KnowledgeSource | None:
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(_GET, {"workspace_id": workspace_id, "source_id": source_id})
            row = await cur.fetchone()
        return _row_to_source(row) if row is not None else None

    async def begin_attempt(
        self,
        workspace_id: str,
        source_id: str,
        *,
        job_id: str,
    ) -> KnowledgeSource | None:
        _validate_job_id(job_id)
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                _BEGIN_ATTEMPT,
                {
                    "workspace_id": workspace_id,
                    "source_id": source_id,
                    "job_id": job_id,
                },
            )
            row = await cur.fetchone()
        return _row_to_source(row) if row is not None else None

    async def finish_attempt(
        self,
        workspace_id: str,
        source_id: str,
        *,
        job_id: str,
        status: IngestionStatus,
        chunks: int,
        error: str | None,
        content_hash: str | None,
        index_fingerprint: str | None,
    ) -> KnowledgeSource | None:
        _validate_job_id(job_id)
        if status not in (IngestionStatus.READY, IngestionStatus.FAILED):
            raise ValueError("finish_attempt requires ready or failed status")
        validate_state_invariants(
            status=status,
            chunks=chunks,
            error=error,
            content_hash=content_hash,
            index_fingerprint=index_fingerprint,
        )
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                _FINISH_ATTEMPT,
                {
                    "workspace_id": workspace_id,
                    "source_id": source_id,
                    "job_id": job_id,
                    "status": status.value,
                    "chunks": chunks,
                    "error": error,
                    "content_hash": content_hash,
                    "index_fingerprint": index_fingerprint,
                },
            )
            row = await cur.fetchone()
        return _row_to_source(row) if row is not None else None

    async def list_for_agent(self, workspace_id: str, agent_id: str) -> list[KnowledgeSource]:
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                _LIST_FOR_AGENT,
                {"workspace_id": workspace_id, "agent_id": agent_id},
            )
            rows = await cur.fetchall()
        return [_row_to_source(row) for row in rows]

    async def delete(self, workspace_id: str, source_id: str) -> bool:
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                _DELETE,
                {"workspace_id": workspace_id, "source_id": source_id},
            )
            return cur.rowcount == 1

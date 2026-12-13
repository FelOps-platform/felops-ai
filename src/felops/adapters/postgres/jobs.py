"""Postgres-backed JobRepository adapter (Task 3.5)."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from felops.adapters.postgres.pool import PostgresPool
from felops.domain.job import (
    ALLOWED_FROM,
    ActiveJobExists,
    Job,
    JobStatus,
    JobType,
    validate_transition,
)
from felops.domain.workspace import WorkspaceContext

_COLS = (
    "job_id, workspace_id, conversation_id, agent_id, job_type, status, "
    "idempotency_key, approval_id, request, error, created_at, updated_at"
)

_INSERT = f"""
INSERT INTO jobs ({_COLS})
VALUES (
    %(job_id)s, %(workspace_id)s, %(conversation_id)s, %(agent_id)s,
    %(job_type)s, %(status)s, %(idempotency_key)s, %(approval_id)s,
    %(request)s, %(error)s, %(created_at)s, %(updated_at)s
)
ON CONFLICT (workspace_id, idempotency_key) WHERE idempotency_key IS NOT NULL DO NOTHING
"""
_BY_ID = f"SELECT {_COLS} FROM jobs WHERE workspace_id = %(ws)s AND job_id = %(job_id)s"
_BY_KEY = f"SELECT {_COLS} FROM jobs WHERE workspace_id = %(ws)s AND idempotency_key = %(key)s"
_BY_APPROVAL = (
    f"SELECT {_COLS} FROM jobs WHERE workspace_id = %(ws)s AND approval_id = %(approval_id)s"
)
_ACTIVE = (
    f"SELECT {_COLS} FROM jobs WHERE workspace_id = %(ws)s AND conversation_id = %(conv)s "
    "AND status IN ('queued', 'running')"
)
_TRANSITION = """
UPDATE jobs
   SET status = %(to)s,
       error = COALESCE(%(error)s, error),
       approval_id = COALESCE(%(approval_id)s, approval_id),
       updated_at = now()
 WHERE workspace_id = %(ws)s AND job_id = %(job_id)s AND status = ANY(%(from)s::text[])
"""


def _parse_uuid(job_id: UUID | str) -> UUID | None:
    if isinstance(job_id, UUID):
        return job_id
    try:
        return UUID(str(job_id))
    except ValueError:
        return None


class PostgresJobRepository:
    """Postgres implementation of :class:`felops.ports.jobs.JobRepository`."""

    def __init__(self, pool: PostgresPool) -> None:
        self._pool = pool

    async def _one(self, sql: str, params: dict[str, Any]) -> Job | None:
        async with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, params)
            row = await cur.fetchone()
        if row is None:
            return None
        return Job(
            **{
                **row,
                "job_id": str(row["job_id"]),
                "job_type": JobType(row["job_type"]),
                "status": JobStatus(row["status"]),
            }
        )

    async def create(
        self,
        ctx: WorkspaceContext,
        *,
        job_type: JobType,
        conversation_id: str,
        agent_id: str,
        request: dict[str, Any],
        idempotency_key: str | None = None,
    ) -> tuple[Job, bool]:
        if idempotency_key is not None:
            existing = await self._one(_BY_KEY, {"ws": ctx.workspace_id, "key": idempotency_key})
            if existing is not None:
                return existing, False

        job = Job.new(
            ctx,
            job_type=job_type,
            conversation_id=conversation_id,
            agent_id=agent_id,
            request=request,
            idempotency_key=idempotency_key,
        )
        params = {
            "job_id": UUID(job.job_id),
            "workspace_id": job.workspace_id,
            "conversation_id": job.conversation_id,
            "agent_id": job.agent_id,
            "job_type": job.job_type.value,
            "status": job.status.value,
            "idempotency_key": job.idempotency_key,
            "approval_id": None,
            "request": Jsonb(job.request),
            "error": None,
            "created_at": job.created_at,
            "updated_at": job.updated_at,
        }
        for attempt in range(2):
            try:
                async with self._pool.connection() as conn:
                    cur = await conn.execute(_INSERT, params)
                    inserted = cur.rowcount == 1
                break
            except UniqueViolation as exc:
                if idempotency_key is not None:
                    stored = await self._one(
                        _BY_KEY, {"ws": ctx.workspace_id, "key": idempotency_key}
                    )
                    if stored is not None:
                        return stored, False
                active = await self._one(_ACTIVE, {"ws": ctx.workspace_id, "conv": conversation_id})
                if active is not None:
                    raise ActiveJobExists(active.job_id) from exc
                if attempt == 1:
                    raise

        if inserted:
            return job, True
        stored = await self._one(_BY_KEY, {"ws": ctx.workspace_id, "key": idempotency_key})
        assert stored is not None
        return stored, False

    async def get(self, ctx: WorkspaceContext, job_id: UUID | str) -> Job | None:
        parsed = _parse_uuid(job_id)
        if parsed is None:
            return None
        return await self._one(_BY_ID, {"ws": ctx.workspace_id, "job_id": parsed})

    async def find_by_approval_id(self, ctx: WorkspaceContext, approval_id: str) -> Job | None:
        return await self._one(_BY_APPROVAL, {"ws": ctx.workspace_id, "approval_id": approval_id})

    async def transition(
        self,
        ctx: WorkspaceContext,
        job_id: UUID | str,
        to: JobStatus,
        *,
        error: str | None = None,
        approval_id: str | None = None,
    ) -> bool:
        validate_transition(to, approval_id)
        parsed = _parse_uuid(job_id)
        if parsed is None:
            return False
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                _TRANSITION,
                {
                    "to": to.value,
                    "error": error,
                    "approval_id": approval_id,
                    "ws": ctx.workspace_id,
                    "job_id": parsed,
                    "from": [s.value for s in ALLOWED_FROM[to]],
                },
            )
            updated = cur.rowcount == 1
        return updated

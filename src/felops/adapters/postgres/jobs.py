"""Postgres-backed JobRepository adapter (Task 3.5)."""

from __future__ import annotations

import copy
import uuid
from collections.abc import Mapping
from typing import Any
from uuid import UUID

from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from felops.adapters.postgres.pool import PostgresPool
from felops.domain.job import (
    ALLOWED_FROM,
    ActiveJobExists,
    DuplicateApprovalId,
    Job,
    JobStatus,
    JobType,
    hydrate_job_metadata,
    validate_transition,
)
from felops.domain.workspace import WorkspaceContext

_COLS = (
    "job_id, workspace_id, conversation_id, agent_id, job_type, status, "
    "idempotency_key, approval_id, request, error, created_at, updated_at, finished_at"
)

_INSERT = f"""
INSERT INTO jobs ({_COLS})
VALUES (
    %(job_id)s, %(workspace_id)s, %(conversation_id)s, %(agent_id)s,
    %(job_type)s, %(status)s, %(idempotency_key)s, %(approval_id)s,
    %(request)s, %(error)s, now(), now(), NULL
)
ON CONFLICT (workspace_id, idempotency_key) WHERE idempotency_key IS NOT NULL DO NOTHING
RETURNING {_COLS}
"""
_ADVISORY_LOCK = "SELECT pg_advisory_xact_lock(hashtextextended(%(lock_key)s, 0))"
_BY_ID = f"SELECT {_COLS} FROM jobs WHERE workspace_id = %(ws)s AND job_id = %(job_id)s"
_BY_KEY = f"SELECT {_COLS} FROM jobs WHERE workspace_id = %(ws)s AND idempotency_key = %(key)s"
_BY_APPROVAL = (
    f"SELECT {_COLS} FROM jobs WHERE workspace_id = %(ws)s AND approval_id = %(approval_id)s"
)
_ACTIVE_RESUME_BY_APPROVAL = (
    f"SELECT {_COLS} FROM jobs WHERE workspace_id = %(ws)s AND conversation_id = %(conv)s "
    "AND job_type = 'resume' AND status IN ('queued', 'running') "
    "AND request->>'approval_id' = %(approval_id)s ORDER BY created_at LIMIT 1"
)
_ACTIVE = (
    f"SELECT {_COLS} FROM jobs WHERE workspace_id = %(ws)s AND conversation_id = %(conv)s "
    "AND status IN ('queued', 'running') AND job_type IN ('interactive', 'resume') LIMIT 1"
)
_OPEN_INTERACTIVE = (
    f"SELECT {_COLS} FROM jobs WHERE workspace_id = %(ws)s AND conversation_id = %(conv)s "
    "AND ((status IN ('queued', 'running') AND job_type IN ('interactive', 'resume')) "
    "OR status = 'waiting_approval') LIMIT 1"
)
_WAITING = (
    f"SELECT {_COLS} FROM jobs WHERE workspace_id = %(ws)s AND conversation_id = %(conv)s "
    "AND status = 'waiting_approval' LIMIT 1"
)
_TRANSITION = """
UPDATE jobs
   SET status = %(to)s,
       error = COALESCE(%(error)s, error),
       approval_id = COALESCE(%(approval_id)s, approval_id),
       updated_at = now(),
       finished_at = CASE WHEN %(to)s IN ('done', 'failed') THEN now() ELSE finished_at END
 WHERE workspace_id = %(ws)s AND job_id = %(job_id)s AND status = ANY(%(from)s::text[])
"""

_CONVERSATION_CONSTRAINTS = frozenset(
    {
        "jobs_one_active_per_conversation_uq",
        "jobs_one_waiting_approval_per_conversation_uq",
        "jobs_one_interactive_open_per_conversation_uq",
    }
)


def _parse_uuid(job_id: UUID | str) -> UUID | None:
    if isinstance(job_id, UUID):
        return job_id
    try:
        return UUID(str(job_id))
    except ValueError:
        return None


def _row_to_job(row: Mapping[str, Any]) -> Job:
    raw_request = row["request"]
    request = copy.deepcopy(dict(raw_request)) if isinstance(raw_request, Mapping) else {}
    locale, sender, agent_config = hydrate_job_metadata(request)
    return Job(
        job_id=str(row["job_id"]),
        workspace_id=row["workspace_id"],
        conversation_id=row["conversation_id"],
        agent_id=row["agent_id"],
        job_type=JobType(row["job_type"]),
        status=JobStatus(row["status"]),
        idempotency_key=row["idempotency_key"],
        approval_id=row["approval_id"],
        request=request,
        error=row["error"],
        locale=locale,
        sender=sender,
        agent_config=agent_config,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        finished_at=row["finished_at"],
    )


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
        return _row_to_job(row)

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
        if idempotency_key is not None and not idempotency_key.strip():
            raise ValueError("idempotency_key must not be blank")

        request_copy = copy.deepcopy(dict(request))
        params = {
            "job_id": uuid.uuid4(),
            "workspace_id": ctx.workspace_id,
            "conversation_id": conversation_id,
            "agent_id": agent_id,
            "job_type": job_type.value,
            "status": JobStatus.QUEUED.value,
            "idempotency_key": idempotency_key,
            "approval_id": None,
            "request": Jsonb(request_copy),
            "error": None,
        }

        inserted_row: Mapping[str, Any] | None = None
        for attempt in range(2):
            try:
                async with (
                    self._pool.transaction() as conn,
                    conn.cursor(row_factory=dict_row) as cur,
                ):
                    if job_type in (JobType.INTERACTIVE, JobType.RESUME):
                        await cur.execute(
                            _ADVISORY_LOCK,
                            {"lock_key": f"{ctx.workspace_id}:{conversation_id}"},
                        )
                    if idempotency_key is not None:
                        await cur.execute(
                            _BY_KEY,
                            {"ws": ctx.workspace_id, "key": idempotency_key},
                        )
                        existing_row = await cur.fetchone()
                        if existing_row is not None:
                            return _row_to_job(existing_row), False

                    if job_type is JobType.INTERACTIVE:
                        await cur.execute(
                            _OPEN_INTERACTIVE,
                            {"ws": ctx.workspace_id, "conv": conversation_id},
                        )
                        blocking_row = await cur.fetchone()
                        if blocking_row is not None:
                            raise ActiveJobExists(blocking_row["job_id"])
                    elif job_type is JobType.RESUME:
                        await cur.execute(
                            _ACTIVE,
                            {"ws": ctx.workspace_id, "conv": conversation_id},
                        )
                        blocking_row = await cur.fetchone()
                        if blocking_row is not None:
                            raise ActiveJobExists(blocking_row["job_id"])

                    await cur.execute(_INSERT, params)
                    inserted_row = await cur.fetchone()
                break
            except UniqueViolation as exc:
                constraint_name = getattr(getattr(exc, "diag", None), "constraint_name", None)
                if constraint_name == "jobs_idempotency_uq" or (
                    constraint_name is None and idempotency_key is not None
                ):
                    stored = await self._one(
                        _BY_KEY, {"ws": ctx.workspace_id, "key": idempotency_key}
                    )
                    if stored is not None:
                        return stored, False
                    if constraint_name == "jobs_idempotency_uq":
                        raise RuntimeError(
                            "Idempotency unique constraint violated without visible existing job"
                        ) from exc

                if constraint_name in _CONVERSATION_CONSTRAINTS or constraint_name is None:
                    blocking_sql = (
                        _OPEN_INTERACTIVE
                        if job_type is JobType.INTERACTIVE
                        else (_ACTIVE if job_type is JobType.RESUME else _WAITING)
                    )
                    blocking = await self._one(
                        blocking_sql, {"ws": ctx.workspace_id, "conv": conversation_id}
                    )
                    if blocking is not None:
                        raise ActiveJobExists(blocking.job_id) from exc
                    if attempt == 0 and constraint_name is not None:
                        continue
                    raise RuntimeError(
                        f"Unique constraint {constraint_name} violated without visible blocking job"
                    ) from exc

                raise RuntimeError(
                    f"Unexpected unique constraint violation: {constraint_name}"
                ) from exc

        if inserted_row is not None:
            return _row_to_job(inserted_row), True

        stored = await self._one(_BY_KEY, {"ws": ctx.workspace_id, "key": idempotency_key})
        if stored is None:
            raise RuntimeError(
                "Job insert conflicted on idempotency_key but existing row was not found"
            )
        return stored, False

    async def get(self, ctx: WorkspaceContext, job_id: UUID | str) -> Job | None:
        parsed = _parse_uuid(job_id)
        if parsed is None:
            return None
        return await self._one(_BY_ID, {"ws": ctx.workspace_id, "job_id": parsed})

    async def find_by_approval_id(self, ctx: WorkspaceContext, approval_id: str) -> Job | None:
        clean = approval_id.strip()
        if not clean:
            return None
        return await self._one(_BY_APPROVAL, {"ws": ctx.workspace_id, "approval_id": clean})

    async def find_active_resume_by_approval_id(
        self, ctx: WorkspaceContext, conversation_id: str, approval_id: str
    ) -> Job | None:
        clean = approval_id.strip()
        if not clean or not conversation_id.strip():
            return None
        return await self._one(
            _ACTIVE_RESUME_BY_APPROVAL,
            {"ws": ctx.workspace_id, "conv": conversation_id, "approval_id": clean},
        )

    async def transition(
        self,
        ctx: WorkspaceContext,
        job_id: UUID | str,
        to: JobStatus,
        *,
        error: str | None = None,
        approval_id: str | None = None,
    ) -> bool:
        validate_transition(to, approval_id, error=error)
        clean_approval_id = approval_id.strip() if approval_id is not None else None
        parsed = _parse_uuid(job_id)
        if parsed is None:
            return False
        try:
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    _TRANSITION,
                    {
                        "to": to.value,
                        "error": error,
                        "approval_id": clean_approval_id,
                        "ws": ctx.workspace_id,
                        "job_id": parsed,
                        "from": [s.value for s in ALLOWED_FROM[to]],
                    },
                )
                return cur.rowcount == 1
        except UniqueViolation as exc:
            constraint_name = getattr(getattr(exc, "diag", None), "constraint_name", None)
            if constraint_name == "jobs_approval_uq" and clean_approval_id is not None:
                raise DuplicateApprovalId(clean_approval_id) from exc
            if constraint_name == "jobs_one_waiting_approval_per_conversation_uq":
                current = await self._one(_BY_ID, {"ws": ctx.workspace_id, "job_id": parsed})
                waiting = (
                    await self._one(
                        _WAITING,
                        {"ws": ctx.workspace_id, "conv": current.conversation_id},
                    )
                    if current is not None
                    else None
                )
                raise ActiveJobExists(waiting.job_id if waiting is not None else parsed) from exc
            raise RuntimeError(
                f"Unexpected unique constraint violation during job transition: {constraint_name}"
            ) from exc

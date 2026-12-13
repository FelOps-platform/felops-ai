"""In-memory JobRepository implementation for tests and local/Postgres-free runs."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from felops.domain.job import (
    ACTIVE_STATUSES,
    ALLOWED_FROM,
    ActiveJobExists,
    Job,
    JobStatus,
    JobType,
    validate_transition,
)
from felops.domain.workspace import WorkspaceContext


class InMemoryJobRepository:
    """In-memory implementation of :class:`felops.ports.jobs.JobRepository`."""

    def __init__(self) -> None:
        self._jobs: dict[tuple[str, str], Job] = {}

    def _in(self, ctx: WorkspaceContext) -> Iterator[Job]:
        return (job for (ws, _), job in self._jobs.items() if ws == ctx.workspace_id)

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
            for existing in self._in(ctx):
                if existing.idempotency_key == idempotency_key:
                    return existing, False
        for existing in self._in(ctx):
            if existing.conversation_id == conversation_id and existing.status in ACTIVE_STATUSES:
                raise ActiveJobExists(existing.job_id)
        job = Job.new(
            ctx,
            job_type=job_type,
            conversation_id=conversation_id,
            agent_id=agent_id,
            request=request,
            idempotency_key=idempotency_key,
        )
        self._jobs[(ctx.workspace_id, job.job_id)] = job
        return job, True

    async def get(self, ctx: WorkspaceContext, job_id: UUID | str) -> Job | None:
        return self._jobs.get((ctx.workspace_id, str(job_id)))

    async def find_by_approval_id(self, ctx: WorkspaceContext, approval_id: str) -> Job | None:
        return next((job for job in self._in(ctx) if job.approval_id == approval_id), None)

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
        key = (ctx.workspace_id, str(job_id))
        job = self._jobs.get(key)
        if job is None or job.status not in ALLOWED_FROM[to]:
            return False
        now = datetime.now(timezone.utc)
        updates: dict[str, Any] = {
            "status": to,
            "error": error if error is not None else job.error,
            "approval_id": approval_id if approval_id is not None else job.approval_id,
            "updated_at": now,
        }
        if to in {JobStatus.DONE, JobStatus.FAILED}:
            updates["finished_at"] = now
        self._jobs[key] = job.model_copy(update=updates)
        return True

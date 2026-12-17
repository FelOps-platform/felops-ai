"""In-memory JobRepository implementation for tests and local/Postgres-free runs."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from felops.domain.job import (
    ACTIVE_STATUSES,
    ALLOWED_FROM,
    ActiveJobExists,
    DuplicateApprovalId,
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
        if idempotency_key is not None and not idempotency_key.strip():
            raise ValueError("idempotency_key must not be blank")

        if idempotency_key is not None:
            for existing in self._in(ctx):
                if existing.idempotency_key == idempotency_key:
                    return existing.model_copy(deep=True), False

        for existing in self._in(ctx):
            if existing.conversation_id != conversation_id:
                continue
            if job_type is JobType.INTERACTIVE and (
                (
                    existing.job_type in {JobType.INTERACTIVE, JobType.RESUME}
                    and existing.status in ACTIVE_STATUSES
                )
                or existing.status is JobStatus.WAITING_APPROVAL
            ):
                raise ActiveJobExists(existing.job_id)
            if (
                job_type is JobType.RESUME
                and existing.job_type in {JobType.INTERACTIVE, JobType.RESUME}
                and existing.status in ACTIVE_STATUSES
            ):
                raise ActiveJobExists(existing.job_id)

        job = Job.new(
            ctx,
            job_type=job_type,
            conversation_id=conversation_id,
            agent_id=agent_id,
            request=request,
            idempotency_key=idempotency_key,
        )
        self._jobs[(ctx.workspace_id, job.job_id)] = job.model_copy(deep=True)
        return job.model_copy(deep=True), True

    async def get(self, ctx: WorkspaceContext, job_id: UUID | str) -> Job | None:
        job = self._jobs.get((ctx.workspace_id, str(job_id)))
        return job.model_copy(deep=True) if job is not None else None

    async def find_by_approval_id(self, ctx: WorkspaceContext, approval_id: str) -> Job | None:
        clean = approval_id.strip()
        if not clean:
            return None
        found = next((job for job in self._in(ctx) if job.approval_id == clean), None)
        return found.model_copy(deep=True) if found is not None else None

    async def find_active_resume_by_approval_id(
        self, ctx: WorkspaceContext, conversation_id: str, approval_id: str
    ) -> Job | None:
        clean = approval_id.strip()
        if not clean or not conversation_id.strip():
            return None
        for job in self._in(ctx):
            if (
                job.job_type is JobType.RESUME
                and job.status in ACTIVE_STATUSES
                and job.conversation_id == conversation_id
                and isinstance(job.request, Mapping)
                and job.request.get("approval_id") == clean
            ):
                return job.model_copy(deep=True)
        return None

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
        key = (ctx.workspace_id, str(job_id))
        job = self._jobs.get(key)
        if job is None or job.status not in ALLOWED_FROM[to]:
            return False

        if to is JobStatus.WAITING_APPROVAL and clean_approval_id is not None:
            for other in self._in(ctx):
                if other.job_id == job.job_id:
                    continue
                if other.approval_id == clean_approval_id:
                    raise DuplicateApprovalId(clean_approval_id)
                if (
                    other.conversation_id == job.conversation_id
                    and other.status is JobStatus.WAITING_APPROVAL
                ):
                    raise ActiveJobExists(other.job_id)

        now = datetime.now(timezone.utc)
        updates: dict[str, Any] = {
            "status": to,
            "error": error if error is not None else job.error,
            "approval_id": clean_approval_id if clean_approval_id is not None else job.approval_id,
            "updated_at": now,
        }
        if to in {JobStatus.DONE, JobStatus.FAILED}:
            updates["finished_at"] = now
        self._jobs[key] = job.model_copy(update=updates, deep=True)
        return True

"""Repository port for durable Job persistence (§2.2, §2.3, Contract §3.1, §8)."""

from __future__ import annotations

from typing import Any, Protocol
from uuid import UUID

from felops.domain.job import Job, JobStatus, JobType
from felops.domain.workspace import WorkspaceContext


class JobRepository(Protocol):
    """Workspace-scoped persistence port for async graph jobs."""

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
        """Insert a queued job and return ``(job, created)``.

        If ``idempotency_key`` is already stored for ``ctx.workspace_id``, returns
        ``(stored_job, False)`` without inserting a new row.
        If another ``queued`` or ``running`` job exists on ``conversation_id`` in
        ``ctx.workspace_id``, raises ``ActiveJobExists``.
        """

    async def get(self, ctx: WorkspaceContext, job_id: UUID | str) -> Job | None:
        """Return the job if it exists in ``ctx.workspace_id``, else ``None``."""

    async def find_by_approval_id(self, ctx: WorkspaceContext, approval_id: str) -> Job | None:
        """Return the job paused on ``approval_id`` in ``ctx.workspace_id``, else ``None``."""

    async def transition(
        self,
        ctx: WorkspaceContext,
        job_id: UUID | str,
        to: JobStatus,
        *,
        error: str | None = None,
        approval_id: str | None = None,
    ) -> bool:
        """Transition ``job_id`` to ``to`` if its current status is in ``ALLOWED_FROM[to]``.

        Returns ``True`` if updated, ``False`` if missing, owned by another workspace,
        or the transition is not allowed from the current status.
        """

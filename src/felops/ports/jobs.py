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

        Raises ``ValueError`` if ``idempotency_key`` is not ``None`` and is blank/whitespace.
        If ``idempotency_key`` is already stored for ``ctx.workspace_id``, returns
        ``(stored_job, False)`` without inserting a new row.

        Concurrency rules on ``(ctx.workspace_id, conversation_id)``:
        - For ``JobType.INTERACTIVE``, if any ``queued``, ``running``, or ``waiting_approval``
          job exists on the conversation, raises ``ActiveJobExists``.
        - For ``JobType.RESUME``, allowed while a job is ``waiting_approval``; raises
          ``ActiveJobExists`` if another ``queued`` or ``running`` interactive/resume job
          exists on the conversation.
        """

    async def get(self, ctx: WorkspaceContext, job_id: UUID | str) -> Job | None:
        """Return the job if it exists in ``ctx.workspace_id``, else ``None``."""

    async def find_by_approval_id(self, ctx: WorkspaceContext, approval_id: str) -> Job | None:
        """Return the job matching ``(ctx.workspace_id, approval_id)`` regardless of status.

        Callers that require an active pause (such as Task 3.4 approval resume) must
        verify ``job.status is JobStatus.WAITING_APPROVAL``.
        """

    async def find_active_resume_by_approval_id(
        self, ctx: WorkspaceContext, conversation_id: str, approval_id: str
    ) -> Job | None:
        """Return the queued/running ``resume`` job for an approval on a conversation.

        Resume jobs keep the originating ``approval_id`` in their request snapshot
        because the jobs ``approval_id`` column stays bound to the paused job.
        """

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

        Validates arguments via ``validate_transition(to, approval_id, error=error)``:
        ``error`` is accepted only when ``to is JobStatus.FAILED``, and a non-blank
        (stripped) ``approval_id`` is required when and only when
        ``to is JobStatus.WAITING_APPROVAL``.

        Raises ``DuplicateApprovalId`` if ``(ctx.workspace_id, approval_id)`` is already
        assigned to another job, and ``ActiveJobExists`` if entering ``waiting_approval``
        while another ``waiting_approval`` job already exists on the conversation.

        Returns ``True`` if updated, ``False`` if missing, owned by another workspace,
        or the transition is not allowed from the current status.
        """

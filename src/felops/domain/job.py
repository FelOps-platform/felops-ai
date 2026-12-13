"""Job value objects and transition rules for the async pipeline (§2.2).

A Job tracks a single graph run. Its status lifecycle:
    queued → running → done | failed | waiting_approval
    waiting_approval → done | failed
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from felops.domain.agent import AgentConfig
from felops.domain.workspace import WorkspaceContext


class JobStatus(StrEnum):
    """Job lifecycle states (§2.2, Contract §8)."""

    QUEUED = "queued"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    DONE = "done"
    FAILED = "failed"


class JobType(StrEnum):
    """Job types (§2.2).

    interactive: live chat turn.
    resume:      post-approval resume (task 3.4).
    ingest:      parse, chunk, embed (task 1.9).
    """

    INTERACTIVE = "interactive"
    RESUME = "resume"
    INGEST = "ingest"


# Target status -> statuses it may be entered from. QUEUED is never a target.
ALLOWED_FROM: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.RUNNING: frozenset({JobStatus.QUEUED}),
    JobStatus.WAITING_APPROVAL: frozenset({JobStatus.RUNNING}),
    JobStatus.DONE: frozenset({JobStatus.RUNNING, JobStatus.WAITING_APPROVAL}),
    JobStatus.FAILED: frozenset({JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.WAITING_APPROVAL}),
}
ACTIVE_STATUSES: frozenset[JobStatus] = frozenset({JobStatus.QUEUED, JobStatus.RUNNING})


def validate_transition(to: JobStatus, approval_id: str | None) -> None:
    """Validate transition target and approval_id invariants across all repositories."""
    if to not in ALLOWED_FROM:
        raise ValueError(f"cannot transition to {to}")
    if (approval_id is not None) != (to is JobStatus.WAITING_APPROVAL):
        raise ValueError("approval_id is required for, and only allowed with, waiting_approval")


class ActiveJobExists(Exception):
    """Raised when another queued/running job exists on the conversation (contract: 409)."""

    def __init__(self, job_id: UUID | str) -> None:
        parsed = job_id if isinstance(job_id, UUID) else UUID(str(job_id))
        super().__init__(str(parsed))
        self.job_id: UUID = parsed


class JobSender(BaseModel, frozen=True):
    """Message sender snapshot stored on Job."""

    id: str = Field(min_length=1)
    name: str = ""


class Job(BaseModel):
    """A tracked graph run."""

    job_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    job_type: JobType = JobType.INTERACTIVE
    status: JobStatus = JobStatus.QUEUED
    workspace_id: str
    agent_id: str
    conversation_id: str
    idempotency_key: str | None = None
    approval_id: str | None = None
    request: dict[str, Any] = Field(default_factory=dict)
    # Stored on Job in P1 just to be ready for P4 (Arabic normalization); unused in P1.
    locale: str = "en"
    # Stored on Job in P1 just to be ready for P4 / downstream attribution; unused in P1.
    sender: JobSender | None = None
    # Run-scoped snapshot of agent_config kept on the job row for recovery (§2.2, §4.3).
    agent_config: AgentConfig | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
    error: str | None = None

    @field_validator("job_id", mode="before")
    @classmethod
    def _coerce_job_id(cls, value: Any) -> str:
        if isinstance(value, UUID):
            return str(value)
        return str(value)

    @classmethod
    def new(
        cls,
        ctx: WorkspaceContext,
        *,
        job_type: JobType,
        conversation_id: str,
        agent_id: str,
        request: dict[str, Any],
        idempotency_key: str | None = None,
        locale: str = "en",
        sender: JobSender | None = None,
        agent_config: AgentConfig | None = None,
    ) -> Job:
        """Create a new queued Job scoped to ``ctx``."""
        now = datetime.now(timezone.utc)
        return cls(
            job_id=str(uuid.uuid4()),
            workspace_id=ctx.workspace_id,
            conversation_id=conversation_id,
            agent_id=agent_id,
            job_type=job_type,
            status=JobStatus.QUEUED,
            request=request,
            idempotency_key=idempotency_key,
            locale=locale,
            sender=sender,
            agent_config=agent_config,
            created_at=now,
            updated_at=now,
        )

"""Job value objects and transition rules for the async pipeline (§2.2).

A Job tracks a single graph run. Its status lifecycle:
    queued → running → done | failed | waiting_approval
    waiting_approval → done | failed
"""

from __future__ import annotations

import copy
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, ValidationError, field_validator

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


def validate_transition(
    to: JobStatus,
    approval_id: str | None,
    error: str | None = None,
) -> None:
    """Validate transition target, approval_id, and error invariants across repositories."""
    if to not in ALLOWED_FROM:
        raise ValueError(f"cannot transition to {to}")
    if to is JobStatus.WAITING_APPROVAL:
        if not isinstance(approval_id, str) or not approval_id.strip():
            raise ValueError(
                "approval_id must be a non-blank string when transitioning to waiting_approval"
            )
    elif approval_id is not None:
        raise ValueError("approval_id is only allowed when transitioning to waiting_approval")
    if error is not None and to is not JobStatus.FAILED:
        raise ValueError("error is only allowed when transitioning to failed")


class DuplicateApprovalId(Exception):
    """Raised when an approval_id is already assigned to another job in the workspace."""

    def __init__(self, approval_id: str) -> None:
        cleaned = approval_id.strip() if isinstance(approval_id, str) else ""
        if not cleaned:
            raise ValueError("approval_id must be a non-blank string")
        super().__init__(cleaned)
        self.approval_id: str = cleaned


class ActiveJobExists(Exception):
    """Raised when a blocking active or waiting job exists on the conversation (contract: 409)."""

    def __init__(self, job_id: UUID | str) -> None:
        if isinstance(job_id, UUID):
            normalized = str(job_id)
        elif isinstance(job_id, str) and job_id.strip():
            normalized = job_id.strip()
        else:
            raise ValueError("job_id must be a UUID or non-blank string")
        super().__init__(normalized)
        self.job_id: str = normalized


class JobSender(BaseModel, frozen=True):
    """Message sender snapshot stored on Job."""

    id: str = Field(min_length=1)
    name: str = ""


def hydrate_job_metadata(
    request: Mapping[str, Any] | None,
) -> tuple[str, JobSender | None, AgentConfig | None]:
    """Safely extract locale, sender, and agent_config from a persisted request payload."""
    if not isinstance(request, Mapping):
        return ("en", None, None)

    raw_locale = request.get("locale")
    locale = raw_locale.strip() if isinstance(raw_locale, str) and raw_locale.strip() else "en"

    sender: JobSender | None = None
    raw_sender = request.get("sender")
    if isinstance(raw_sender, JobSender):
        sender = raw_sender
    elif isinstance(raw_sender, Mapping):
        try:
            sender = JobSender.model_validate(raw_sender)
        except ValidationError:
            sender = None

    agent_config: AgentConfig | None = None
    raw_cfg = request.get("agent_config")
    if isinstance(raw_cfg, AgentConfig):
        agent_config = raw_cfg.model_copy(deep=True)
    elif isinstance(raw_cfg, Mapping) and raw_cfg:
        try:
            agent_config = AgentConfig.model_validate(raw_cfg)
        except ValidationError:
            agent_config = None

    return (locale, sender, agent_config)


class Job(BaseModel):
    """A tracked graph run.

    Attributes:
        job_id:          Unique job identifier returned in the 202 response.
        job_type:        interactive | resume | ingest.
        status:          Current lifecycle state.
        workspace_id:    Workspace isolation key.
        agent_id:        Agent that owns this run.
        conversation_id: Conversation thread this job belongs to.
        idempotency_key: The Idempotency-Key header value (workspace-scoped).
        approval_id:     Approval associated with this job, if any.
        request:         Original JSON-serializable request payload snapshot.
        locale:          BCP-47 locale from the request; stored on Job now just
                         to be ready for P4 (e.g. Arabic normalization); unused in P1.
        sender:          Sender metadata from the request; stored on Job now just
                         to be ready for P4 / downstream attribution; unused in P1.
        agent_config:    Run-scoped snapshot of agent_config kept on the job row.
        created_at:      When the job was created.
        updated_at:      When the job was last updated.
        finished_at:     When the job reached a terminal state (done/failed).
        error:           Error message if status is 'failed'.
    """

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
        if isinstance(value, str) and value.strip():
            return value.strip()
        raise ValueError("job_id must be a UUID or non-blank string")

    @classmethod
    def new(
        cls,
        ctx: WorkspaceContext,
        *,
        job_type: JobType,
        conversation_id: str,
        agent_id: str,
        request: Mapping[str, Any],
        idempotency_key: str | None = None,
        locale: str | None = None,
        sender: JobSender | None = None,
        agent_config: AgentConfig | None = None,
    ) -> Job:
        """Create a new queued Job scoped to ``ctx`` with hydrated metadata."""
        now = datetime.now(timezone.utc)
        request_copy = copy.deepcopy(dict(request))
        hydrated_locale, hydrated_sender, hydrated_config = hydrate_job_metadata(request_copy)
        resolved_locale = (
            locale.strip() if isinstance(locale, str) and locale.strip() else hydrated_locale
        )
        resolved_sender = sender if sender is not None else hydrated_sender
        resolved_config = (
            agent_config.model_copy(deep=True)
            if agent_config is not None
            else hydrated_config
        )
        return cls(
            job_id=str(uuid.uuid4()),
            workspace_id=ctx.workspace_id,
            conversation_id=conversation_id,
            agent_id=agent_id,
            job_type=job_type,
            status=JobStatus.QUEUED,
            request=request_copy,
            idempotency_key=idempotency_key,
            locale=resolved_locale,
            sender=resolved_sender,
            agent_config=resolved_config,
            created_at=now,
            updated_at=now,
        )

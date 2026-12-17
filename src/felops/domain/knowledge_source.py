"""Stored state of one knowledge source. The ``ref`` is never stored.

The Backend owns the numeric source ID; this record keeps its normalized string form.
"""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field, model_validator

from felops.domain.ingestion import IngestionStatus, SourceType


def validate_state_invariants(
    *,
    status: IngestionStatus,
    chunks: int,
    error: str | None,
    content_hash: str | None,
    index_fingerprint: str | None,
) -> None:
    """Validate the shared status-machine invariants across adapters."""
    if isinstance(chunks, bool) or not isinstance(chunks, int) or chunks < 0:
        raise ValueError("chunks must be a non-negative integer")
    for field_name, value in (
        ("content_hash", content_hash),
        ("index_fingerprint", index_fingerprint),
        ("error", error),
    ):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{field_name} must not be blank when set")

    if status is IngestionStatus.READY:
        if chunks < 1:
            raise ValueError("ready sources must have at least one chunk")
        if content_hash is None or index_fingerprint is None:
            raise ValueError("ready sources must have a content hash and index fingerprint")
        if error is not None:
            raise ValueError("ready sources must not have an error")
    elif status is IngestionStatus.FAILED:
        if error is None:
            raise ValueError("failed sources must include an error")
    elif status is IngestionStatus.PROCESSING and error is not None:
        raise ValueError("processing sources must not have an error")


class KnowledgeSource(BaseModel, frozen=True):
    source_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    type: SourceType
    name: str = Field(min_length=1)
    status: IngestionStatus = IngestionStatus.PROCESSING
    chunks: int = Field(default=0, ge=0)
    error: str | None = None
    content_hash: str | None = None
    index_fingerprint: str | None = None
    job_id: str | None = None
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def validate_invariants(self) -> KnowledgeSource:
        for field_name in ("source_id", "workspace_id", "agent_id", "name"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be blank")
        if self.job_id is not None and not self.job_id.strip():
            raise ValueError("job_id must not be blank when set")
        validate_state_invariants(
            status=self.status,
            chunks=self.chunks,
            error=self.error,
            content_hash=self.content_hash,
            index_fingerprint=self.index_fingerprint,
        )
        return self

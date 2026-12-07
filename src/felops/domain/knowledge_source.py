"""Stored state of one knowledge source. The ``ref`` is never stored.

The Backend owns the numeric source ID; this record keeps its normalized string form.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from felops.domain.ingestion import IngestionStatus, SourceType


class KnowledgeSource(BaseModel, frozen=True):
    source_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    type: SourceType
    name: str = Field(min_length=1)
    status: IngestionStatus = IngestionStatus.PROCESSING
    chunks: int = Field(default=0, ge=0)
    error: str | None = None

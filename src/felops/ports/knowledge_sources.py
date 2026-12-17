"""Workspace-scoped persistence port for durable knowledge sources."""

from __future__ import annotations

from typing import Protocol

from felops.domain.ingestion import IngestionStatus
from felops.domain.knowledge_source import KnowledgeSource


class KnowledgeSourceRepository(Protocol):
    """Persistence port for knowledge-source status rows.

    Every operation is scoped by ``workspace_id``. ``add`` never overwrites an
    existing row, and ``finish_attempt`` only updates the row when the stored
    ``job_id`` still matches the finishing attempt.
    """

    async def add(self, source: KnowledgeSource) -> tuple[KnowledgeSource, bool]:
        """Insert ``source`` and return ``(stored, created)``.

        If ``(workspace_id, source_id)`` already exists, return the stored row
        unchanged with ``created=False``.
        """

    async def get(self, workspace_id: str, source_id: str) -> KnowledgeSource | None:
        """Return the source if it exists in ``workspace_id``, else ``None``."""

    async def begin_attempt(
        self,
        workspace_id: str,
        source_id: str,
        *,
        job_id: str,
    ) -> KnowledgeSource | None:
        """Move an existing source to ``processing`` for ``job_id``.

        Clears ``chunks`` and ``error`` while keeping the prior
        ``content_hash`` and ``index_fingerprint`` for dedupe. Returns the
        updated row, or ``None`` if the row no longer exists.
        """

    async def finish_attempt(
        self,
        workspace_id: str,
        source_id: str,
        *,
        job_id: str,
        status: IngestionStatus,
        chunks: int,
        error: str | None,
        content_hash: str | None,
        index_fingerprint: str | None,
    ) -> KnowledgeSource | None:
        """Write the terminal state of the attempt identified by ``job_id``.

        Returns the updated row, or ``None`` when the row is missing or its
        stored ``job_id`` no longer matches (fencing a late attempt).
        """

    async def list_for_agent(self, workspace_id: str, agent_id: str) -> list[KnowledgeSource]:
        """Return all sources for one agent in ``workspace_id`` in stable order."""

    async def delete(self, workspace_id: str, source_id: str) -> bool:
        """Delete the source row; return whether a row was removed."""

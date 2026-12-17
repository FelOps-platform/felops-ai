"""Knowledge-source records and background ingestion (contract §6.1 and §6.2)."""

from __future__ import annotations

import asyncio

from felops.domain.ingestion import IngestionSource, IngestionStatus, SourceType
from felops.domain.knowledge_source import KnowledgeSource
from felops.services.ingestion import IngestionPipeline

UNEXPECTED_ERROR = "internal_error"
DEFAULT_MAX_CONCURRENCY = 4


class DuplicateSourceError(Exception):
    """Raised when a workspace already has a knowledge source with the given ID."""

    def __init__(self, workspace_id: str, source_id: str) -> None:
        self.workspace_id = workspace_id
        self.source_id = source_id
        super().__init__(
            f"Knowledge source {source_id!r} already exists in workspace {workspace_id!r}"
        )


class InMemorySourceStore:
    """v0 store. Task 3.11 replaces it with Postgres. Keep these async method names."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, str], KnowledgeSource] = {}

    async def add(self, source: KnowledgeSource) -> None:
        key = (source.workspace_id, source.source_id)
        if key in self._items:
            raise DuplicateSourceError(source.workspace_id, source.source_id)
        self._items[key] = source

    async def get(self, workspace_id: str, source_id: str) -> KnowledgeSource | None:
        return self._items.get((workspace_id, source_id))

    async def update(self, workspace_id: str, source_id: str, **changes: object) -> None:
        key = (workspace_id, source_id)
        current = self._items.get(key)
        if current is None:  # the source was deleted while it was being ingested (task 3.11)
            return
        self._items[key] = KnowledgeSource.model_validate({**current.model_dump(), **changes})


class KnowledgeSourceService:
    def __init__(
        self,
        *,
        store: InMemorySourceStore,
        pipeline: IngestionPipeline,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    ) -> None:
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")
        self._store = store
        self._pipeline = pipeline
        self._slots = asyncio.Semaphore(max_concurrency)
        self._tasks: set[asyncio.Task[None]] = set()

    async def submit(
        self,
        *,
        workspace_id: str,
        agent_id: str,
        source_id: str,
        source_type: SourceType,
        name: str,
        ref: str,
    ) -> KnowledgeSource:
        source_id = source_id.strip()
        # Raises pydantic.ValidationError for a blank source_id, name, or non-text ref.
        # It runs before anything is stored, so a bad request leaves no record behind.
        source = IngestionSource(
            workspace_id=workspace_id,
            agent_id=agent_id,
            source_id=source_id,
            type=source_type,
            name=name,
            ref=ref,
        )
        record = KnowledgeSource(
            source_id=source_id,
            workspace_id=workspace_id,
            agent_id=agent_id,
            type=source_type,
            name=name,
        )
        await self._store.add(record)
        task = asyncio.create_task(self._run(record, source))
        self._tasks.add(task)  # keep a reference so the task is not garbage-collected mid-run
        task.add_done_callback(self._tasks.discard)
        return record  # initial snapshot: status "processing"

    async def get(self, workspace_id: str, source_id: str) -> KnowledgeSource | None:
        return await self._store.get(workspace_id, source_id)

    async def close(self) -> None:
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _run(self, record: KnowledgeSource, source: IngestionSource) -> None:
        # The only place where a source reaches a final status (the future webhook hooks in here).
        changes: dict[str, object]
        async with self._slots:  # at most max_concurrency sources are ingested at the same time
            try:
                result = await self._pipeline.ingest(source)
            except Exception:  # the pipeline already logged it (without the ref)
                changes = {"status": IngestionStatus.FAILED, "error": UNEXPECTED_ERROR}
            else:
                changes = {
                    "status": result.status,
                    "chunks": result.chunks,
                    "error": result.error.value if result.error else None,
                }
        await self._store.update(record.workspace_id, record.source_id, **changes)

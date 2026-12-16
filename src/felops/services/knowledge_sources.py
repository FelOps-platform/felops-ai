"""Knowledge-source records and lifecycle (Task 3.11, contract §6.1–6.3)."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from pydantic import BaseModel, Field, field_validator

from felops.domain.events import EventEnvelope, EventType
from felops.domain.ingestion import (
    IngestionResult,
    IngestionSource,
    IngestionStatus,
    SourceType,
)
from felops.domain.job import JobStatus, JobType
from felops.domain.knowledge_source import KnowledgeSource
from felops.domain.retrieval_types import Filter
from felops.domain.workspace import NameSpace, WorkspaceContext
from felops.ports.events import EventSender
from felops.ports.ingestion import ImageStore
from felops.ports.jobs import JobRepository
from felops.ports.knowledge_sources import KnowledgeSourceRepository
from felops.ports.vector import VectorStore, VectorStoreError
from felops.services.ingestion.fingerprint import compute_index_fingerprint
from felops.services.ingestion.pipeline import IngestionPipeline
from felops.services.ingestion.text import MAX_INGESTION_BYTES

logger = logging.getLogger(__name__)

UNEXPECTED_ERROR = "internal_error"
CANCELLED_ERROR = "cancelled"
DEFAULT_MAX_CONCURRENCY = 4


class SourceNotFound(Exception):
    """Raised when a source does not exist in the requested workspace."""

    def __init__(self, workspace_id: str, source_id: str) -> None:
        self.workspace_id = workspace_id
        self.source_id = source_id
        super().__init__(
            f"Knowledge source {source_id!r} was not found in workspace {workspace_id!r}"
        )


class SourceNotFailed(Exception):
    """Raised when retry is requested for a source that is not failed."""

    def __init__(self, workspace_id: str, source_id: str, status: IngestionStatus) -> None:
        self.workspace_id = workspace_id
        self.source_id = source_id
        self.status = status
        super().__init__(
            f"Knowledge source {source_id!r} in workspace {workspace_id!r} is {status.value}"
        )


class SourceAgentMismatch(Exception):
    """Raised when an existing source ID belongs to a different agent."""

    def __init__(self, workspace_id: str, source_id: str, agent_id: str) -> None:
        self.workspace_id = workspace_id
        self.source_id = source_id
        self.agent_id = agent_id
        super().__init__(
            f"Knowledge source {source_id!r} in workspace {workspace_id!r} belongs to "
            f"another agent than {agent_id!r}"
        )


class SourceMetadataMismatch(Exception):
    """Raised when a re-submit changes a source's type or name."""

    def __init__(self, workspace_id: str, source_id: str) -> None:
        self.workspace_id = workspace_id
        self.source_id = source_id
        super().__init__(
            f"Knowledge source {source_id!r} in workspace {workspace_id!r} already has "
            "different metadata"
        )


class VectorStoreUnavailable(RuntimeError):
    """Raised when required vector cleanup fails during retry, delete or purge."""

    def __init__(self, workspace_id: str, source_id: str) -> None:
        self.workspace_id = workspace_id
        self.source_id = source_id
        super().__init__(
            f"Vector store cleanup failed for knowledge source {source_id!r} in "
            f"workspace {workspace_id!r}"
        )


class _RetryRefInput(BaseModel, frozen=True):
    ref: str = Field(min_length=1, max_length=MAX_INGESTION_BYTES)

    @field_validator("ref")
    @classmethod
    def _nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("ref must not be blank")
        return value


class InMemoryKnowledgeSourceRepository:
    """In-memory implementation of :class:`KnowledgeSourceRepository` with adapter parity."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, str], KnowledgeSource] = {}

    async def add(self, source: KnowledgeSource) -> tuple[KnowledgeSource, bool]:
        key = (source.workspace_id, source.source_id)
        existing = self._items.get(key)
        if existing is not None:
            return existing.model_copy(deep=True), False
        stored = source.model_copy(deep=True)
        self._items[key] = stored
        return stored.model_copy(deep=True), True

    async def get(self, workspace_id: str, source_id: str) -> KnowledgeSource | None:
        item = self._items.get((workspace_id, source_id))
        return item.model_copy(deep=True) if item is not None else None

    async def begin_attempt(
        self,
        workspace_id: str,
        source_id: str,
        *,
        job_id: str,
    ) -> KnowledgeSource | None:
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("job_id must not be blank")
        key = (workspace_id, source_id)
        current = self._items.get(key)
        if current is None:
            return None
        updated = KnowledgeSource.model_validate(
            {
                **current.model_dump(),
                "status": IngestionStatus.PROCESSING,
                "chunks": 0,
                "error": None,
                "job_id": job_id,
                "updated_at": datetime.now(timezone.utc),
            }
        )
        self._items[key] = updated.model_copy(deep=True)
        return updated.model_copy(deep=True)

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
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("job_id must not be blank")
        if status not in (IngestionStatus.READY, IngestionStatus.FAILED):
            raise ValueError("finish_attempt requires ready or failed status")
        key = (workspace_id, source_id)
        current = self._items.get(key)
        if current is None or current.job_id != job_id:
            return None
        updated = KnowledgeSource.model_validate(
            {
                **current.model_dump(),
                "status": status,
                "chunks": chunks,
                "error": error,
                "content_hash": content_hash,
                "index_fingerprint": index_fingerprint,
                "updated_at": datetime.now(timezone.utc),
            }
        )
        self._items[key] = updated.model_copy(deep=True)
        return updated.model_copy(deep=True)

    async def list_for_agent(self, workspace_id: str, agent_id: str) -> list[KnowledgeSource]:
        return [
            source.model_copy(deep=True)
            for (ws, _), source in sorted(self._items.items(), key=lambda item: item[0][1])
            if ws == workspace_id and source.agent_id == agent_id
        ]

    async def delete(self, workspace_id: str, source_id: str) -> bool:
        return self._items.pop((workspace_id, source_id), None) is not None


class KnowledgeSourceService:
    def __init__(
        self,
        *,
        repository: KnowledgeSourceRepository,
        pipeline: IngestionPipeline,
        jobs: JobRepository,
        vector_store: VectorStore,
        image_store: ImageStore | None = None,
        sender: EventSender | None = None,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    ) -> None:
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")
        self._repository = repository
        self._pipeline = pipeline
        self._jobs = jobs
        self._vector_store = vector_store
        self._image_store = image_store
        self._sender = sender
        self._slots = asyncio.Semaphore(max_concurrency)
        self._tasks: dict[tuple[str, str], asyncio.Task[None]] = {}
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}

    def _key(self, workspace_id: str, source_id: str) -> tuple[str, str]:
        return (workspace_id, source_id)

    def _lock_for(self, key: tuple[str, str]) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    @staticmethod
    def _check_identity(
        existing: KnowledgeSource,
        *,
        agent_id: str,
        source_type: SourceType,
        name: str,
    ) -> None:
        if existing.agent_id != agent_id:
            raise SourceAgentMismatch(existing.workspace_id, existing.source_id, agent_id)
        if existing.type is not source_type or existing.name != name:
            raise SourceMetadataMismatch(existing.workspace_id, existing.source_id)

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
        key = self._key(workspace_id, source_id)
        async with self._lock_for(key):
            existing = await self._repository.get(workspace_id, source_id)
            if existing is not None:
                self._check_identity(
                    existing,
                    agent_id=agent_id,
                    source_type=source_type,
                    name=name,
                )
                if existing.status is IngestionStatus.PROCESSING:
                    return existing
                reuse = (
                    existing.index_fingerprint
                    if existing.status is IngestionStatus.READY
                    else None
                )
                await self._await_prior_task_locked(key)
                return await self._start_attempt_locked(
                    source=source,
                    existing=existing,
                    reuse_if_fingerprint=reuse,
                )
            return await self._start_attempt_locked(
                source=source,
                existing=None,
                reuse_if_fingerprint=None,
            )

    async def retry(
        self,
        *,
        workspace_id: str,
        source_id: str,
        ref: str,
    ) -> KnowledgeSource:
        clean_ref = _RetryRefInput(ref=ref).ref
        source_id = source_id.strip()
        key = self._key(workspace_id, source_id)
        async with self._lock_for(key):
            existing = await self._repository.get(workspace_id, source_id)
            if existing is None:
                raise SourceNotFound(workspace_id, source_id)
            if existing.status is not IngestionStatus.FAILED:
                raise SourceNotFailed(workspace_id, source_id, existing.status)
            source = IngestionSource(
                workspace_id=workspace_id,
                agent_id=existing.agent_id,
                source_id=source_id,
                type=existing.type,
                name=existing.name,
                ref=clean_ref,
            )
            await self._cancel_active_task_locked(key, existing)
            await self._delete_images_best_effort(
                workspace_id=workspace_id,
                source_id=source_id,
            )
            await self._delete_vectors(existing)
            return await self._start_attempt_locked(
                source=source,
                existing=existing,
                reuse_if_fingerprint=None,
            )

    async def get(self, workspace_id: str, source_id: str) -> KnowledgeSource | None:
        return await self._repository.get(workspace_id, source_id)

    async def delete(self, *, workspace_id: str, source_id: str) -> None:
        source_id = source_id.strip()
        key = self._key(workspace_id, source_id)
        async with self._lock_for(key):
            record = await self._repository.get(workspace_id, source_id)
            if record is None:
                return
            await self._delete_record_locked(record)

    async def purge_agent(self, *, workspace_id: str, agent_id: str) -> None:
        agent_id = agent_id.strip()
        records = await self._repository.list_for_agent(workspace_id, agent_id)
        first_failure: tuple[str, str] | None = None
        for listed in sorted(records, key=lambda record: record.source_id):
            key = self._key(workspace_id, listed.source_id)
            async with self._lock_for(key):
                current = await self._repository.get(workspace_id, listed.source_id)
                if current is None or current.agent_id != agent_id:
                    continue
                try:
                    await self._delete_record_locked(current)
                except VectorStoreUnavailable as exc:
                    if first_failure is None:
                        first_failure = (exc.workspace_id, exc.source_id)
        if first_failure is not None:
            raise VectorStoreUnavailable(*first_failure)

    async def close(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

    async def _start_attempt_locked(
        self,
        *,
        source: IngestionSource,
        existing: KnowledgeSource | None,
        reuse_if_fingerprint: str | None,
    ) -> KnowledgeSource:
        ctx = WorkspaceContext(workspace_id=source.workspace_id)
        job, _ = await self._jobs.create(
            ctx,
            job_type=JobType.INGEST,
            conversation_id="",
            agent_id=source.agent_id,
            request={
                "source_id": source.source_id,
                "type": source.type.value,
                "name": source.name,
            },
            idempotency_key=None,
        )
        if existing is None:
            candidate = KnowledgeSource(
                source_id=source.source_id,
                workspace_id=source.workspace_id,
                agent_id=source.agent_id,
                type=source.type,
                name=source.name,
                status=IngestionStatus.PROCESSING,
                job_id=job.job_id,
            )
            stored, created = await self._repository.add(candidate)
            if not created:
                return await self._reconcile_add_race_locked(source, stored, job.job_id)
            record = stored
        else:
            updated = await self._repository.begin_attempt(
                source.workspace_id,
                source.source_id,
                job_id=job.job_id,
            )
            if updated is None:
                await self._jobs.transition(
                    ctx, job.job_id, JobStatus.FAILED, error=CANCELLED_ERROR
                )
                raise SourceNotFound(source.workspace_id, source.source_id)
            record = updated

        await self._emit_status(record)
        self._spawn_task(
            record=record,
            source=source,
            job_id=job.job_id,
            reuse_if_fingerprint=reuse_if_fingerprint,
        )
        return record

    async def _reconcile_add_race_locked(
        self,
        source: IngestionSource,
        stored: KnowledgeSource,
        job_id: str,
    ) -> KnowledgeSource:
        ctx = WorkspaceContext(workspace_id=source.workspace_id)
        try:
            self._check_identity(
                stored,
                agent_id=source.agent_id,
                source_type=source.type,
                name=source.name,
            )
        except (SourceAgentMismatch, SourceMetadataMismatch):
            await self._jobs.transition(ctx, job_id, JobStatus.FAILED, error=CANCELLED_ERROR)
            raise
        if stored.status is IngestionStatus.PROCESSING:
            await self._jobs.transition(ctx, job_id, JobStatus.FAILED, error=CANCELLED_ERROR)
            return stored
        key = self._key(source.workspace_id, source.source_id)
        await self._await_prior_task_locked(key)
        reuse = stored.index_fingerprint if stored.status is IngestionStatus.READY else None
        updated = await self._repository.begin_attempt(
            source.workspace_id,
            source.source_id,
            job_id=job_id,
        )
        if updated is None:
            await self._jobs.transition(ctx, job_id, JobStatus.FAILED, error=CANCELLED_ERROR)
            raise SourceNotFound(source.workspace_id, source.source_id)
        await self._emit_status(updated)
        self._spawn_task(
            record=updated,
            source=source,
            job_id=job_id,
            reuse_if_fingerprint=reuse,
        )
        return updated

    def _spawn_task(
        self,
        *,
        record: KnowledgeSource,
        source: IngestionSource,
        job_id: str,
        reuse_if_fingerprint: str | None,
    ) -> None:
        key = self._key(record.workspace_id, record.source_id)
        task = asyncio.create_task(
            self._run(
                record=record,
                source=source,
                job_id=job_id,
                reuse_if_fingerprint=reuse_if_fingerprint,
            )
        )
        self._tasks[key] = task

        def _done(completed: asyncio.Task[None]) -> None:
            if self._tasks.get(key) is completed:
                self._tasks.pop(key, None)
            if completed.cancelled():
                return
            exc = completed.exception()
            if exc is not None:
                logger.error(
                    "Ingestion task failed unexpectedly for source %s",
                    record.source_id,
                    exc_info=(type(exc), exc, exc.__traceback__),
                )

        task.add_done_callback(_done)

    async def _await_prior_task_locked(self, key: tuple[str, str]) -> None:
        task = self._tasks.get(key)
        if task is not None and not task.done():
            await asyncio.gather(task, return_exceptions=True)
        if task is not None and self._tasks.get(key) is task:
            self._tasks.pop(key, None)

    async def _cancel_active_task_locked(
        self,
        key: tuple[str, str],
        record: KnowledgeSource,
    ) -> None:
        task = self._tasks.get(key)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if self._tasks.get(key) is task:
            self._tasks.pop(key, None)
        if record.job_id:
            ctx = WorkspaceContext(workspace_id=record.workspace_id)
            await self._jobs.transition(
                ctx,
                record.job_id,
                JobStatus.FAILED,
                error=CANCELLED_ERROR,
            )

    async def _delete_record_locked(self, record: KnowledgeSource) -> None:
        key = self._key(record.workspace_id, record.source_id)
        await self._cancel_active_task_locked(key, record)
        await self._delete_vectors(record)
        await self._delete_images_best_effort(
            workspace_id=record.workspace_id,
            source_id=record.source_id,
        )
        await self._repository.delete(record.workspace_id, record.source_id)

    async def _delete_vectors(self, record: KnowledgeSource) -> None:
        try:
            ns = NameSpace(
                workspace_id=record.workspace_id,
                agent_id=record.agent_id,
                source_id=record.source_id,
            )
            await self._vector_store.delete(ns, Filter())
        except (VectorStoreError, RuntimeError, OSError) as exc:
            raise VectorStoreUnavailable(record.workspace_id, record.source_id) from exc

    async def _delete_images_best_effort(self, *, workspace_id: str, source_id: str) -> None:
        if self._image_store is None:
            return
        try:
            await self._image_store.delete_source(
                workspace_id=workspace_id,
                source_id=source_id,
            )
        except Exception:
            logger.warning(
                "Failed to clean up extracted images for source %s",
                source_id,
                exc_info=True,
            )

    async def _run(
        self,
        *,
        record: KnowledgeSource,
        source: IngestionSource,
        job_id: str,
        reuse_if_fingerprint: str | None,
    ) -> None:
        ctx = WorkspaceContext(workspace_id=record.workspace_id)
        result: IngestionResult | None = None
        crashed = False
        try:
            async with self._slots:
                await self._jobs.transition(ctx, job_id, JobStatus.RUNNING)
                try:
                    result = await self._pipeline.ingest(
                        source,
                        reuse_if_fingerprint=reuse_if_fingerprint,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception(
                        "Unexpected error while ingesting source %s", record.source_id
                    )
                    crashed = True

            if crashed or result is None:
                await self._finish_attempt_locked(
                    ctx=ctx,
                    record=record,
                    job_id=job_id,
                    status=IngestionStatus.FAILED,
                    chunks=0,
                    error=UNEXPECTED_ERROR,
                    content_hash=None,
                    index_fingerprint=None,
                )
                return
            await self._apply_result_locked(
                ctx=ctx,
                record=record,
                job_id=job_id,
                result=result,
            )
        except asyncio.CancelledError:
            raise

    async def _apply_result_locked(
        self,
        *,
        ctx: WorkspaceContext,
        record: KnowledgeSource,
        job_id: str,
        result: IngestionResult,
    ) -> None:
        if result.status is IngestionStatus.READY:
            content_hash = result.content_hash
            try:
                fingerprint = compute_index_fingerprint(
                    content_hash=content_hash or "",
                    model_id=self._pipeline.embedding_model.model_id,
                )
            except (AttributeError, ValueError):
                logger.warning(
                    "Ingestion result for source %s lacks a content hash or embedding model id",
                    record.source_id,
                )
                await self._finish_attempt_locked(
                    ctx=ctx,
                    record=record,
                    job_id=job_id,
                    status=IngestionStatus.FAILED,
                    chunks=0,
                    error=UNEXPECTED_ERROR,
                    content_hash=content_hash,
                    index_fingerprint=None,
                )
                return
            await self._finish_attempt_locked(
                ctx=ctx,
                record=record,
                job_id=job_id,
                status=IngestionStatus.READY,
                chunks=result.chunks,
                error=None,
                content_hash=content_hash,
                index_fingerprint=fingerprint,
            )
            return
        if result.status is IngestionStatus.FAILED:
            await self._finish_attempt_locked(
                ctx=ctx,
                record=record,
                job_id=job_id,
                status=IngestionStatus.FAILED,
                chunks=result.chunks,
                error=result.error.value if result.error is not None else UNEXPECTED_ERROR,
                content_hash=result.content_hash,
                index_fingerprint=None,
            )
            return
        await self._finish_attempt_locked(
            ctx=ctx,
            record=record,
            job_id=job_id,
            status=IngestionStatus.FAILED,
            chunks=0,
            error=UNEXPECTED_ERROR,
            content_hash=None,
            index_fingerprint=None,
        )

    async def _finish_attempt_locked(
        self,
        *,
        ctx: WorkspaceContext,
        record: KnowledgeSource,
        job_id: str,
        status: IngestionStatus,
        chunks: int,
        error: str | None,
        content_hash: str | None,
        index_fingerprint: str | None,
    ) -> None:
        updated = await self._repository.finish_attempt(
            record.workspace_id,
            record.source_id,
            job_id=job_id,
            status=status,
            chunks=chunks,
            error=error,
            content_hash=content_hash,
            index_fingerprint=index_fingerprint,
        )
        if updated is None:
            logger.debug(
                "Ignoring terminal status for stale or deleted source %s", record.source_id
            )
            return
        if updated.status is IngestionStatus.READY:
            await self._jobs.transition(ctx, job_id, JobStatus.DONE)
        else:
            await self._jobs.transition(ctx, job_id, JobStatus.FAILED, error=updated.error)
        await self._emit_status(updated)

    async def _emit_status(self, record: KnowledgeSource) -> None:
        if self._sender is None:
            logger.debug(
                "No event sender configured; skipping ingestion.status for source %s",
                record.source_id,
            )
            return
        try:
            source_id = int(record.source_id)
            agent_id = int(record.agent_id)
        except (TypeError, ValueError):
            logger.warning(
                "Skipping ingestion.status for source %s: non-numeric source or agent id",
                record.source_id,
            )
            return
        envelope = EventEnvelope(
            seq=0,
            type=EventType.INGESTION_STATUS,
            workspace_id=record.workspace_id,
            agent_id=record.agent_id,
            conversation_id="",
            job_id=record.job_id or "",
            data={
                "source_id": source_id,
                "agent_id": agent_id,
                "status": record.status.value,
                "chunks": record.chunks,
                "error": record.error,
            },
        )
        try:
            await self._sender.send(envelope)
        except Exception:
            logger.warning(
                "Failed to send ingestion.status for source %s",
                record.source_id,
                exc_info=True,
            )

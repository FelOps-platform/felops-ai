from __future__ import annotations

import asyncio
from types import SimpleNamespace

from felops.domain.ingestion import (
    IngestionErrorCode,
    IngestionResult,
    IngestionSource,
    IngestionStatus,
)


class FakePipeline:
    """Stands in for IngestionPipeline: records sources, returns a canned result or raises."""

    def __init__(
        self,
        *,
        chunks: int = 3,
        error_code: IngestionErrorCode | None = None,
        raises: Exception | None = None,
        delay: float = 0.0,
        content_hash: str = "fake-content-hash",
        model_id: str = "fake-bge-m3",
        started: asyncio.Event | None = None,
        release: asyncio.Event | None = None,
    ) -> None:
        self.chunks = chunks
        self.error_code = error_code
        self.raises = raises
        self.delay = delay
        self.content_hash = content_hash
        self.embedding_model = SimpleNamespace(model_id=model_id)
        self.started = started
        self.release = release
        self.sources: list[IngestionSource] = []
        self.reuse_fingerprints: list[str | None] = []
        self.existing_chunks_seen: list[int | None] = []
        self.active = 0  # sources being ingested right now
        self.peak = 0  # the most sources ever ingested at the same time

    async def ingest(
        self,
        source: IngestionSource,
        *,
        reuse_if_fingerprint: str | None = None,
        existing_chunks: int | None = None,
    ) -> IngestionResult:
        self.sources.append(source)
        self.reuse_fingerprints.append(reuse_if_fingerprint)
        self.existing_chunks_seen.append(existing_chunks)
        self.active += 1
        self.peak = max(self.peak, self.active)
        if self.started is not None:
            self.started.set()
        try:
            if self.release is not None:
                await self.release.wait()
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.raises is not None:
                raise self.raises
            if self.error_code is not None:
                return IngestionResult(
                    source_id=source.source_id,
                    agent_id=source.agent_id,
                    status=IngestionStatus.FAILED,
                    error=self.error_code,
                    content_hash=self.content_hash,
                )
            return IngestionResult(
                source_id=source.source_id,
                agent_id=source.agent_id,
                status=IngestionStatus.READY,
                chunks=self.chunks,
                content_hash=self.content_hash,
            )
        finally:
            self.active -= 1

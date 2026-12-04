from __future__ import annotations

import asyncio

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
    ) -> None:
        self.chunks = chunks
        self.error_code = error_code
        self.raises = raises
        self.delay = delay
        self.sources: list[IngestionSource] = []
        self.active = 0  # sources being ingested right now
        self.peak = 0  # the most sources ever ingested at the same time

    async def ingest(self, source: IngestionSource) -> IngestionResult:
        self.sources.append(source)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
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
                )
            return IngestionResult(
                source_id=source.source_id,
                agent_id=source.agent_id,
                status=IngestionStatus.READY,
                chunks=self.chunks,
            )
        finally:
            self.active -= 1

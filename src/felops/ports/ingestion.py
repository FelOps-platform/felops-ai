"""Ports for fetching and chunking ingestion source content."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from felops.domain.ingestion import IngestionSource, TextChunk


@runtime_checkable
class TextFetcher(Protocol):
    """Fetch raw bytes for a source reference."""

    async def fetch(self, ref: str) -> bytes: ...


@runtime_checkable
class Chunker(Protocol):
    """Split normalized text into domain chunks."""

    def chunk(
        self,
        text: str,
        *,
        source: IngestionSource,
        content_hash: str,
    ) -> list[TextChunk]: ...

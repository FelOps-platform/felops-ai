"""Deterministic fixed-size text chunking adapter."""

from __future__ import annotations

import hashlib

from felops.domain.ingestion import ChunkingConfig, IngestionSource, TextChunk

CHUNKER_VERSION = "fixed-v0"


class FixedSizeChunker:
    """Split text into fixed-size codepoint slices with configured overlap."""

    def __init__(self, config: ChunkingConfig = ChunkingConfig()) -> None:
        self.config = config

    @property
    def index_identity(self) -> str:
        return (
            f"{CHUNKER_VERSION}:size={self.config.chunk_size}:"
            f"overlap={self.config.chunk_overlap}"
        )

    def chunk(
        self,
        text: str,
        *,
        source: IngestionSource,
        content_hash: str,
    ) -> list[TextChunk]:
        slices: list[tuple[int, int, str]] = []
        start = 0
        size = len(text)
        while start < size:
            end = min(start + self.config.chunk_size, size)
            value = text[start:end]
            if value.strip():
                slices.append((start, end, value))
            if end == size:
                break
            start = end - self.config.chunk_overlap

        total = len(slices)
        result: list[TextChunk] = []
        for idx, (start, end, value) in enumerate(slices):
            identity = (
                f"{source.workspace_id}|{source.agent_id}|{source.source_id}|"
                f"{content_hash}|{CHUNKER_VERSION}|{self.config.chunk_size}|"
                f"{self.config.chunk_overlap}|{idx}|{start}|{end}"
            )
            chunk_id = "chk_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
            result.append(
                TextChunk(
                    id=chunk_id,
                    text=value,
                    chunk_index=idx,
                    total_chunks=total,
                    char_start=start,
                    char_end=end,
                )
            )
        return result

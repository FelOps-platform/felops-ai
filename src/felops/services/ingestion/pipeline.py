"""Orchestrates validation, chunking, embedding, and vector upsert."""

from __future__ import annotations

import math

from felops.domain.ingestion import (
    IngestionError,
    IngestionErrorCode,
    IngestionResult,
    IngestionSource,
    IngestionStatus,
    SourceType,
)
from felops.domain.retrieval_types import VectorItem
from felops.domain.workspace import NameSpace
from felops.ports.embedding import EmbeddingModel
from felops.ports.ingestion import Chunker, TextFetcher
from felops.ports.vector import VectorStore
from felops.services.ingestion.chunking import FixedSizeChunker
from felops.services.ingestion.fetcher import HttpTextFetcher
from felops.services.ingestion.text import (
    MAX_INGESTION_BYTES,
    compute_content_hash,
    decode_utf8_strict,
    normalize_and_validate_text,
)


class IngestionPipeline:
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        *,
        text_fetcher: TextFetcher | None = None,
        chunker: Chunker | None = None,
        embed_batch_size: int = 64,
        upsert_batch_size: int = 128,
        max_bytes: int = MAX_INGESTION_BYTES,
    ) -> None:
        if embed_batch_size <= 0 or upsert_batch_size <= 0:
            raise ValueError("batch sizes must be positive")
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.text_fetcher = text_fetcher or HttpTextFetcher(max_bytes=max_bytes)
        self.chunker = chunker or FixedSizeChunker()
        self.embed_batch_size = embed_batch_size
        self.upsert_batch_size = upsert_batch_size
        self.max_bytes = max_bytes
        self._max_bytes = max_bytes

    @staticmethod
    def _failed(source: IngestionSource, error: IngestionErrorCode) -> IngestionResult:
        return IngestionResult(
            source_id=source.source_id,
            agent_id=source.agent_id,
            status=IngestionStatus.FAILED,
            error=error,
        )

    async def ingest(self, source: IngestionSource) -> IngestionResult:
        try:
            if source.type is SourceType.TEXT:
                if len(source.ref.encode("utf-8")) > self._max_bytes:
                    raise IngestionError(
                        IngestionErrorCode.VALIDATION_ERROR,
                        f"Input exceeds the maximum size of {self._max_bytes} bytes",
                    )
                raw_text = source.ref
            elif source.type is SourceType.TXT:
                raw = await self.text_fetcher.fetch(source.ref)
                raw_text = decode_utf8_strict(raw, max_bytes=self.max_bytes)
            else:
                raise IngestionError(IngestionErrorCode.UNSUPPORTED_TYPE, "Unsupported source type")

            normalized = normalize_and_validate_text(raw_text, max_chars=self.max_bytes)
            content_hash = compute_content_hash(normalized)
            chunks = self.chunker.chunk(normalized, source=source, content_hash=content_hash)
            if not chunks:
                raise IngestionError(IngestionErrorCode.EMPTY_CONTENT, "Input text is empty")
            vectors = []
            for offset in range(0, len(chunks), self.embed_batch_size):
                batch = chunks[offset : offset + self.embed_batch_size]
                try:
                    embedded = await self.embedding_model.embed_documents(
                        [chunk.text for chunk in batch]
                    )
                    if len(embedded) != len(batch):
                        raise ValueError("embedding count mismatch")
                    for vector in embedded:
                        if len(vector.dense) != self.embedding_model.dim or not all(
                            math.isfinite(value) for value in vector.dense
                        ):
                            raise ValueError("invalid embedding vector")
                    vectors.extend(embedded)
                except Exception as exc:
                    raise IngestionError(
                        IngestionErrorCode.EMBED_FAILED, "Embedding failed"
                    ) from exc

            items = [
                VectorItem(
                    id=chunk.id,
                    vector=vector,
                    payload={
                        "text": chunk.text,
                        "source_id": source.source_id,
                        "agent_id": source.agent_id,
                        "workspace_id": source.workspace_id,
                        "source_type": source.type.value,
                        "source_name": source.name,
                        "chunk_index": chunk.chunk_index,
                        "total_chunks": chunk.total_chunks,
                        "char_start": chunk.char_start,
                        "char_end": chunk.char_end,
                        "content_hash": content_hash,
                        "model_id": self.embedding_model.model_id,
                    },
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
            ns = NameSpace(
                workspace_id=source.workspace_id,
                agent_id=source.agent_id,
                source_id=source.source_id,
            )
            for offset in range(0, len(items), self.upsert_batch_size):
                try:
                    await self.vector_store.upsert(
                        ns, items[offset : offset + self.upsert_batch_size]
                    )
                except Exception as exc:
                    raise IngestionError(
                        IngestionErrorCode.UPSERT_FAILED, "Vector upsert failed"
                    ) from exc
            return IngestionResult(
                source_id=source.source_id,
                agent_id=source.agent_id,
                status=IngestionStatus.READY,
                chunks=len(items),
                content_hash=content_hash,
            )
        except IngestionError as exc:
            return self._failed(source, exc.code)
        except Exception:
            return self._failed(source, IngestionErrorCode.PARSE_FAILED)

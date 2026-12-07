"""Orchestrates validation, chunking, embedding, and vector upsert."""

from __future__ import annotations

import inspect
import logging
import math
from collections.abc import Mapping

from felops.domain.ingestion import (
    Document,
    IngestionError,
    IngestionErrorCode,
    IngestionResult,
    IngestionSource,
    IngestionStatus,
    SourceType,
)
from felops.domain.retrieval_types import Filter, VectorItem
from felops.domain.workspace import NameSpace
from felops.ports.embedding import EmbeddingError, EmbeddingModel
from felops.ports.ingestion import Chunker, DocumentParser, SourceFetcher, TextFetcher
from felops.ports.vector import VectorStore, VectorStoreError
from felops.services.ingestion.text import (
    MAX_INGESTION_BYTES,
    compute_content_hash,
    decode_utf8_strict,
    normalize_and_validate_text,
)

logger = logging.getLogger(__name__)
DEFAULT_MAX_EXTRACTED_CHARS = 2_000_000


def _supports_source_type(fetcher: object) -> bool:
    if not isinstance(fetcher, SourceFetcher):
        return False
    try:
        params = inspect.signature(fetcher.fetch).parameters
    except (TypeError, ValueError):
        return False
    return "source_type" in params or any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )


class IngestionPipeline:
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        *,
        chunker: Chunker,
        text_fetcher: TextFetcher | None = None,
        source_fetcher: SourceFetcher | None = None,
        parsers: Mapping[SourceType, DocumentParser] | None = None,
        embed_batch_size: int = 64,
        upsert_batch_size: int = 128,
        max_bytes: int = MAX_INGESTION_BYTES,
        max_extracted_chars: int | None = None,
    ) -> None:
        if embed_batch_size <= 0 or upsert_batch_size <= 0:
            raise ValueError("batch sizes must be positive")
        if max_extracted_chars is not None and max_extracted_chars <= 0:
            raise ValueError("max_extracted_chars must be positive")
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.text_fetcher = text_fetcher if text_fetcher is not None else source_fetcher
        if source_fetcher is not None:
            self.source_fetcher: SourceFetcher | None = source_fetcher
        elif _supports_source_type(text_fetcher):
            self.source_fetcher = text_fetcher  # type: ignore[assignment]
        else:
            self.source_fetcher = None
        self.parsers = dict(parsers or {})
        self.chunker = chunker
        self.embed_batch_size = embed_batch_size
        self.upsert_batch_size = upsert_batch_size
        self.max_bytes = max_bytes
        self.max_extracted_chars = (
            max_extracted_chars
            if max_extracted_chars is not None
            else max(max_bytes, DEFAULT_MAX_EXTRACTED_CHARS)
        )

    @staticmethod
    def _failed(
        source: IngestionSource,
        error: IngestionErrorCode,
        *,
        retryable: bool = False,
        content_hash: str | None = None,
    ) -> IngestionResult:
        return IngestionResult(
            source_id=source.source_id,
            agent_id=source.agent_id,
            status=IngestionStatus.FAILED,
            error=error,
            retryable=retryable,
            content_hash=content_hash,
        )

    async def _extract_text(self, source: IngestionSource) -> str:
        if source.type is SourceType.TEXT:
            if len(source.ref.encode("utf-8")) > self.max_bytes:
                raise IngestionError(
                    IngestionErrorCode.VALIDATION_ERROR,
                    f"Input exceeds the maximum size of {self.max_bytes} bytes",
                )
            return normalize_and_validate_text(source.ref, max_chars=self.max_bytes)

        if source.type is SourceType.TXT:
            if self.text_fetcher is None:
                raise IngestionError(
                    IngestionErrorCode.FETCH_FAILED,
                    "No text fetcher is configured",
                )
            raw = await self.text_fetcher.fetch(source.ref)
            raw_text = decode_utf8_strict(raw, max_bytes=self.max_bytes)
            return normalize_and_validate_text(raw_text, max_chars=self.max_bytes)

        parser = self.parsers.get(source.type)
        if parser is None:
            raise IngestionError(IngestionErrorCode.UNSUPPORTED_TYPE, "Unsupported source type")
        if self.source_fetcher is None:
            raise IngestionError(
                IngestionErrorCode.FETCH_FAILED,
                "No source fetcher is configured",
            )
        raw = await self.source_fetcher.fetch(source.ref, source_type=source.type)
        parsed = await parser.parse(raw, source=source)
        return normalize_and_validate_text(parsed.text, max_chars=self.max_extracted_chars)

    async def ingest(self, source: IngestionSource) -> IngestionResult:
        content_hash: str | None = None
        try:
            normalized = await self._extract_text(source)
            content_hash = compute_content_hash(normalized)
            try:
                document = Document(
                    source_id=source.source_id,
                    type=source.type,
                    name=source.name,
                    text=normalized,
                    content_hash=content_hash,
                )
            except ValueError as exc:
                raise IngestionError(
                    IngestionErrorCode.VALIDATION_ERROR,
                    str(exc),
                    retryable=False,
                ) from exc
            chunks = self.chunker.chunk(
                document.text, source=source, content_hash=document.content_hash
            )
            if not chunks:
                raise IngestionError(IngestionErrorCode.EMPTY_CONTENT, "Input text is empty")
            vectors = []
            for offset in range(0, len(chunks), self.embed_batch_size):
                batch = chunks[offset : offset + self.embed_batch_size]
                try:
                    embedded = await self.embedding_model.embed_documents(
                        [chunk.text for chunk in batch]
                    )
                except EmbeddingError as exc:
                    raise IngestionError(
                        IngestionErrorCode.EMBED_FAILED,
                        str(exc) or "Embedding failed",
                        retryable=exc.retryable,
                    ) from exc
                if len(embedded) != len(batch):
                    raise IngestionError(
                        IngestionErrorCode.EMBED_FAILED,
                        "Embedding count mismatch",
                        retryable=False,
                    )
                for vector in embedded:
                    if len(vector.dense) != self.embedding_model.dim or not all(
                        math.isfinite(value) for value in vector.dense
                    ):
                        raise IngestionError(
                            IngestionErrorCode.EMBED_FAILED,
                            "Invalid embedding vector",
                            retryable=False,
                        )
                vectors.extend(embedded)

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
                        "content_hash": document.content_hash,
                        "model_id": self.embedding_model.model_id,
                    },
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
            try:
                ns = NameSpace(
                    workspace_id=source.workspace_id,
                    agent_id=source.agent_id,
                    source_id=source.source_id,
                )
            except ValueError as exc:
                raise IngestionError(
                    IngestionErrorCode.VALIDATION_ERROR,
                    str(exc),
                    retryable=False,
                ) from exc
            # Clear stale chunks before replacement. If a later upsert batch fails,
            # FAILED (retryable=True) is returned with partial or empty state until
            # the source is retried idempotently.
            try:
                await self.vector_store.delete(ns, Filter())
            except (VectorStoreError, RuntimeError, OSError) as exc:
                retryable = exc.retryable if isinstance(exc, VectorStoreError) else True
                raise IngestionError(
                    IngestionErrorCode.UPSERT_FAILED,
                    str(exc) or "Failed to delete stale vectors",
                    retryable=retryable,
                ) from exc
            for offset in range(0, len(items), self.upsert_batch_size):
                try:
                    await self.vector_store.upsert(
                        ns, items[offset : offset + self.upsert_batch_size]
                    )
                except (VectorStoreError, RuntimeError, OSError) as exc:
                    retryable = exc.retryable if isinstance(exc, VectorStoreError) else True
                    raise IngestionError(
                        IngestionErrorCode.UPSERT_FAILED,
                        str(exc) or "Vector upsert failed",
                        retryable=retryable,
                    ) from exc
            return IngestionResult(
                source_id=source.source_id,
                agent_id=source.agent_id,
                status=IngestionStatus.READY,
                chunks=len(items),
                content_hash=content_hash,
            )
        except IngestionError as exc:
            return self._failed(
                source,
                exc.code,
                retryable=exc.retryable,
                content_hash=content_hash,
            )
        except Exception:
            logger.exception("Unexpected error while ingesting source %s", source.source_id)
            raise

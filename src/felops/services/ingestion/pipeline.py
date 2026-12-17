"""Orchestrates validation, chunking, embedding, and vector upsert."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import math
from collections import OrderedDict
from collections.abc import Mapping

from felops.domain.ingestion import (
    Document,
    ExtractedImageRef,
    IngestionError,
    IngestionErrorCode,
    IngestionResult,
    IngestionSource,
    IngestionStatus,
    SourceType,
    TextChunk,
)
from felops.domain.retrieval_types import Filter, VectorItem
from felops.domain.workspace import NameSpace
from felops.ports.embedding import EmbeddingError, EmbeddingModel
from felops.ports.ingestion import (
    Chunker,
    DocumentParser,
    ImageStore,
    SourceFetcher,
    TextFetcher,
)
from felops.ports.vector import VectorStore, VectorStoreError
from felops.services.ingestion.fingerprint import (
    compute_index_fingerprint,
    resolve_chunker_identity,
)
from felops.services.ingestion.text import (
    MAX_INGESTION_BYTES,
    compute_content_hash,
    decode_utf8_strict,
    normalize_and_validate_text,
)

logger = logging.getLogger(__name__)
DEFAULT_MAX_EXTRACTED_CHARS = 2_000_000
DEFAULT_MAX_BINARY_BYTES = 20 * 1024 * 1024
_LARGE_TEXT_OFFLOAD_THRESHOLD = 100_000
_PARSED_CACHE_MAX_ENTRIES = 1024


def _supports_source_type(fetcher: object) -> bool:
    if not isinstance(fetcher, SourceFetcher):
        return False
    try:
        params = inspect.signature(fetcher.fetch).parameters
    except (TypeError, ValueError):
        return False
    param = params.get("source_type")
    if param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _normalize_and_hash(text: str, *, max_chars: int) -> tuple[str, str]:
    normalized = normalize_and_validate_text(text, max_chars=max_chars)
    return normalized, compute_content_hash(normalized)


def _chunk_payload(
    chunk: TextChunk,
    *,
    source: IngestionSource,
    content_hash: str,
    model_id: str,
) -> dict[str, object]:
    """Build the Qdrant payload for one chunk, including a heading when set."""
    payload: dict[str, object] = {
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
        "model_id": model_id,
    }
    if chunk.heading is not None and chunk.heading.strip():
        payload["heading"] = chunk.heading
    if chunk.heading_path:
        payload["heading_path"] = list(chunk.heading_path)
    return payload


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
        image_store: ImageStore | None = None,
        embed_batch_size: int = 64,
        upsert_batch_size: int = 128,
        max_bytes: int = MAX_INGESTION_BYTES,
        max_binary_bytes: int = DEFAULT_MAX_BINARY_BYTES,
        max_extracted_chars: int | None = None,
        max_binary_bytes_by_type: Mapping[SourceType, int] | None = None,
        max_extracted_chars_by_type: Mapping[SourceType, int] | None = None,
    ) -> None:
        if embed_batch_size <= 0 or upsert_batch_size <= 0:
            raise ValueError("batch sizes must be positive")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if max_binary_bytes <= 0:
            raise ValueError("max_binary_bytes must be positive")
        if max_extracted_chars is not None and max_extracted_chars <= 0:
            raise ValueError("max_extracted_chars must be positive")
        if max_binary_bytes_by_type is not None:
            for limit in max_binary_bytes_by_type.values():
                if isinstance(limit, bool) or limit <= 0:
                    raise ValueError("max_binary_bytes_by_type values must be positive")
        if max_extracted_chars_by_type is not None:
            for limit in max_extracted_chars_by_type.values():
                if isinstance(limit, bool) or limit <= 0:
                    raise ValueError("max_extracted_chars_by_type values must be positive")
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
        self._image_store = image_store
        self.chunker = chunker
        self.embed_batch_size = embed_batch_size
        self.upsert_batch_size = upsert_batch_size
        self.max_bytes = max_bytes
        self.max_binary_bytes = max_binary_bytes
        self.max_extracted_chars = (
            max_extracted_chars
            if max_extracted_chars is not None
            else max(max_bytes, DEFAULT_MAX_EXTRACTED_CHARS)
        )
        self.max_binary_bytes_by_type: dict[SourceType, int] = dict(
            max_binary_bytes_by_type or {}
        )
        self.max_extracted_chars_by_type: dict[SourceType, int] = dict(
            max_extracted_chars_by_type or {}
        )
        self._parsed_cache: OrderedDict[tuple[str, str, str], tuple[str, str, int]] = OrderedDict()

    def index_fingerprint(self, content_hash: str) -> str:
        """Compute the indexing fingerprint for the active chunker and embedding model."""
        return compute_index_fingerprint(
            content_hash=content_hash,
            model_id=self.embedding_model.model_id,
            chunker_identity=resolve_chunker_identity(self.chunker),
        )

    def _clear_parsed_cache_for_source(self, workspace_id: str, source_id: str) -> None:
        stale_keys = [
            key
            for key in self._parsed_cache
            if key[0] == workspace_id and key[1] == source_id
        ]
        for key in stale_keys:
            self._parsed_cache.pop(key, None)

    def _record_parsed_cache(
        self,
        *,
        workspace_id: str,
        source_id: str,
        fingerprint: str,
        raw_sha256: str,
        content_hash: str,
        chunks_count: int,
    ) -> None:
        self._clear_parsed_cache_for_source(workspace_id, source_id)
        cache_key = (workspace_id, source_id, fingerprint)
        self._parsed_cache[cache_key] = (raw_sha256, content_hash, chunks_count)
        self._parsed_cache.move_to_end(cache_key)
        while len(self._parsed_cache) > _PARSED_CACHE_MAX_ENTRIES:
            self._parsed_cache.popitem(last=False)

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

    async def _cleanup_parsed_images(
        self,
        source: IngestionSource,
        parsed_images: tuple[ExtractedImageRef, ...],
    ) -> None:
        if self._image_store is None or not parsed_images:
            return
        try:
            await asyncio.shield(
                self._image_store.delete_source(
                    workspace_id=source.workspace_id,
                    source_id=source.source_id,
                )
            )
        except Exception:
            logger.warning(
                "Failed to clean up extracted images for source %s",
                source.source_id,
                exc_info=True,
            )
        except BaseException:
            pass

    async def _fetch_parser_bytes(
        self, source: IngestionSource
    ) -> tuple[DocumentParser, bytes]:
        parser = self.parsers.get(source.type)
        if parser is None:
            raise IngestionError(IngestionErrorCode.UNSUPPORTED_TYPE, "Unsupported source type")
        if self.source_fetcher is None:
            raise IngestionError(
                IngestionErrorCode.FETCH_FAILED,
                "No source fetcher is configured",
            )
        try:
            raw = await self.source_fetcher.fetch(source.ref, source_type=source.type)
        except OSError as exc:
            raise IngestionError(
                IngestionErrorCode.FETCH_FAILED,
                str(exc) or "Source fetch failed",
                retryable=True,
            ) from exc
        binary_limit = self.max_binary_bytes_by_type.get(source.type, self.max_binary_bytes)
        if len(raw) > binary_limit:
            raise IngestionError(
                IngestionErrorCode.VALIDATION_ERROR,
                f"Input exceeds the maximum size of {binary_limit} bytes",
            )
        return parser, raw

    async def _extract_raw_content(
        self, source: IngestionSource
    ) -> tuple[str, int, tuple[ExtractedImageRef, ...]]:
        if source.type is SourceType.TEXT:
            if len(source.ref.encode("utf-8")) > self.max_bytes:
                raise IngestionError(
                    IngestionErrorCode.VALIDATION_ERROR,
                    f"Input exceeds the maximum size of {self.max_bytes} bytes",
                )
            return source.ref, self.max_bytes, ()

        if source.type is SourceType.TXT:
            if self.text_fetcher is None:
                raise IngestionError(
                    IngestionErrorCode.FETCH_FAILED,
                    "No text fetcher is configured",
                )
            try:
                if _supports_source_type(self.text_fetcher):
                    raw = await self.text_fetcher.fetch(  # type: ignore[call-arg]
                        source.ref, source_type=SourceType.TXT
                    )
                else:
                    raw = await self.text_fetcher.fetch(source.ref)
            except OSError as exc:
                raise IngestionError(
                    IngestionErrorCode.FETCH_FAILED,
                    str(exc) or "Source fetch failed",
                    retryable=True,
                ) from exc
            raw_text = decode_utf8_strict(raw, max_bytes=self.max_bytes)
            return raw_text, self.max_bytes, ()

        parser, raw = await self._fetch_parser_bytes(source)
        try:
            parsed = await parser.parse(raw, source=source)
        except OSError as exc:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                str(exc) or "Document parsing failed",
                retryable=True,
            ) from exc
        chars_limit = self.max_extracted_chars_by_type.get(
            source.type, self.max_extracted_chars
        )
        return parsed.text, chars_limit, parsed.images

    async def ingest(
        self,
        source: IngestionSource,
        *,
        reuse_if_fingerprint: str | None = None,
        existing_chunks: int | None = None,
    ) -> IngestionResult:
        content_hash: str | None = None
        parsed_images: tuple[ExtractedImageRef, ...] = ()
        raw_sha256: str | None = None
        try:
            if source.type in (SourceType.TEXT, SourceType.TXT):
                raw_text, max_chars, parsed_images = await self._extract_raw_content(source)
            else:
                parser, raw = await self._fetch_parser_bytes(source)
                raw_sha256 = hashlib.sha256(raw).hexdigest()
                if reuse_if_fingerprint is not None:
                    cache_key = (source.workspace_id, source.source_id, reuse_if_fingerprint)
                    cached = self._parsed_cache.get(cache_key)
                    if (
                        cached is not None
                        and cached[0] == raw_sha256
                        and self.index_fingerprint(cached[1]) == reuse_if_fingerprint
                    ):
                        self._parsed_cache.move_to_end(cache_key)
                        preserved_chunks = (
                            existing_chunks
                            if (existing_chunks is not None and existing_chunks >= 1)
                            else cached[2]
                        )
                        return IngestionResult(
                            source_id=source.source_id,
                            agent_id=source.agent_id,
                            status=IngestionStatus.READY,
                            chunks=preserved_chunks,
                            content_hash=cached[1],
                        )
                try:
                    parsed = await parser.parse(raw, source=source)
                except OSError as exc:
                    raise IngestionError(
                        IngestionErrorCode.PARSE_FAILED,
                        str(exc) or "Document parsing failed",
                        retryable=True,
                    ) from exc
                max_chars = self.max_extracted_chars_by_type.get(
                    source.type, self.max_extracted_chars
                )
                raw_text = parsed.text
                parsed_images = parsed.images

            if len(raw_text) > _LARGE_TEXT_OFFLOAD_THRESHOLD:
                normalized, content_hash = await asyncio.to_thread(
                    _normalize_and_hash, raw_text, max_chars=max_chars
                )
            else:
                normalized, content_hash = _normalize_and_hash(raw_text, max_chars=max_chars)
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
            if len(document.text) > _LARGE_TEXT_OFFLOAD_THRESHOLD:
                chunks = await asyncio.to_thread(
                    self.chunker.chunk,
                    document.text,
                    source=source,
                    content_hash=document.content_hash,
                )
            else:
                chunks = self.chunker.chunk(
                    document.text, source=source, content_hash=document.content_hash
                )
            if not chunks:
                raise IngestionError(IngestionErrorCode.EMPTY_CONTENT, "Input text is empty")
            if reuse_if_fingerprint is not None:
                fingerprint = self.index_fingerprint(document.content_hash)
                if fingerprint == reuse_if_fingerprint:
                    preserved_chunks = (
                        existing_chunks
                        if (existing_chunks is not None and existing_chunks >= 1)
                        else len(chunks)
                    )
                    if raw_sha256 is not None:
                        self._record_parsed_cache(
                            workspace_id=source.workspace_id,
                            source_id=source.source_id,
                            fingerprint=fingerprint,
                            raw_sha256=raw_sha256,
                            content_hash=document.content_hash,
                            chunks_count=preserved_chunks,
                        )
                    return IngestionResult(
                        source_id=source.source_id,
                        agent_id=source.agent_id,
                        status=IngestionStatus.READY,
                        chunks=preserved_chunks,
                        content_hash=document.content_hash,
                    )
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
                    payload=_chunk_payload(
                        chunk,
                        source=source,
                        content_hash=document.content_hash,
                        model_id=self.embedding_model.model_id,
                    ),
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
            upserted_any = False
            for offset in range(0, len(items), self.upsert_batch_size):
                try:
                    await self.vector_store.upsert(
                        ns, items[offset : offset + self.upsert_batch_size]
                    )
                    upserted_any = True
                except (VectorStoreError, RuntimeError, OSError) as exc:
                    if upserted_any:
                        rollback_attempts = 2
                        for attempt in range(rollback_attempts):
                            try:
                                await self.vector_store.delete(ns, Filter())
                                break
                            except Exception:
                                if attempt + 1 < rollback_attempts:
                                    await asyncio.sleep(0.02)
                                else:
                                    logger.warning(
                                        "Failed to clean up partial vectors for source %s",
                                        source.source_id,
                                        exc_info=True,
                                    )
                    retryable = exc.retryable if isinstance(exc, VectorStoreError) else True
                    raise IngestionError(
                        IngestionErrorCode.UPSERT_FAILED,
                        str(exc) or "Vector upsert failed",
                        retryable=retryable,
                    ) from exc
            if raw_sha256 is not None:
                self._record_parsed_cache(
                    workspace_id=source.workspace_id,
                    source_id=source.source_id,
                    fingerprint=self.index_fingerprint(document.content_hash),
                    raw_sha256=raw_sha256,
                    content_hash=document.content_hash,
                    chunks_count=len(items),
                )
            return IngestionResult(
                source_id=source.source_id,
                agent_id=source.agent_id,
                status=IngestionStatus.READY,
                chunks=len(items),
                content_hash=content_hash,
            )
        except IngestionError as exc:
            self._clear_parsed_cache_for_source(source.workspace_id, source.source_id)
            await self._cleanup_parsed_images(source, parsed_images)
            return self._failed(
                source,
                exc.code,
                retryable=exc.retryable,
                content_hash=content_hash,
            )
        except Exception:
            self._clear_parsed_cache_for_source(source.workspace_id, source.source_id)
            await self._cleanup_parsed_images(source, parsed_images)
            logger.exception("Unexpected error while ingesting source %s", source.source_id)
            raise
        except BaseException:
            self._clear_parsed_cache_for_source(source.workspace_id, source.source_id)
            await self._cleanup_parsed_images(source, parsed_images)
            raise

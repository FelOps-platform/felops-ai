"""Ports for fetching, parsing, vision OCR, image storage, and chunking."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from felops.domain.ingestion import IngestionSource, ParsedDocument, SourceType, TextChunk


@runtime_checkable
class TextFetcher(Protocol):
    """Fetch raw bytes for a text source reference."""

    async def fetch(self, ref: str) -> bytes: ...


@runtime_checkable
class SourceFetcher(Protocol):
    """Fetch raw bytes for a source reference with source-type validation."""

    async def fetch(self, ref: str, *, source_type: SourceType = SourceType.TXT) -> bytes: ...


@runtime_checkable
class DocumentParser(Protocol):
    """Parse raw binary or markup source bytes into normalized Markdown."""

    async def parse(self, raw: bytes, *, source: IngestionSource) -> ParsedDocument: ...


@runtime_checkable
class VisionClient(Protocol):
    """External multimodal vision client for image descriptions and page OCR."""

    async def describe_image(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        context_hint: str | None = None,
    ) -> str: ...

    async def ocr_page_to_markdown(
        self,
        page_image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        language_hint: str | None = None,
    ) -> str: ...


@runtime_checkable
class ImageStore(Protocol):
    """Persist and purge extracted document images scoped by workspace and source.

    V1 implements this port with a local filesystem adapter (``LocalFileImageStore``).
    Production deployments are expected to swap in object storage (cloud S3 or
    self-hosted MinIO) or Postgres behind this Protocol without changing callers.
    """

    async def save(
        self,
        *,
        workspace_id: str,
        source_id: str,
        image_id: str,
        data: bytes,
        mime_type: str = "image/png",
    ) -> str: ...

    async def delete_source(self, *, workspace_id: str, source_id: str) -> int: ...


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

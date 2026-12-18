"""Domain types for source ingestion and text chunking."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class SourceType(StrEnum):
    TEXT = "text"
    TXT = "txt"
    URL = "url"
    PDF = "pdf"
    DOCX = "docx"


class PageRoute(StrEnum):
    EMPTY = "empty"
    DIGITAL = "digital"
    OCR_SCANNED = "ocr_scanned"
    OCR_ARABIC = "ocr_arabic"


class IngestionStatus(StrEnum):
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class IngestionErrorCode(StrEnum):
    FETCH_FAILED = "fetch_failed"
    UNSUPPORTED_TYPE = "unsupported_type"
    EMPTY_CONTENT = "empty_content"
    PARSE_FAILED = "parse_failed"
    EMBED_FAILED = "embed_failed"
    UPSERT_FAILED = "upsert_failed"
    VALIDATION_ERROR = "validation_error"


class IngestionSource(BaseModel, frozen=True):
    """A source submitted for ingestion."""

    workspace_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    type: SourceType
    name: str = Field(min_length=1)
    ref: str

    @model_validator(mode="after")
    def validate_nonblank_strings(self) -> IngestionSource:
        for field_name in ("workspace_id", "agent_id", "source_id", "name"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be blank")
        if self.type != SourceType.TEXT and not self.ref.strip():
            raise ValueError("ref must not be blank for this source type")
        return self


class Document(BaseModel, frozen=True):
    """Normalized source content and its stable content hash."""

    source_id: str = Field(min_length=1)
    type: SourceType
    name: str = Field(min_length=1)
    text: str = Field(min_length=1)
    content_hash: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_nonblank_strings(self) -> Document:
        for field_name in ("source_id", "name", "text", "content_hash"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be blank")
        return self


class ExtractedImageRef(BaseModel, frozen=True):
    """Reference to an image extracted and persisted during document parsing."""

    image_id: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    storage_key: str = Field(min_length=1)
    mime_type: str = Field(default="image/png", min_length=1)
    sha256: str = Field(min_length=1)
    description: str | None = None

    @model_validator(mode="after")
    def validate_nonblank_strings(self) -> ExtractedImageRef:
        for field_name in ("image_id", "storage_key", "mime_type", "sha256"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be blank")
        return self


class ParsedDocument(BaseModel, frozen=True):
    """Structured Markdown and metadata produced by a document parser."""

    text: str = Field(min_length=1)
    page_count: int | None = Field(default=None, ge=1)
    page_routes: tuple[PageRoute, ...] = ()
    images: tuple[ExtractedImageRef, ...] = ()

    @model_validator(mode="after")
    def validate_document_metadata(self) -> ParsedDocument:
        if not self.text.strip():
            raise ValueError("text must not be blank")
        if self.page_count is not None:
            if self.page_routes and len(self.page_routes) != self.page_count:
                raise ValueError("page_routes length must match page_count")
            for image in self.images:
                if image.page_number > self.page_count:
                    raise ValueError("image page_number must not exceed page_count")
        return self


class TextChunk(BaseModel, frozen=True):
    """A section of normalized text with source character offsets."""

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    total_chunks: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    heading: str | None = None
    heading_path: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_bounds(self) -> TextChunk:
        if not self.id.strip():
            raise ValueError("id must not be blank")
        if not self.text.strip():
            raise ValueError("text must not be blank")
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        if self.chunk_index >= self.total_chunks:
            raise ValueError("chunk_index must be less than total_chunks")
        if self.heading is not None and not self.heading.strip():
            raise ValueError("heading must not be blank")
        if any(not entry.strip() for entry in self.heading_path):
            raise ValueError("heading_path entries must not be blank")
        if self.heading_path and self.heading != self.heading_path[-1]:
            raise ValueError("heading must match the last entry of heading_path")
        return self


class ChunkingConfig(BaseModel, frozen=True):
    """Chunk size and overlap settings."""

    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=100, ge=0)

    @model_validator(mode="after")
    def validate_overlap(self) -> ChunkingConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return self


class IngestionResult(BaseModel, frozen=True):
    """Outcome of ingesting one source."""

    source_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    status: IngestionStatus
    chunks: int = Field(default=0, ge=0)
    content_hash: str | None = None
    error: IngestionErrorCode | None = None
    retryable: bool = False

    @model_validator(mode="after")
    def validate_invariants(self) -> IngestionResult:
        if not self.source_id.strip() or not self.agent_id.strip():
            raise ValueError("source_id and agent_id must not be blank")
        if self.status is not IngestionStatus.FAILED and self.retryable:
            raise ValueError("only failed results may be retryable")
        if self.status is IngestionStatus.READY:
            if self.chunks < 1:
                raise ValueError("ready results must contain at least one chunk")
            if self.error is not None:
                raise ValueError("ready results must not have an error")
        elif self.status is IngestionStatus.FAILED and self.error is None:
            raise ValueError("failed results must include an error")
        elif self.status is IngestionStatus.PROCESSING and self.error is not None:
            raise ValueError("processing results must not have an error")
        return self


class IngestionError(Exception):
    """An expected ingestion failure with retry guidance."""

    def __init__(
        self,
        code: IngestionErrorCode,
        message: str,
        retryable: bool = False,
    ) -> None:
        self.code = code
        self.message = message
        self.retryable = retryable
        super().__init__(message)

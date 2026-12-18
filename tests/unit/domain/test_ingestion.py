"""Tests for ingestion domain values and ports."""

from dataclasses import dataclass

import pytest
from pydantic import ValidationError

from felops.domain.ingestion import (
    ChunkingConfig,
    Document,
    ExtractedImageRef,
    IngestionError,
    IngestionErrorCode,
    IngestionResult,
    IngestionSource,
    IngestionStatus,
    PageRoute,
    ParsedDocument,
    SourceType,
    TextChunk,
)
from felops.ports.ingestion import (
    Chunker,
    DocumentParser,
    ImageStore,
    SourceFetcher,
    TextFetcher,
    VisionClient,
)


def source(**overrides: object) -> IngestionSource:
    values: dict[str, object] = {
        "workspace_id": "ws-1",
        "agent_id": "agent-1",
        "source_id": "source-1",
        "type": SourceType.TXT,
        "name": "notes",
        "ref": "notes.txt",
    }
    values.update(overrides)
    return IngestionSource(**values)  # type: ignore[arg-type]


def chunk(**overrides: object) -> TextChunk:
    values: dict[str, object] = {
        "id": "chunk-1",
        "text": "hello",
        "chunk_index": 0,
        "total_chunks": 1,
        "char_start": 0,
        "char_end": 5,
    }
    values.update(overrides)
    return TextChunk(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["workspace_id", "agent_id", "source_id", "name"])
@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_source_rejects_blank_required_strings(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        source(**{field: value})


@pytest.mark.parametrize("kind", [SourceType.TXT, SourceType.URL, SourceType.PDF, SourceType.DOCX])
@pytest.mark.parametrize("ref", ["", "  "])
def test_non_text_source_requires_nonblank_ref(kind: SourceType, ref: str) -> None:
    with pytest.raises(ValidationError):
        source(type=kind, ref=ref)


def test_text_source_ref_is_deferred_to_pipeline_normalization() -> None:
    assert source(type=SourceType.TEXT, ref="").ref == ""


def test_source_accepts_all_source_types() -> None:
    for kind in SourceType:
        assert source(type=kind).type is kind


def test_source_is_frozen() -> None:
    value = source()
    with pytest.raises(ValidationError):
        value.name = "changed"  # type: ignore[misc]


@pytest.mark.parametrize("field", ["source_id", "name", "text", "content_hash"])
def test_document_rejects_empty_required_fields(field: str) -> None:
    values: dict[str, object] = {
        "source_id": "s",
        "type": SourceType.TEXT,
        "name": "n",
        "text": "body",
        "content_hash": "h",
    }
    values[field] = ""
    with pytest.raises(ValidationError):
        Document(**values)  # type: ignore[arg-type]


def test_document_creation_and_frozen() -> None:
    value = Document(source_id="s", type=SourceType.PDF, name="n", text="body", content_hash="abc")
    assert value.type is SourceType.PDF
    with pytest.raises(ValidationError):
        value.text = "other"  # type: ignore[misc]


def test_text_chunk_creation_and_optional_heading() -> None:
    assert chunk().heading is None
    assert chunk().heading_path == ()
    assert chunk(heading="Overview").heading == "Overview"
    with_path = chunk(heading="Fees", heading_path=("Shipping Policy", "Fees"))
    assert with_path.heading_path == ("Shipping Policy", "Fees")
    # Backward compatibility: legacy heading values without heading_path remain valid.
    assert chunk(heading="Title").heading == "Title"


@pytest.mark.parametrize("heading", ["", "   ", "\t\n"])
def test_text_chunk_rejects_blank_heading(heading: str) -> None:
    with pytest.raises(ValidationError, match="heading must not be blank"):
        chunk(heading=heading)


def test_text_chunk_rejects_heading_that_disagrees_with_heading_path() -> None:
    with pytest.raises(ValidationError, match="heading must match the last entry of heading_path"):
        chunk(heading="Rates", heading_path=("Shipping", "Fees"))


@pytest.mark.parametrize(
    "heading_path",
    [("",), ("   ",), ("\t\n",), ("Valid", ""), ("Valid", "  ", "Also Valid")],
)
def test_text_chunk_rejects_blank_heading_path_entries(heading_path: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError, match="heading_path entries must not be blank"):
        chunk(heading_path=heading_path)


@pytest.mark.parametrize("field", ["id", "text"])
def test_chunk_rejects_empty_text_or_id(field: str) -> None:
    with pytest.raises(ValidationError):
        chunk(**{field: ""})


@pytest.mark.parametrize("field", ["id", "text"])
@pytest.mark.parametrize("value", [" ", "\t\n"])
def test_chunk_rejects_whitespace_only_id_or_text(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        chunk(**{field: value})


@pytest.mark.parametrize(
    "overrides",
    [
        {"chunk_index": -1},
        {"total_chunks": 0},
        {"char_start": -1},
        {"char_end": 0},
        {"char_start": 5, "char_end": 5},
        {"char_start": 6, "char_end": 5},
        {"chunk_index": 1, "total_chunks": 1},
    ],
)
def test_chunk_rejects_invalid_bounds_and_indices(overrides: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        chunk(**overrides)


def test_chunking_config_defaults_and_custom_values() -> None:
    assert ChunkingConfig().chunk_size == 1000
    assert ChunkingConfig().chunk_overlap == 100
    assert ChunkingConfig(chunk_size=200, chunk_overlap=0).chunk_size == 200


@pytest.mark.parametrize(
    "values",
    [
        {"chunk_size": 0},
        {"chunk_size": -1},
        {"chunk_overlap": -1},
        {"chunk_size": 10, "chunk_overlap": 10},
        {"chunk_size": 10, "chunk_overlap": 11},
    ],
)
def test_chunking_config_rejects_invalid_size_or_overlap(values: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        ChunkingConfig(**values)


def test_ingestion_result_defaults_and_frozen() -> None:
    result = IngestionResult(source_id="s", agent_id="a", status=IngestionStatus.PROCESSING)
    assert result.chunks == 0
    assert result.content_hash is None
    assert result.error is None
    with pytest.raises(ValidationError):
        result.status = IngestionStatus.READY  # type: ignore[misc]


def test_ingestion_result_validates_counts_and_strings() -> None:
    with pytest.raises(ValidationError):
        IngestionResult(
            source_id="s", agent_id="a", status=IngestionStatus.READY, chunks=-1
        )
    with pytest.raises(ValidationError):
        IngestionResult(source_id=" ", agent_id="a", status=IngestionStatus.READY)


@pytest.mark.parametrize(
    "values",
    [
        {"status": IngestionStatus.READY},
        {"status": IngestionStatus.READY, "chunks": 0},
        {"status": IngestionStatus.READY, "chunks": 1, "error": IngestionErrorCode.PARSE_FAILED},
        {"status": IngestionStatus.FAILED},
        {"status": IngestionStatus.PROCESSING, "error": IngestionErrorCode.FETCH_FAILED},
    ],
)
def test_ingestion_result_rejects_invalid_status_invariants(
    values: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        IngestionResult(source_id="s", agent_id="a", **values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "status,extra",
    [
        (IngestionStatus.READY, {"chunks": 1}),
        (IngestionStatus.PROCESSING, {}),
    ],
)
def test_ingestion_result_rejects_retryable_non_failed_status(
    status: IngestionStatus, extra: dict[str, object]
) -> None:
    with pytest.raises(ValidationError):
        IngestionResult(
            source_id="s",
            agent_id="a",
            status=status,
            retryable=True,
            **extra,
        )


def test_ingestion_result_accepts_each_status_with_valid_invariants() -> None:
    processing = IngestionResult(
        source_id="s", agent_id="a", status=IngestionStatus.PROCESSING
    )
    ready = IngestionResult(
        source_id="s", agent_id="a", status=IngestionStatus.READY, chunks=1
    )
    failed = IngestionResult(
        source_id="s",
        agent_id="a",
        status=IngestionStatus.FAILED,
        error=IngestionErrorCode.FETCH_FAILED,
    )
    assert processing.error is None
    assert ready.chunks == 1
    assert failed.error is IngestionErrorCode.FETCH_FAILED


def test_ingestion_result_accepts_error_and_content_hash() -> None:
    result = IngestionResult(
        source_id="s",
        agent_id="a",
        status=IngestionStatus.FAILED,
        error=IngestionErrorCode.FETCH_FAILED,
        content_hash="hash",
    )
    assert result.error is IngestionErrorCode.FETCH_FAILED
    assert result.content_hash == "hash"


def test_ingestion_error_stores_fields_and_is_exception() -> None:
    error = IngestionError(IngestionErrorCode.PARSE_FAILED, "bad document", retryable=True)
    assert isinstance(error, Exception)
    assert error.code is IngestionErrorCode.PARSE_FAILED
    assert error.message == "bad document"
    assert error.retryable is True
    assert str(error) == "bad document"
    assert IngestionError(IngestionErrorCode.FETCH_FAILED, "offline").retryable is False


def test_ingestion_enums_have_expected_values() -> None:
    assert [item.value for item in SourceType] == ["text", "txt", "url", "pdf", "docx"]
    assert [item.value for item in IngestionStatus] == ["processing", "ready", "failed"]
    assert [item.value for item in IngestionErrorCode] == [
        "fetch_failed", "unsupported_type", "empty_content", "parse_failed",
        "embed_failed", "upsert_failed", "validation_error",
    ]


def test_protocols_are_runtime_checkable() -> None:
    @dataclass
    class Fetcher:
        async def fetch(self, ref: str) -> bytes:
            return ref.encode()

    @dataclass
    class BasicChunker:
        def chunk(
            self,
            text: str,
            *,
            source: IngestionSource,
            content_hash: str,
        ) -> list[TextChunk]:
            return []

    assert isinstance(Fetcher(), TextFetcher)
    assert isinstance(BasicChunker(), Chunker)
    assert not isinstance(object(), TextFetcher)
    assert not isinstance(object(), Chunker)
    assert not isinstance(object(), SourceFetcher)
    assert not isinstance(object(), DocumentParser)
    assert not isinstance(object(), VisionClient)
    assert not isinstance(object(), ImageStore)

    class FullSourceFetcher:
        async def fetch(self, ref: str, *, source_type: SourceType = SourceType.TXT) -> bytes:
            return ref.encode()

    class StubParser:
        async def parse(self, raw: bytes, *, source: IngestionSource) -> ParsedDocument:
            return ParsedDocument(text="ok", page_count=1)

    class StubVision:
        async def describe_image(
            self,
            image_bytes: bytes,
            *,
            mime_type: str = "image/png",
            context_hint: str | None = None,
        ) -> str:
            return "desc"

        async def ocr_page_to_markdown(
            self,
            page_image_bytes: bytes,
            *,
            mime_type: str = "image/png",
            language_hint: str | None = None,
        ) -> str:
            return "# Page"

    class StubImageStore:
        async def save(
            self,
            *,
            workspace_id: str,
            source_id: str,
            image_id: str,
            data: bytes,
            mime_type: str = "image/png",
        ) -> str:
            return f"local://{workspace_id}/{source_id}/{image_id}.png"

        async def delete_source(self, *, workspace_id: str, source_id: str) -> int:
            return 0

    assert isinstance(FullSourceFetcher(), SourceFetcher)
    assert isinstance(StubParser(), DocumentParser)
    assert isinstance(StubVision(), VisionClient)
    assert isinstance(StubImageStore(), ImageStore)


def test_parsed_document_and_image_ref_validation() -> None:
    assert [item.value for item in PageRoute] == ["empty", "digital", "ocr_scanned", "ocr_arabic"]
    img = ExtractedImageRef(
        image_id="p1_img1",
        page_number=1,
        storage_key="local://w/s/p1_img1.png",
        sha256="abc123",
        description="Sales chart",
    )
    doc = ParsedDocument(
        text="# Title",
        page_count=1,
        page_routes=(PageRoute.DIGITAL,),
        images=(img,),
    )
    assert doc.page_routes == (PageRoute.DIGITAL,)
    assert doc.images[0].description == "Sales chart"

    unpaginated = ParsedDocument(text="# Unpaginated DOCX or URL")
    assert unpaginated.page_count is None
    assert unpaginated.page_routes == ()
    assert unpaginated.images == ()

    with pytest.raises(ValidationError):
        ExtractedImageRef(
            image_id="  ",
            page_number=1,
            storage_key="local://w/s/p1_img1.png",
            sha256="abc",
        )
    with pytest.raises(ValidationError):
        ParsedDocument(text="   ", page_count=1)
    with pytest.raises(ValidationError):
        ParsedDocument(text="ok", page_count=0)
    with pytest.raises(ValidationError):
        ParsedDocument(text="ok", page_count=-1)
    with pytest.raises(ValidationError):
        ParsedDocument(
            text="ok",
            page_count=2,
            page_routes=(PageRoute.DIGITAL,),
        )
    with pytest.raises(ValidationError):
        ParsedDocument(
            text="ok",
            page_count=1,
            images=(
                ExtractedImageRef(
                    image_id="p2_img1",
                    page_number=2,
                    storage_key="local:///w/s/p2_img1.png",
                    sha256="abc",
                ),
            ),
        )

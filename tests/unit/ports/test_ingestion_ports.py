"""Contract tests for ingestion ports.

Covers `SourceFetcher`, `DocumentParser`, `VisionClient`, and `ImageStore`.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from felops.adapters.ingestion.fetcher import HttpSourceFetcher
from felops.adapters.ingestion.image_store import LocalFileImageStore
from felops.domain.ingestion import (
    ExtractedImageRef,
    IngestionSource,
    PageRoute,
    ParsedDocument,
    SourceType,
)
from felops.ports.ingestion import DocumentParser, ImageStore, SourceFetcher, VisionClient


class FakeSourceFetcher:
    """In-memory deterministic SourceFetcher fake."""

    def __init__(self, payloads: dict[tuple[str, SourceType], bytes] | None = None) -> None:
        self._payloads = dict(payloads or {})

    async def fetch(self, ref: str, *, source_type: SourceType = SourceType.TXT) -> bytes:
        return self._payloads.get((ref, source_type), b"default-bytes")


class FakeDocumentParser:
    """Deterministic DocumentParser fake."""

    async def parse(self, raw: bytes, *, source: IngestionSource) -> ParsedDocument:
        return ParsedDocument(
            text=raw.decode("utf-8", errors="replace") or "# Empty",
            page_count=1 if source.type is SourceType.PDF else None,
            page_routes=(PageRoute.DIGITAL,) if source.type is SourceType.PDF else (),
        )


class FakeVisionClient:
    """Deterministic VisionClient fake."""

    async def describe_image(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        context_hint: str | None = None,
    ) -> str:
        return f"image({len(image_bytes)} bytes, {mime_type})"

    async def ocr_page_to_markdown(
        self,
        page_image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        language_hint: str | None = None,
    ) -> str:
        return f"# OCR ({language_hint or 'auto'})"


class FakeImageStore:
    """In-memory deterministic ImageStore fake."""

    def __init__(self) -> None:
        self.items: dict[tuple[str, str, str], tuple[bytes, str]] = {}

    async def save(
        self,
        *,
        workspace_id: str,
        source_id: str,
        image_id: str,
        data: bytes,
        mime_type: str = "image/png",
    ) -> str:
        if not data:
            raise ValueError("data must not be empty")
        self.items[(workspace_id, source_id, image_id)] = (data, mime_type)
        ext = ".jpg" if mime_type == "image/jpeg" else ".png"
        return f"local:///{workspace_id}/{source_id}/{image_id}{ext}"

    async def delete_source(self, *, workspace_id: str, source_id: str) -> int:
        keys = [k for k in self.items if k[0] == workspace_id and k[1] == source_id]
        for key in keys:
            del self.items[key]
        return len(keys)


class TestIngestionProtocolsStructuralConformance:
    """Verify runtime protocol checks on fakes and concrete adapters."""

    def test_fakes_conform_to_protocols(self, tmp_path: Path) -> None:
        assert isinstance(FakeSourceFetcher(), SourceFetcher)
        assert isinstance(
            HttpSourceFetcher(
                transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=b"ok")),
                resolver=lambda *a, **k: [(None, None, None, None, ("93.184.216.34", 443))],
            ),
            SourceFetcher,
        )
        assert isinstance(FakeDocumentParser(), DocumentParser)
        assert isinstance(FakeVisionClient(), VisionClient)
        assert isinstance(FakeImageStore(), ImageStore)
        assert isinstance(LocalFileImageStore(tmp_path), ImageStore)


class TestSourceFetcherContract:
    @pytest.fixture(params=["fake", "http"])
    def fetcher(self, request: pytest.FixtureRequest) -> SourceFetcher:
        if request.param == "fake":
            return FakeSourceFetcher(
                {
                    ("https://example.com/a.txt", SourceType.TXT): b"hello",
                    ("https://example.com/a.pdf", SourceType.PDF): b"%PDF-1.4",
                }
            )

        def handler(req: httpx.Request) -> httpx.Response:
            if req.url.path.endswith(".pdf"):
                return httpx.Response(
                    200, headers={"content-type": "application/pdf"}, content=b"%PDF-1.4"
                )
            return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"hello")

        return HttpSourceFetcher(
            transport=httpx.MockTransport(handler),
            resolver=lambda *a, **k: [(None, None, None, None, ("93.184.216.34", 443))],
        )

    @pytest.mark.asyncio
    async def test_fetch_supports_txt_and_pdf_source_types(self, fetcher: SourceFetcher) -> None:
        assert (
            await fetcher.fetch("https://example.com/a.txt", source_type=SourceType.TXT)
            == b"hello"
        )
        assert (
            await fetcher.fetch("https://example.com/a.pdf", source_type=SourceType.PDF)
            == b"%PDF-1.4"
        )


class TestDocumentParserAndVisionContracts:
    @pytest.mark.asyncio
    async def test_document_parser_returns_valid_parsed_document(self) -> None:
        parser: DocumentParser = FakeDocumentParser()
        src_pdf = IngestionSource(
            workspace_id="ws-1",
            agent_id="ag-1",
            source_id="src-1",
            type=SourceType.PDF,
            name="doc.pdf",
            ref="https://example.com/doc.pdf",
        )
        parsed_pdf = await parser.parse(b"# Heading", source=src_pdf)
        assert isinstance(parsed_pdf, ParsedDocument)
        assert parsed_pdf.page_count == 1

        src_docx = src_pdf.model_copy(update={"type": SourceType.DOCX, "name": "doc.docx"})
        parsed_docx = await parser.parse(b"# Heading", source=src_docx)
        assert parsed_docx.page_count is None

    @pytest.mark.asyncio
    async def test_vision_client_methods_return_strings(self) -> None:
        vision: VisionClient = FakeVisionClient()
        desc = await vision.describe_image(b"png", mime_type="image/png", context_hint="chart")
        ocr = await vision.ocr_page_to_markdown(b"png", mime_type="image/png", language_hint="ar")
        assert isinstance(desc, str) and desc
        assert isinstance(ocr, str) and ocr


class TestImageStoreContract:
    @pytest.fixture(params=["fake", "local"])
    def image_store(self, request: pytest.FixtureRequest, tmp_path: Path) -> ImageStore:
        if request.param == "fake":
            return FakeImageStore()
        return LocalFileImageStore(tmp_path)

    @pytest.mark.asyncio
    async def test_save_and_delete_source_workspace_isolation(
        self, image_store: ImageStore
    ) -> None:
        key_1 = await image_store.save(
            workspace_id="ws-1",
            source_id="src-1",
            image_id="p1_img1",
            data=b"\x89PNG\r\n\x1a\n",
            mime_type="image/png",
        )
        key_2 = await image_store.save(
            workspace_id="ws-2",
            source_id="src-1",
            image_id="p1_img1",
            data=b"\xff\xd8\xff",
            mime_type="image/jpeg",
        )
        assert key_1 != key_2
        assert key_1.startswith("local:///")
        assert key_2.startswith("local:///")
        ref = ExtractedImageRef(
            image_id="p1_img1",
            page_number=1,
            storage_key=key_1,
            sha256="abc",
        )
        assert ref.storage_key == key_1
        assert await image_store.delete_source(workspace_id="ws-1", source_id="src-1") == 1
        assert await image_store.delete_source(workspace_id="ws-1", source_id="src-1") == 0
        assert await image_store.delete_source(workspace_id="ws-2", source_id="src-1") == 1

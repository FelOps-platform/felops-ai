"""Unit tests for `LightweightPdfParser` and `_pdf_layout` using programmatic PDFs."""

from __future__ import annotations

import asyncio
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pdfplumber
import pytest
from PIL import Image

from felops.adapters.ingestion._pdf_layout import (
    PdfClassifierThresholds,
    _join_wrapped_lines,
    _Line,
    classify_page,
    extract_tables_and_bboxes,
    format_gfm_table,
    is_arabic_char,
)
from felops.adapters.ingestion.image_store import LocalFileImageStore
from felops.adapters.ingestion.pdf_parser import LightweightPdfParser, PdfParserConfig
from felops.domain.ingestion import (
    IngestionError,
    IngestionErrorCode,
    IngestionSource,
    PageRoute,
    SourceType,
)
from felops.ports.ingestion import DocumentParser
from felops.services.ingestion.text import normalize_and_validate_text


def _build_pdf(
    pages: list[dict[str, object]],
    *,
    encrypt: bool = False,
) -> bytes:
    """Build a valid binary PDF 1.4 document with optional images, Arabic CMap, or encryption."""
    objs: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objs.append(body)
        return len(objs)

    f1 = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    f2 = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
    cmap_stream = (
        b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        b"/CMapName /Test-Arabic def\n/CMapType 2 def\n"
        b"1 begincodespacerange\n<20> <7E>\nendcodespacerange\n"
        b"5 beginbfchar\n"
        b"<61> <0627>\n"
        b"<62> <0628>\n"
        b"<63> <062A>\n"
        b"<64> <0645>\n"
        b"<65> <0631>\n"
        b"endbfchar\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    )
    cmap_obj = add_obj(
        f"<< /Length {len(cmap_stream)} >>\nstream\n".encode("ascii")
        + cmap_stream
        + b"\nendstream"
    )
    f3 = add_obj(
        f"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode {cmap_obj} 0 R >>".encode(
            "ascii"
        )
    )

    pages_placeholder = add_obj(b"PLACEHOLDER")
    page_ids: list[int] = []
    for spec in pages:
        res_parts = [f"/Font << /F1 {f1} 0 R /F2 {f2} 0 R /F3 {f3} 0 R >>"]
        raw_images = spec.get("images")
        if raw_images is None and spec.get("image") is not None:
            raw_images = [spec["image"]]
        if raw_images:
            xobj_entries: list[str] = []
            for img_idx, image_spec in enumerate(raw_images, start=1):  # type: ignore[arg-type]
                iw, ih, rgb = image_spec
                comp = zlib.compress(rgb)
                im_id = add_obj(
                    f"<< /Type /XObject /Subtype /Image /Width {iw} /Height {ih} "
                    f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode "
                    f"/Length {len(comp)} >>\nstream\n".encode("ascii")
                    + comp
                    + b"\nendstream"
                )
                xobj_entries.append(f"/Im{img_idx} {im_id} 0 R")
            res_parts.append(f"/XObject << {' '.join(xobj_entries)} >>")
        content: bytes = spec["content"]  # type: ignore[assignment]
        c_id = add_obj(
            f"<< /Length {len(content)} >>\nstream\n".encode("ascii") + content + b"\nendstream"
        )
        cropbox_str = ""
        if spec.get("cropbox") is not None:
            cx0, cy0, cx1, cy1 = spec["cropbox"]  # type: ignore[misc]
            cropbox_str = f"/CropBox [{cx0} {cy0} {cx1} {cy1}] "
        p_id = add_obj(
            f"<< /Type /Page /Parent {pages_placeholder} 0 R /MediaBox [0 0 612 792] "
            f"{cropbox_str}"
            f"/Resources << {' '.join(res_parts)} >> /Contents {c_id} 0 R >>".encode("ascii")
        )
        page_ids.append(p_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objs[pages_placeholder - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )
    cat_id = add_obj(f"<< /Type /Catalog /Pages {pages_placeholder} 0 R >>".encode("ascii"))

    enc_str = ""
    if encrypt:
        enc_id = add_obj(
            b"<< /Filter /Standard /V 1 /R 2 /O <"
            + b"00" * 32
            + b"> /U <"
            + b"00" * 32
            + b"> /P -4 >>"
        )
        enc_str = f" /Encrypt {enc_id} 0 R /ID [<01> <01>]"

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root {cat_id} 0 R{enc_str} >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def _source(source_id: str = "src_pdf_1") -> IngestionSource:
    return IngestionSource(
        workspace_id="ws-1",
        agent_id="agent-1",
        source_id=source_id,
        type=SourceType.PDF,
        name="policy.pdf",
        ref="https://files.example/policy.pdf",
    )


@dataclass
class _FakeVision:
    ocr_markdown: str = "# Scanned Heading\n\nOCR body text."
    image_description: str = "Red status banner diagram."
    fail_on_ocr: Exception | None = None
    fail_on_describe: Exception | None = None

    def __post_init__(self) -> None:
        self.describe_calls: list[dict[str, object]] = []
        self.ocr_calls: list[dict[str, object]] = []

    async def describe_image(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        context_hint: str | None = None,
    ) -> str:
        self.describe_calls.append(
            {"size": len(image_bytes), "mime_type": mime_type, "context_hint": context_hint}
        )
        if self.fail_on_describe is not None:
            raise self.fail_on_describe
        return self.image_description

    async def ocr_page_to_markdown(
        self,
        page_image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        language_hint: str | None = None,
    ) -> str:
        self.ocr_calls.append(
            {"size": len(page_image_bytes), "mime_type": mime_type, "language_hint": language_hint}
        )
        if self.fail_on_ocr is not None:
            raise self.fail_on_ocr
        return self.ocr_markdown


def test_satisfies_document_parser_protocol() -> None:
    assert isinstance(LightweightPdfParser(), DocumentParser)


@pytest.mark.asyncio
async def test_digital_pdf_preserves_headings_table_bullets_and_inline_image(
    tmp_path: Path,
) -> None:
    rgb = bytes([200, 40, 40] * (120 * 80))
    content = (
        b"BT /F1 22 Tf 1 0 0 1 72 720 Tm (Shipping Policy) Tj ET\n"
        b"BT /F1 11 Tf 1 0 0 1 72 690 Tm (Orders ship within two business days.) Tj ET\n"
        b"BT /F1 16 Tf 1 0 0 1 72 650 Tm (Delivery Rates) Tj ET\n"
        b"1 w 72 540 300 60 re S 72 570 m 372 570 l S 222 540 m 222 600 l S\n"
        b"BT /F2 11 Tf 1 0 0 1 80 580 Tm (Tier) Tj 1 0 0 1 230 580 Tm (Fee) Tj ET\n"
        b"BT /F1 11 Tf 1 0 0 1 80 550 Tm (Express) Tj 1 0 0 1 230 550 Tm (25 SAR) Tj ET\n"
        b"q 120 0 0 80 72 410 cm /Im1 Do Q\n"
        b"BT /F1 11 Tf 1 0 0 1 72 370 Tm (- Standard tracking included) Tj ET\n"
        b"BT /F1 11 Tf 1 0 0 1 72 345 Tm (Final support notice.) Tj ET\n"
    )
    raw = _build_pdf([{"content": content, "image": (120, 80, rgb)}])
    image_store = LocalFileImageStore(tmp_path)
    vision = _FakeVision(image_description="Chart of regional delivery zones.")
    parser = LightweightPdfParser(vision_client=vision, image_store=image_store)

    parsed = await parser.parse(raw, source=_source())

    assert parsed.page_count == 1
    assert parsed.page_routes == (PageRoute.DIGITAL,)
    assert len(parsed.images) == 1
    assert parsed.images[0].storage_key == "local:///ws-1/src_pdf_1/p1_img1.png"
    assert (tmp_path / "ws-1" / "src_pdf_1" / "p1_img1.png").is_file()
    assert "# Shipping Policy" in parsed.text
    assert "## Delivery Rates" in parsed.text
    assert "| Tier | Fee |\n| --- | --- |\n| Express | 25 SAR |" in parsed.text
    assert "> Image description: Chart of regional delivery zones." in parsed.text
    assert "- Standard tracking included" in parsed.text
    # Ensure table cells are not duplicated outside the Markdown table.
    assert parsed.text.count("Express") == 1
    # Ensure vertical ordering: heading -> table -> image description -> bottom text.
    pos_heading = parsed.text.index("## Delivery Rates")
    pos_table = parsed.text.index("| Tier | Fee |")
    pos_image = parsed.text.index("> Image description:")
    pos_footer = parsed.text.index("Final support notice.")
    assert pos_heading < pos_table < pos_image < pos_footer
    assert len(vision.describe_calls) == 1
    assert len(vision.ocr_calls) == 0


@pytest.mark.asyncio
async def test_digital_pdf_omits_image_description_when_vision_unconfigured(
    tmp_path: Path,
) -> None:
    rgb = bytes([20, 120, 220] * (120 * 80))
    content = (
        b"BT /F1 11 Tf 1 0 0 1 72 700 Tm "
        b"(Company overview paragraph with enough digital text.) Tj ET\n"
        b"q 120 0 0 80 72 500 cm /Im1 Do Q\n"
    )
    raw = _build_pdf([{"content": content, "image": (120, 80, rgb)}])
    image_store = LocalFileImageStore(tmp_path)
    parser = LightweightPdfParser(vision_client=None, image_store=image_store)

    parsed = await parser.parse(raw, source=_source())

    assert parsed.page_routes == (PageRoute.DIGITAL,)
    assert len(parsed.images) == 1
    assert parsed.images[0].description is None
    assert "[Image omitted: vision model not configured]" in parsed.text
    assert (tmp_path / "ws-1" / "src_pdf_1" / "p1_img1.png").is_file()


@pytest.mark.asyncio
async def test_digital_pdf_filters_tiny_images_and_caps_count(tmp_path: Path) -> None:
    small_rgb = bytes([10, 10, 10] * (16 * 16))
    content = (
        b"BT /F1 11 Tf 1 0 0 1 72 700 Tm "
        b"(Digital document containing only a tiny decorative icon.) Tj ET\n"
        b"q 16 0 0 16 72 600 cm /Im1 Do Q\n"
    )
    raw = _build_pdf([{"content": content, "image": (16, 16, small_rgb)}])
    image_store = LocalFileImageStore(tmp_path)
    vision = _FakeVision()
    parser = LightweightPdfParser(vision_client=vision, image_store=image_store)

    parsed = await parser.parse(raw, source=_source())

    assert parsed.images == ()
    assert vision.describe_calls == []
    assert not (tmp_path / "ws-1" / "src_pdf_1").exists()


@pytest.mark.asyncio
async def test_scanned_and_arabic_pages_route_to_vision_ocr() -> None:
    scan_rgb = bytes([240, 240, 240] * (500 * 700))
    scanned_page = {"content": b"q 500 0 0 700 50 50 cm /Im1 Do Q\n", "image": (500, 700, scan_rgb)}
    arabic_page = {"content": b"BT /F3 12 Tf 1 0 0 1 72 700 Tm (abcdeabcdeabcdeabcde) Tj ET\n"}
    raw = _build_pdf([scanned_page, arabic_page])
    vision = _FakeVision(ocr_markdown="# عنوان الصفحة\n\nنص عربي واضح.")
    parser = LightweightPdfParser(vision_client=vision)

    parsed = await parser.parse(raw, source=_source())

    assert parsed.page_count == 2
    assert parsed.page_routes == (PageRoute.OCR_SCANNED, PageRoute.OCR_ARABIC)
    assert [call["language_hint"] for call in vision.ocr_calls] == [None, "ar"]
    assert "# عنوان الصفحة" in parsed.text


@pytest.mark.asyncio
async def test_scanned_or_arabic_pdf_fails_when_vision_unconfigured(tmp_path: Path) -> None:
    scan_rgb = bytes([240, 240, 240] * (500 * 700))
    raw = _build_pdf(
        [{"content": b"q 500 0 0 700 50 50 cm /Im1 Do Q\n", "image": (500, 700, scan_rgb)}]
    )
    image_store = LocalFileImageStore(tmp_path)
    parser = LightweightPdfParser(vision_client=None, image_store=image_store)

    with pytest.raises(IngestionError) as err:
        await parser.parse(raw, source=_source())
    assert err.value.code is IngestionErrorCode.PARSE_FAILED
    assert err.value.retryable is False


@pytest.mark.asyncio
async def test_transient_vision_error_cleans_up_partial_images(tmp_path: Path) -> None:
    rgb = bytes([50, 150, 50] * (120 * 80))
    page_1 = {
        "content": (
            b"BT /F1 11 Tf 1 0 0 1 72 700 Tm "
            b"(Page one digital content with an embedded chart.) Tj ET\n"
            b"q 120 0 0 80 72 500 cm /Im1 Do Q\n"
        ),
        "image": (120, 80, rgb),
    }
    scan_rgb = bytes([240, 240, 240] * (500 * 700))
    page_2 = {"content": b"q 500 0 0 700 50 50 cm /Im1 Do Q\n", "image": (500, 700, scan_rgb)}
    raw = _build_pdf([page_1, page_2])

    image_store = LocalFileImageStore(tmp_path)
    vision = _FakeVision(
        fail_on_ocr=IngestionError(IngestionErrorCode.PARSE_FAILED, "rate limited", retryable=True)
    )
    parser = LightweightPdfParser(vision_client=vision, image_store=image_store)

    with pytest.raises(IngestionError) as err:
        await parser.parse(raw, source=_source("src_cleanup"))
    assert err.value.code is IngestionErrorCode.PARSE_FAILED
    assert err.value.retryable is True
    assert not (tmp_path / "ws-1" / "src_cleanup").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_bytes",
    [
        b"not a pdf file at all",
        b"%PDF-1.4\ncorrupt body without xref or catalog",
    ],
)
async def test_corrupt_and_non_pdf_bytes_fail_cleanly(bad_bytes: bytes) -> None:
    parser = LightweightPdfParser()
    with pytest.raises(IngestionError) as err:
        await parser.parse(bad_bytes, source=_source())
    assert err.value.code is IngestionErrorCode.PARSE_FAILED
    assert err.value.retryable is False


@pytest.mark.asyncio
async def test_encrypted_pdf_and_page_limit_are_rejected() -> None:
    parser = LightweightPdfParser(config=PdfParserConfig(max_pages=2))
    enc = _build_pdf(
        [{"content": b"BT /F1 11 Tf 1 0 0 1 72 700 Tm (Encrypted text.) Tj ET\n"}],
        encrypt=True,
    )
    with pytest.raises(IngestionError) as enc_err:
        await parser.parse(enc, source=_source())
    assert enc_err.value.code is IngestionErrorCode.PARSE_FAILED
    assert enc_err.value.retryable is False

    three_pages = _build_pdf(
        [{"content": b"BT /F1 11 Tf 1 0 0 1 72 700 Tm (Digital page text content.) Tj ET\n"}]
        * 3
    )
    with pytest.raises(IngestionError) as limit_err:
        await parser.parse(three_pages, source=_source())
    assert limit_err.value.code is IngestionErrorCode.VALIDATION_ERROR
    assert limit_err.value.retryable is False


@pytest.mark.asyncio
async def test_blank_pdf_raises_empty_content_and_control_chars_sanitize() -> None:
    blank = _build_pdf([{"content": b""}])
    with pytest.raises(IngestionError) as empty_err:
        await LightweightPdfParser().parse(blank, source=_source())
    assert empty_err.value.code is IngestionErrorCode.EMPTY_CONTENT

    raw_with_controls = _build_pdf(
        [
            {
                "content": (
                    b"BT /F1 11 Tf 1 0 0 1 72 700 Tm "
                    b"(Clean text\\014with form feed and enough digital text.) Tj ET\n"
                )
            }
        ]
    )
    parsed = await LightweightPdfParser().parse(raw_with_controls, source=_source())
    normalized = normalize_and_validate_text(parsed.text)
    assert "Clean text" in normalized


@pytest.mark.asyncio
async def test_garbled_cid_text_routes_to_ocr_scanned() -> None:
    garbled = _build_pdf(
        [
            {
                "content": (
                    b"BT /F1 11 Tf 1 0 0 1 72 700 Tm "
                    b"(\\(cid:12\\)\\(cid:34\\)\\(cid:56\\)\\(cid:78\\)\\(cid:90\\)) Tj ET\n"
                )
            }
        ]
    )
    vision = _FakeVision(ocr_markdown="# Recovered Title\n\nRecovered text.")
    parsed = await LightweightPdfParser(vision_client=vision).parse(garbled, source=_source())
    assert parsed.page_routes == (PageRoute.OCR_SCANNED,)
    assert "Recovered Title" in parsed.text


@pytest.mark.asyncio
async def test_parsing_runs_off_asyncio_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _build_pdf(
        [{"content": b"BT /F1 11 Tf 1 0 0 1 72 700 Tm (Event loop safety check document.) Tj ET\n"}]
        * 2
    )
    entered = threading.Event()
    release = threading.Event()
    orig_extract = LightweightPdfParser._extract_cpu_stage

    def blocked_extract(
        self: LightweightPdfParser,
        pdf_bytes: bytes,
        *,
        allow_ocr: bool,
    ) -> Any:
        entered.set()
        assert release.wait(timeout=5.0)
        return orig_extract(self, pdf_bytes, allow_ocr=allow_ocr)

    monkeypatch.setattr(LightweightPdfParser, "_extract_cpu_stage", blocked_extract)
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        try:
            while not entered.is_set():
                await asyncio.sleep(0.005)
            for _ in range(5):
                assert not release.is_set()
                ticks += 1
                await asyncio.sleep(0)
        finally:
            release.set()

    parser = LightweightPdfParser()
    parsed, _ = await asyncio.gather(parser.parse(raw, source=_source()), ticker())
    assert parsed.page_count == 2
    assert ticks == 5


@pytest.mark.asyncio
async def test_max_extracted_chars_is_enforced_by_parser() -> None:
    raw = _build_pdf(
        [
            {
                "content": (
                    b"BT /F1 11 Tf 1 0 0 1 72 700 Tm "
                    b"(Digital document with forty-plus characters!) Tj ET\n"
                )
            }
        ]
    )
    parser = LightweightPdfParser(config=PdfParserConfig(max_extracted_chars=10))
    with pytest.raises(IngestionError) as err:
        await parser.parse(raw, source=_source())
    assert err.value.code is IngestionErrorCode.VALIDATION_ERROR
    assert err.value.retryable is False


@pytest.mark.asyncio
async def test_max_images_per_page_and_per_doc_caps_are_enforced(tmp_path: Path) -> None:
    rgb_a = bytes([200, 50, 50] * (120 * 80))
    rgb_b = bytes([50, 200, 50] * (120 * 80))
    rgb_c = bytes([50, 50, 200] * (120 * 80))
    page_content = (
        b"BT /F1 11 Tf 1 0 0 1 72 720 Tm "
        b"(Digital page containing three distinct figures for cap checks.) Tj ET\n"
        b"q 120 0 0 80 72 580 cm /Im1 Do Q\n"
        b"q 120 0 0 80 72 460 cm /Im2 Do Q\n"
        b"q 120 0 0 80 72 340 cm /Im3 Do Q\n"
    )
    imgs = [(120, 80, rgb_a), (120, 80, rgb_b), (120, 80, rgb_c)]
    raw = _build_pdf(
        [
            {"content": page_content, "images": imgs},
            {"content": page_content, "images": imgs},
        ]
    )
    vision = _FakeVision()
    store = LocalFileImageStore(tmp_path)
    parser = LightweightPdfParser(
        vision_client=vision,
        image_store=store,
        config=PdfParserConfig(max_images_per_page=2, max_images_per_doc=3),
    )

    parsed = await parser.parse(raw, source=_source("src_caps"))
    assert [img.image_id for img in parsed.images] == ["p1_img1", "p1_img2", "p2_img1"]
    assert len(vision.describe_calls) == 3


@pytest.mark.asyncio
async def test_overlapping_duplicate_xobject_images_are_deduplicated(tmp_path: Path) -> None:
    rgb = bytes([180, 120, 60] * (120 * 80))
    content = (
        b"BT /F1 11 Tf 1 0 0 1 72 720 Tm "
        b"(Digital page with overlaid alpha mask image at identical box.) Tj ET\n"
        b"q 120 0 0 80 72 500 cm /Im1 Do Q\n"
        b"q 120 0 0 80 72 500 cm /Im2 Do Q\n"
    )
    raw = _build_pdf([{"content": content, "images": [(120, 80, rgb), (120, 80, rgb)]}])
    vision = _FakeVision()
    parser = LightweightPdfParser(
        vision_client=vision,
        image_store=LocalFileImageStore(tmp_path),
    )

    parsed = await parser.parse(raw, source=_source("src_iou"))
    assert len(parsed.images) == 1
    assert len(vision.describe_calls) == 1


@pytest.mark.asyncio
async def test_concurrent_pdf_parses_with_pdfium_succeed(tmp_path: Path) -> None:
    rgb = bytes([90, 140, 210] * (120 * 80))
    digital_with_img = _build_pdf(
        [
            {
                "content": (
                    b"BT /F1 11 Tf 1 0 0 1 72 700 Tm "
                    b"(Concurrent digital document with embedded image.) Tj ET\n"
                    b"q 120 0 0 80 72 500 cm /Im1 Do Q\n"
                ),
                "image": (120, 80, rgb),
            }
        ]
    )
    scan_rgb = bytes([230] * (500 * 700 * 3))
    scanned_pdf = _build_pdf(
        [{"content": b"q 500 0 0 700 50 50 cm /Im1 Do Q\n", "image": (500, 700, scan_rgb)}]
    )
    parser = LightweightPdfParser(
        vision_client=_FakeVision(),
        image_store=LocalFileImageStore(tmp_path),
    )
    results = await asyncio.gather(
        parser.parse(digital_with_img, source=_source("src_c1")),
        parser.parse(scanned_pdf, source=_source("src_c2")),
        parser.parse(digital_with_img, source=_source("src_c3")),
        parser.parse(scanned_pdf, source=_source("src_c4")),
    )
    assert all(res.text.strip() for res in results)


@pytest.mark.asyncio
async def test_cropbox_aligned_image_cropping(tmp_path: Path) -> None:
    red_rgb = bytes([255, 0, 0] * (120 * 80))
    content = (
        b"0 0 1 rg 0 0 612 792 re f\n"
        b"0 0 0 rg BT /F1 11 Tf 1 0 0 1 100 660 Tm "
        b"(Digital text placed clearly inside the page CropBox region.) Tj ET\n"
        b"q 120 0 0 80 80 500 cm /Im1 Do Q\n"
    )
    raw = _build_pdf(
        [
            {
                "content": content,
                "image": (120, 80, red_rgb),
                "cropbox": (72, 100, 540, 720),
            }
        ]
    )
    store = LocalFileImageStore(tmp_path)
    parser = LightweightPdfParser(vision_client=_FakeVision(), image_store=store)
    parsed = await parser.parse(raw, source=_source("src_cropbox"))
    assert len(parsed.images) == 1
    saved_path = tmp_path / "ws-1" / "src_cropbox" / "p1_img1.png"
    with Image.open(saved_path) as img:
        w, h = img.size
        for px, py in ((w // 2, h // 2), (2, 2), (w - 3, h - 3)):
            r, g, b = img.getpixel((px, py))[:3]
            assert r > 200 and g < 50 and b < 50


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [
        zlib.error("corrupt flate stream"),
        IndexError("bad xref"),
        Image.DecompressionBombError("image exceeds pixel limit"),
    ],
)
async def test_malformed_pdf_internal_errors_map_to_non_retryable_parse_failed(
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise exc

    monkeypatch.setattr(pdfplumber, "open", boom)
    raw = _build_pdf([{"content": b"BT /F1 11 Tf 1 0 0 1 72 700 Tm (Sample text.) Tj ET\n"}])
    with pytest.raises(IngestionError) as err:
        await LightweightPdfParser().parse(raw, source=_source())
    assert err.value.code is IngestionErrorCode.PARSE_FAILED
    assert err.value.retryable is False


@pytest.mark.asyncio
async def test_vector_heavy_page_skips_find_tables_and_extracts_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _VectorHeavyPage:
        lines = [object()] * 2001
        rects: list[object] = []
        edges: list[object] = []

        def find_tables(self) -> list[object]:
            raise AssertionError("find_tables should not be called on vector-heavy page")

    assert extract_tables_and_bboxes(_VectorHeavyPage()) == ([], [])

    draw_lines = b"0.5 w\n" + (b"72 500 m 200 500 l S\n" * 2005)
    content = draw_lines + (
        b"BT /F1 11 Tf 1 0 0 1 72 700 Tm "
        b"(Digital text extracted safely alongside thousands of vector lines.) Tj ET\n"
    )
    raw = _build_pdf([{"content": content}])
    called = False
    orig_find = pdfplumber.page.Page.find_tables

    def spy_find(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        return orig_find(self, *args, **kwargs)

    monkeypatch.setattr(pdfplumber.page.Page, "find_tables", spy_find)
    parsed = await LightweightPdfParser().parse(raw, source=_source("src_vectors"))
    assert called is False
    assert "Digital text extracted safely alongside thousands of vector lines." in parsed.text


def test_pdf_parser_config_validates_all_fields() -> None:
    with pytest.raises(ValueError):
        PdfParserConfig(arabic_char_ratio=0.0)
    with pytest.raises(ValueError):
        PdfParserConfig(arabic_char_ratio=1.5)
    with pytest.raises(ValueError):
        PdfParserConfig(arabic_char_ratio=float("nan"))
    with pytest.raises(ValueError):
        PdfParserConfig(arabic_min_chars=0)
    with pytest.raises(ValueError):
        PdfParserConfig(garbled_char_ratio=0.0)
    with pytest.raises(ValueError):
        PdfParserConfig(scan_image_area_ratio=1.2)
    with pytest.raises(ValueError):
        PdfParserConfig(min_image_px=0)
    with pytest.raises(ValueError):
        PdfParserConfig(min_image_area_ratio=-0.1)
    with pytest.raises(ValueError):
        PdfParserConfig(min_digital_chars=-1)
    with pytest.raises(ValueError):
        PdfParserConfig(min_digital_chars=80, scan_max_chars=40)


@pytest.mark.asyncio
async def test_cancelled_error_during_image_save_cancels_siblings_and_cleans_up(
    tmp_path: Path,
) -> None:
    rgb_a = bytes([200, 40, 40] * (120 * 80))
    rgb_b = bytes([40, 200, 40] * (120 * 80))
    content = (
        b"BT /F1 11 Tf 1 0 0 1 72 720 Tm "
        b"(Digital page with two images to test cancellation cleanup.) Tj ET\n"
        b"q 120 0 0 80 72 580 cm /Im1 Do Q\n"
        b"q 120 0 0 80 72 440 cm /Im2 Do Q\n"
    )
    raw = _build_pdf([{"content": content, "images": [(120, 80, rgb_a), (120, 80, rgb_b)]}])

    inner_store = LocalFileImageStore(tmp_path)
    first_saved = asyncio.Event()
    second_started = asyncio.Event()
    sibling_cancelled = False

    class _SlowSecondSaveStore:
        async def save(
            self,
            *,
            workspace_id: str,
            source_id: str,
            image_id: str,
            data: bytes,
            mime_type: str = "image/png",
        ) -> str:
            nonlocal sibling_cancelled
            if image_id == "p1_img1":
                key = await inner_store.save(
                    workspace_id=workspace_id,
                    source_id=source_id,
                    image_id=image_id,
                    data=data,
                    mime_type=mime_type,
                )
                first_saved.set()
                return key
            second_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                sibling_cancelled = True
                raise
            return "unreachable"

        async def delete_source(self, *, workspace_id: str, source_id: str) -> int:
            return await inner_store.delete_source(workspace_id=workspace_id, source_id=source_id)

    parser = LightweightPdfParser(vision_client=_FakeVision(), image_store=_SlowSecondSaveStore())
    task = asyncio.create_task(parser.parse(raw, source=_source("src_cancel")))
    await asyncio.gather(first_saved.wait(), second_started.wait())
    assert (tmp_path / "ws-1" / "src_cancel" / "p1_img1.png").is_file()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert sibling_cancelled is True
    assert not (tmp_path / "ws-1" / "src_cancel").exists()


@pytest.mark.asyncio
async def test_vision_failure_preserves_existing_images_on_retry(tmp_path: Path) -> None:
    store = LocalFileImageStore(tmp_path)
    await store.save(
        workspace_id="ws-1",
        source_id="src_retry",
        image_id="p1_img1",
        data=b"prior-ready-png",
        mime_type="image/png",
    )
    existing_path = tmp_path / "ws-1" / "src_retry" / "p1_img1.png"
    assert existing_path.is_file()

    rgb = bytes([180, 90, 40] * (120 * 80))
    raw = _build_pdf(
        [
            {
                "content": (
                    b"BT /F1 11 Tf 1 0 0 1 72 700 Tm "
                    b"(Digital page retrying after transient vision failure.) Tj ET\n"
                    b"q 120 0 0 80 72 500 cm /Im1 Do Q\n"
                ),
                "image": (120, 80, rgb),
            }
        ]
    )
    vision = _FakeVision(
        fail_on_describe=IngestionError(IngestionErrorCode.PARSE_FAILED, "rate limited", True)
    )
    parser = LightweightPdfParser(vision_client=vision, image_store=store)
    with pytest.raises(IngestionError) as err:
        await parser.parse(raw, source=_source("src_retry"))
    assert err.value.retryable is True
    assert existing_path.is_file()
    assert existing_path.read_bytes() == b"prior-ready-png"


@pytest.mark.asyncio
async def test_vision_failure_cancels_sibling_ocr_tasks() -> None:
    scan_rgb = bytes([240, 240, 240] * (500 * 700))
    scan_page = {"content": b"q 500 0 0 700 50 50 cm /Im1 Do Q\n", "image": (500, 700, scan_rgb)}
    raw = _build_pdf([scan_page] * 4)

    class _SerialFailFirstVision:
        def __init__(self) -> None:
            self._sem = asyncio.Semaphore(1)
            self.ocr_calls: list[int] = []

        async def describe_image(
            self,
            image_bytes: bytes,
            *,
            mime_type: str = "image/png",
            context_hint: str | None = None,
        ) -> str:
            return "unused"

        async def ocr_page_to_markdown(
            self,
            page_image_bytes: bytes,
            *,
            mime_type: str = "image/png",
            language_hint: str | None = None,
        ) -> str:
            async with self._sem:
                self.ocr_calls.append(len(page_image_bytes))
                await asyncio.sleep(0.01)
                if len(self.ocr_calls) == 1:
                    raise IngestionError(IngestionErrorCode.PARSE_FAILED, "page 1 failed", True)
                return "# OK"

    vision = _SerialFailFirstVision()
    parser = LightweightPdfParser(vision_client=vision)
    with pytest.raises(IngestionError) as err:
        await parser.parse(raw, source=_source("src_fail_fast"))
    assert err.value.code is IngestionErrorCode.PARSE_FAILED
    assert len(vision.ocr_calls) < 4


@pytest.mark.asyncio
async def test_multiline_image_description_stays_in_blockquote_and_uses_nearest_context(
    tmp_path: Path,
) -> None:
    rgb = bytes([30, 120, 200] * (120 * 80))
    content = (
        b"BT /F1 11 Tf 1 0 0 1 72 730 Tm "
        b"(Top introductory overview text far above the chart.) Tj ET\n"
        b"q 120 0 0 80 72 490 cm /Im1 Do Q\n"
        b"BT /F1 11 Tf 1 0 0 1 72 475 Tm "
        b"(Bottom chart caption directly beneath the figure.) Tj ET\n"
    )
    raw = _build_pdf([{"content": content, "image": (120, 80, rgb)}])
    vision = _FakeVision(image_description="Chart summary\n# Fake Heading\n\nDetails")
    parser = LightweightPdfParser(vision_client=vision, image_store=LocalFileImageStore(tmp_path))

    parsed = await parser.parse(raw, source=_source("src_blockquote"))
    assert "> Image description: Chart summary\n> # Fake Heading\n>\n> Details" in parsed.text
    assert "\n# Fake Heading\n" not in parsed.text
    assert len(vision.describe_calls) == 1
    assert "Bottom chart caption" in str(vision.describe_calls[0]["context_hint"])


def test_bom_is_not_arabic_and_short_english_page_stays_digital() -> None:
    assert is_arabic_char("\ufeff") is False
    assert is_arabic_char("\u0870") is True

    class _BomPage:
        width = 612.0
        height = 792.0
        mediabox = (0.0, 0.0, 612.0, 792.0)
        cropbox = (0.0, 0.0, 612.0, 792.0)
        images: list[dict[str, object]] = []
        curves: list[object] = []
        lines: list[object] = []
        rects: list[object] = []

        def extract_text(self) -> str:
            return "\ufeffSummary"

    route = classify_page(_BomPage(), PdfClassifierThresholds())
    assert route is PageRoute.DIGITAL


@pytest.mark.asyncio
async def test_bullet_regex_and_wrapped_bullet_continuation() -> None:
    content = (
        b"BT /F1 11 Tf 1 0 0 1 72 720 Tm (-25% discount applies only to annual plans.) Tj ET\n"
        b"BT /F1 11 Tf 1 0 0 1 72 695 Tm (*Note: terms apply in all regions.) Tj ET\n"
        b"BT /F1 11 Tf 1 0 0 1 72 660 Tm (- First policy bullet starts here) Tj ET\n"
        b"BT /F1 11 Tf 1 0 0 1 82 646 Tm (and continues smoothly on the next line.) Tj ET\n"
        b"BT /F1 11 Tf 1 0 0 1 72 630 Tm (- Second policy bullet.) Tj ET\n"
    )
    raw = _build_pdf([{"content": content}])
    parsed = await LightweightPdfParser().parse(raw, source=_source("src_bullets"))

    assert "-25% discount applies only to annual plans." in parsed.text
    assert "*Note: terms apply in all regions." in parsed.text
    assert (
        "- First policy bullet starts here and continues smoothly on the next line." in parsed.text
    )
    assert "- Second policy bullet." in parsed.text


def test_multi_strip_scanned_page_routes_to_ocr_scanned() -> None:
    class _StripScannedPage:
        width = 612.0
        height = 792.0
        mediabox = (0.0, 0.0, 612.0, 792.0)
        cropbox = (0.0, 0.0, 612.0, 792.0)
        curves: list[object] = []
        lines: list[object] = []
        rects: list[object] = []
        images = [
            {"x0": 0.0, "x1": 612.0, "top": 40.0 + i * 175.0, "bottom": 40.0 + (i + 1) * 175.0}
            for i in range(4)
        ]

        def extract_text(self) -> str:
            # 50 non-whitespace chars: above min_digital_chars (40), below scan_max_chars (80).
            return "HeaderTitle1234567890RunningFooter1234567890Page01"

    route = classify_page(_StripScannedPage(), PdfClassifierThresholds())
    assert route is PageRoute.OCR_SCANNED


@pytest.mark.asyncio
async def test_full_page_background_image_on_digital_page_is_skipped(tmp_path: Path) -> None:
    bg_rgb = bytes([245, 245, 245] * (580 * 760))
    content = (
        b"BT /F1 11 Tf 1 0 0 1 72 720 Tm "
        b"(This digital PDF page has well over one hundred characters of searchable body text "
        b"overlaying a decorative full-page background template image.) Tj ET\n"
        b"q 580 0 0 760 16 16 cm /Im1 Do Q\n"
    )
    raw = _build_pdf([{"content": content, "image": (580, 760, bg_rgb)}])
    vision = _FakeVision()
    store = LocalFileImageStore(tmp_path)
    parsed = await LightweightPdfParser(vision_client=vision, image_store=store).parse(
        raw, source=_source("src_bg_skip")
    )

    assert parsed.page_routes == (PageRoute.DIGITAL,)
    assert parsed.images == ()
    assert vision.describe_calls == []


def test_gfm_cell_escaping_and_dehyphenation_guards() -> None:
    table = format_gfm_table([["Key", "Expr"], ["k1", r"a\|b"]])
    assert table == "| Key | Expr |\n| --- | --- |\n| k1 | a\\\\\\|b |"

    kept_hyphen = _join_wrapped_lines(
        [
            _Line(top=10.0, bottom=20.0, x0=72.0, text="10 -", size=11.0, is_bold=False),
            _Line(top=24.0, bottom=34.0, x0=72.0, text="x", size=11.0, is_bold=False),
        ]
    )
    assert kept_hyphen == "10 - x"

    dehyphenated = _join_wrapped_lines(
        [
            _Line(top=10.0, bottom=20.0, x0=72.0, text="inter-", size=11.0, is_bold=False),
            _Line(top=24.0, bottom=34.0, x0=72.0, text="national", size=11.0, is_bold=False),
        ]
    )
    assert dehyphenated == "international"

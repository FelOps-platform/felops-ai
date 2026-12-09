"""Unit tests for the lightweight CPU DOCX parser and XML layout extractor."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import pytest
from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt
from tests.support.docx_builder import (
    add_content_control_paragraph,
    add_external_hyperlink,
    doc_to_bytes,
    make_jpeg_bytes,
    make_png_bytes,
)

from felops.adapters.ingestion._docx_layout import LINKED_IMAGE_PLACEHOLDER, walk_docx_body
from felops.adapters.ingestion.docx_parser import DocxParserConfig, LightweightDocxParser
from felops.adapters.ingestion.image_store import LocalFileImageStore
from felops.domain.ingestion import (
    IngestionError,
    IngestionErrorCode,
    IngestionSource,
    SourceType,
)


def _source(source_id: str = "src-docx-1", workspace_id: str = "ws-1") -> IngestionSource:
    return IngestionSource(
        workspace_id=workspace_id,
        agent_id="agent-1",
        source_id=source_id,
        type=SourceType.DOCX,
        name="policy.docx",
        ref="https://files.example.com/policy.docx",
    )


def _cell_xml(text: str, *, span: int | None = None) -> str:
    tc_pr = f'<w:tcPr><w:gridSpan w:val="{span}"/></w:tcPr>' if span else ""
    return f"<w:tc>{tc_pr}<w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:tc>"


def _row_xml(cells: list[str], *, header: bool = False) -> str:
    tr_pr = "<w:trPr><w:tblHeader/></w:trPr>" if header else ""
    return "<w:tr>" + tr_pr + "".join(_cell_xml(cell) for cell in cells) + "</w:tr>"


def _append_body_xml(doc: Document, fragment: str) -> None:
    doc.element.body.append(parse_xml(fragment))


class _FakeVisionClient:
    def __init__(
        self,
        *,
        description: str = "Workflow diagram showing refund steps",
        ocr_text: str = "# Scanned Heading\n\nنص عربي مستخرج",
        fail_on_call: int | None = None,
    ) -> None:
        self.description = description
        self.ocr_text = ocr_text
        self.fail_on_call = fail_on_call
        self.describe_calls: list[dict[str, Any]] = []
        self.ocr_calls: list[dict[str, Any]] = []
        self._call_count = 0

    async def describe_image(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        context_hint: str | None = None,
    ) -> str:
        self._call_count += 1
        if self.fail_on_call is not None and self._call_count >= self.fail_on_call:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Simulated vision failure",
                retryable=True,
            )
        self.describe_calls.append(
            {"size": len(image_bytes), "mime_type": mime_type, "context_hint": context_hint}
        )
        return self.description

    async def ocr_page_to_markdown(
        self,
        page_image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        language_hint: str | None = None,
    ) -> str:
        self._call_count += 1
        if self.fail_on_call is not None and self._call_count >= self.fail_on_call:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Simulated OCR failure",
                retryable=True,
            )
        self.ocr_calls.append(
            {
                "size": len(page_image_bytes),
                "mime_type": mime_type,
                "language_hint": language_hint,
            }
        )
        return self.ocr_text


@pytest.mark.asyncio
async def test_parses_headings_lists_and_toc_skipped():
    doc = Document()
    doc.add_heading("Company Handbook", level=0)
    doc.add_paragraph("TOC entry", style="TOC 1") if "TOC 1" in doc.styles else None
    doc.add_heading("Refund Policy", level=1)
    doc.add_paragraph("Standard policy body paragraph.")
    doc.add_heading("Requirements", level=2)
    doc.add_paragraph("First bullet item", style="List Bullet")
    doc.add_paragraph("Second bullet item", style="List Bullet")
    doc.add_paragraph("First step", style="List Number")
    doc.add_paragraph("Second step", style="List Number")

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())

    assert parsed.page_count is None
    assert parsed.page_routes == ()
    assert "# Company Handbook" in parsed.text
    assert "# Refund Policy" in parsed.text
    assert "## Requirements" in parsed.text
    assert "- First bullet item" in parsed.text
    assert "- Second bullet item" in parsed.text
    assert "1. First step" in parsed.text
    assert "1. Second step" in parsed.text


@pytest.mark.asyncio
async def test_fallback_headings_only_when_no_styled_headings():
    doc = Document()
    body = doc.add_paragraph(
        "This is a regular long body paragraph with enough text to set modal size."
    )
    body.runs[0].font.size = Pt(11)
    big_heading = doc.add_paragraph("Section Overview")
    big_heading.runs[0].font.size = Pt(18)
    bold_sub = doc.add_paragraph("Important Note")
    bold_sub.runs[0].bold = True
    bold_sub.runs[0].font.size = Pt(11)
    sentence = doc.add_paragraph("This bold line ends with a period.")
    sentence.runs[0].bold = True
    sentence.runs[0].font.size = Pt(11)

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())

    assert "## Section Overview" in parsed.text
    assert "### Important Note" in parsed.text
    assert "### This bold line ends with a period." not in parsed.text


@pytest.mark.asyncio
async def test_outline_lvl_and_toc_style_handling():
    doc = Document()
    outline_p = parse_xml(
        f"<w:p {nsdecls('w')}>"
        '<w:pPr><w:outlineLvl w:val="1"/></w:pPr>'
        "<w:r><w:t>Outline Heading Two</w:t></w:r>"
        "</w:p>"
    )
    doc.element.body.append(outline_p)
    # Add a custom TOC style paragraph
    toc_style = doc.styles.add_style("TOC 1", 1)
    assert toc_style is not None
    doc.add_paragraph("Ignored Table of Contents Entry", style="TOC 1")
    doc.add_paragraph("Actual body text.")

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())

    assert "## Outline Heading Two" in parsed.text
    assert "Ignored Table of Contents Entry" not in parsed.text
    assert "Actual body text." in parsed.text


@pytest.mark.asyncio
async def test_tables_gfm_merged_cells_and_layout_table():
    doc = Document()
    # 1-column layout table -> emitted as paragraphs, not GFM table
    layout_tbl = doc.add_table(rows=2, cols=1)
    layout_tbl.cell(0, 0).text = "Banner Title"
    layout_tbl.cell(1, 0).text = "Banner Subtitle"

    # Multi-column table with vertical merge and pipe escaping
    tbl = doc.add_table(rows=3, cols=3)
    tbl.cell(0, 0).text = "Region"
    tbl.cell(0, 1).text = "Rule"
    tbl.cell(0, 2).text = "Fee"
    tbl.cell(1, 0).text = "EU"
    tbl.cell(1, 1).text = "Standard | Express"
    tbl.cell(1, 2).text = "Free"
    tbl.cell(2, 0).merge(tbl.cell(1, 0))
    tbl.cell(2, 1).text = "Returns"
    tbl.cell(2, 2).text = "5 EUR"

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())

    assert "Banner Title" in parsed.text
    assert "Banner Subtitle" in parsed.text
    assert "| Banner Title |" not in parsed.text
    assert "| Region | Rule | Fee |" in parsed.text
    assert "| EU | Standard \\| Express | Free |" in parsed.text
    assert "| EU | Returns | 5 EUR |" in parsed.text


@pytest.mark.asyncio
async def test_single_row_multicolumn_table_keeps_all_cell_text():
    doc = Document()
    doc.add_paragraph("Key/value banner below.")
    _append_body_xml(
        doc,
        f"<w:tbl {nsdecls('w')}>"
        + _row_xml(["Name", "Alice", "Role", "Engineer"])
        + "</w:tbl>",
    )

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())

    assert "Name | Alice | Role | Engineer" in parsed.text
    assert "| Name | Alice |" not in parsed.text


@pytest.mark.asyncio
async def test_sparse_table_with_one_non_empty_row_keeps_text():
    doc = Document()
    tbl = doc.add_table(rows=3, cols=2)
    tbl.cell(0, 0).text = "Status"
    tbl.cell(0, 1).text = "Active"

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())

    assert "Status | Active" in parsed.text


@pytest.mark.asyncio
async def test_sdt_wrapped_table_rows_are_unwrapped():
    doc = Document()
    _append_body_xml(
        doc,
        f"<w:tbl {nsdecls('w')}>"
        f"<w:sdt><w:sdtContent>{_row_xml(['Header A', 'Header B'])}</w:sdtContent></w:sdt>"
        f"{_row_xml(['Value A', 'Value B'])}"
        "</w:tbl>",
    )

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())

    assert "| Header A | Header B |" in parsed.text
    assert "| Value A | Value B |" in parsed.text


@pytest.mark.asyncio
async def test_nested_table_grid_span_and_multirow_header():
    nested_table = (
        "<w:tbl>"
        "<w:tr><w:tc><w:p><w:r><w:t>Inner1</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:p><w:r><w:t>Inner2</w:t></w:r></w:p></w:tc></w:tr>"
        "</w:tbl>"
    )
    nested_doc = Document()
    _append_body_xml(
        nested_doc,
        f"<w:tbl {nsdecls('w')}>"
        "<w:tr>"
        "<w:tc><w:p><w:r><w:t>Outer A</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:p><w:r><w:t>Outer B</w:t></w:r></w:p>"
        f"{nested_table}</w:tc>"
        "</w:tr>"
        f"{_row_xml(['Row2 A', 'Row2 B'])}"
        "</w:tbl>",
    )

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(nested_doc), source=_source())

    assert "Outer A" in parsed.text
    assert "Inner1 / Inner2" in parsed.text
    assert "Row2 A" in parsed.text

    span_doc = Document()
    _append_body_xml(
        span_doc,
        f"<w:tbl {nsdecls('w')}>"
        '<w:tr><w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr>'
        "<w:p><w:r><w:t>Merged</w:t></w:r></w:p></w:tc></w:tr>"
        f"{_row_xml(['A', 'B'])}"
        "</w:tbl>",
    )
    span_parsed = await parser.parse(doc_to_bytes(span_doc), source=_source())
    assert "| Merged | Merged |" in span_parsed.text
    assert "| A | B |" in span_parsed.text

    header_doc = Document()
    _append_body_xml(
        header_doc,
        f"<w:tbl {nsdecls('w')}>"
        f"{_row_xml(['A1', 'B1'], header=True)}"
        f"{_row_xml(['A2', 'B2'], header=True)}"
        f"{_row_xml(['C', 'D'])}"
        "</w:tbl>",
    )
    header_parsed = await parser.parse(doc_to_bytes(header_doc), source=_source())
    assert "| A1 A2 | B1 B2 |" in header_parsed.text
    assert "| C | D |" in header_parsed.text


@pytest.mark.asyncio
async def test_arabic_extracted_directly_without_vision_ocr():
    doc = Document()
    doc.add_heading("سياسة الضمان", level=1)
    doc.add_paragraph("يشمل الضمان جميع الأعطال المصنعية لمدة عامين.")
    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "الفئة"
    tbl.cell(0, 1).text = "المدة"
    tbl.cell(1, 0).text = "الإلكترونيات"
    tbl.cell(1, 1).text = "سنتان"

    vision = _FakeVisionClient()
    parser = LightweightDocxParser(vision_client=vision)
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())

    assert "# سياسة الضمان" in parsed.text
    assert "يشمل الضمان جميع الأعطال المصنعية لمدة عامين." in parsed.text
    assert "| الفئة | المدة |" in parsed.text
    assert "| الإلكترونيات | سنتان |" in parsed.text
    assert vision.ocr_calls == []
    assert vision.describe_calls == []


@pytest.mark.asyncio
async def test_sdt_alternate_content_tracked_changes_and_hyperlinks():
    doc = Document()
    add_content_control_paragraph(doc, "Wrapped Cover Title", style="Heading1")

    p = doc.add_paragraph()
    add_external_hyperlink(p, "Support Portal", "https://support.example.com")

    # Tracked insertion + deletion, and mc:AlternateContent (Choice kept, Fallback skipped)
    tracked_xml = parse_xml(
        f"<w:p {nsdecls('w')} "
        'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">'
        "<w:r><w:t>Keep </w:t></w:r>"
        "<w:ins><w:r><w:t>Inserted</w:t></w:r></w:ins>"
        "<w:del><w:r><w:delText>Deleted</w:delText></w:r></w:del>"
        "<mc:AlternateContent>"
        '<mc:Choice Requires="wps"><w:r><w:t> ChoiceText</w:t></w:r></mc:Choice>'
        "<mc:Fallback><w:r><w:t> FallbackDuplicate</w:t></w:r></mc:Fallback>"
        "</mc:AlternateContent>"
        "</w:p>"
    )
    doc.element.body.append(tracked_xml)

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())

    assert "# Wrapped Cover Title" in parsed.text
    assert "[Support Portal](https://support.example.com)" in parsed.text
    assert "Keep Inserted ChoiceText" in parsed.text
    assert "Deleted" not in parsed.text
    assert "FallbackDuplicate" not in parsed.text


@pytest.mark.asyncio
async def test_images_extracted_stored_deduped_and_described_inline(tmp_path: Path):
    doc = Document()
    doc.add_heading("Escalation Guide", level=1)
    doc.add_paragraph("Follow the diagram below carefully:")
    png_bytes = make_png_bytes(160, 100, label="Flow")
    doc.add_picture(io.BytesIO(png_bytes), width=Inches(2.0))
    doc.add_paragraph("Repeated logo below:")
    doc.add_picture(io.BytesIO(png_bytes), width=Inches(2.0))
    # Tiny decorative icon (< 64px) should be skipped
    tiny_bytes = make_png_bytes(24, 24)
    doc.add_picture(io.BytesIO(tiny_bytes), width=Inches(0.3))
    # JPEG should keep image/jpeg
    jpg_bytes = make_jpeg_bytes(140, 90)
    doc.add_picture(io.BytesIO(jpg_bytes), width=Inches(1.5))

    store = LocalFileImageStore(tmp_path)
    vision = _FakeVisionClient(description="Escalation flowchart")
    parser = LightweightDocxParser(vision_client=vision, image_store=store)
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())

    # 2 unique images (deduped PNG + JPEG); tiny image skipped
    assert len(parsed.images) == 2
    assert parsed.images[0].mime_type == "image/png"
    assert parsed.images[1].mime_type == "image/jpeg"
    assert len(vision.describe_calls) == 2
    assert "Escalation Guide" in (vision.describe_calls[0]["context_hint"] or "")
    assert "> Image description: Escalation flowchart" in parsed.text
    assert (tmp_path / "ws-1" / "src-docx-1" / "img1.png").is_file()
    assert (tmp_path / "ws-1" / "src-docx-1" / "img2.jpg").is_file()


@pytest.mark.asyncio
async def test_vision_unconfigured_inserts_placeholder_and_succeeds(tmp_path: Path):
    doc = Document()
    doc.add_paragraph("Document with sufficient text before an embedded image.")
    doc.add_picture(io.BytesIO(make_png_bytes(160, 100)), width=Inches(2.0))

    store = LocalFileImageStore(tmp_path)
    parser = LightweightDocxParser(vision_client=None, image_store=store)
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())

    assert "[Image omitted: vision model not configured]" in parsed.text
    assert len(parsed.images) == 1


@pytest.mark.asyncio
async def test_image_only_docx_uses_ocr_and_requires_vision(tmp_path: Path):
    doc = Document()
    doc.add_picture(io.BytesIO(make_png_bytes(200, 120)), width=Inches(3.0))
    raw = doc_to_bytes(doc)

    store = LocalFileImageStore(tmp_path)
    no_vision = LightweightDocxParser(vision_client=None, image_store=store)
    with pytest.raises(IngestionError) as exc_info:
        await no_vision.parse(raw, source=_source())
    assert exc_info.value.code is IngestionErrorCode.PARSE_FAILED

    vision = _FakeVisionClient(ocr_text="# OCR Title\n\nExtracted scan text")
    with_vision = LightweightDocxParser(vision_client=vision, image_store=store)
    parsed = await with_vision.parse(raw, source=_source())
    assert len(vision.ocr_calls) == 1
    assert "# OCR Title" in parsed.text
    assert "Extracted scan text" in parsed.text


@pytest.mark.asyncio
async def test_linked_external_image_never_fetched():
    doc = Document()
    doc.add_paragraph("Document with external linked image:")
    p = doc.add_paragraph()
    r_id = doc.part.relate_to(
        "http://169.254.169.254/latest/meta-data/",
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
        is_external=True,
    )
    drawing_xml = parse_xml(
        f"<w:drawing {nsdecls('w', 'wp', 'a', 'r')}>"
        "<wp:inline><a:graphic><a:graphicData>"
        f'<a:blip r:link="{r_id}"/>'
        "</a:graphicData></a:graphic></wp:inline>"
        "</w:drawing>"
    )
    p._p.append(drawing_xml)

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())
    assert LINKED_IMAGE_PLACEHOLDER in parsed.text
    assert parsed.images == ()


@pytest.mark.asyncio
async def test_mid_parse_vision_failure_leaves_no_orphaned_images(tmp_path: Path):
    doc = Document()
    doc.add_paragraph("Body text with enough characters to avoid image-only mode.")
    doc.add_picture(io.BytesIO(make_png_bytes(160, 100, color=(10, 20, 30))), width=Inches(2.0))
    doc.add_picture(io.BytesIO(make_png_bytes(160, 100, color=(40, 50, 60))), width=Inches(2.0))

    store = LocalFileImageStore(tmp_path)
    vision = _FakeVisionClient(fail_on_call=2)
    parser = LightweightDocxParser(vision_client=vision, image_store=store)

    with pytest.raises(IngestionError):
        await parser.parse(doc_to_bytes(doc), source=_source())

    assert not (tmp_path / "ws-1" / "src-docx-1").exists()


@pytest.mark.asyncio
async def test_invalid_inputs_and_zip_bomb_guards():
    parser = LightweightDocxParser()

    # Non-ZIP bytes
    with pytest.raises(IngestionError) as exc_info:
        await parser.parse(b"not a docx file", source=_source())
    assert exc_info.value.code is IngestionErrorCode.PARSE_FAILED

    # OLE legacy .doc / encrypted header
    ole = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 32
    with pytest.raises(IngestionError) as exc_info:
        await parser.parse(ole, source=_source())
    assert exc_info.value.code is IngestionErrorCode.PARSE_FAILED

    # Empty DOCX
    empty_doc = Document()
    with pytest.raises(IngestionError) as exc_info:
        await parser.parse(doc_to_bytes(empty_doc), source=_source())
    assert exc_info.value.code is IngestionErrorCode.EMPTY_CONTENT

    # Zip bomb: compression ratio exceeded
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", "<w:document/>")
        zf.writestr("word/bomb.txt", b"A" * 200_000)
    tight_parser = LightweightDocxParser(config=DocxParserConfig(max_compression_ratio=5.0))
    with pytest.raises(IngestionError) as exc_info:
        await tight_parser.parse(buf.getvalue(), source=_source())
    assert exc_info.value.code is IngestionErrorCode.VALIDATION_ERROR


@pytest.mark.asyncio
async def test_tracked_deleted_rows_and_cells_are_skipped():
    doc = Document()
    _append_body_xml(
        doc,
        f"<w:tbl {nsdecls('w')}>"
        f"{_row_xml(['Kept A', 'Kept B'])}"
        "<w:tr><w:trPr><w:del/></w:trPr>"
        "<w:tc><w:p><w:r><w:t>Deleted Row A</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:p><w:r><w:t>Deleted Row B</w:t></w:r></w:p></w:tc>"
        "</w:tr>"
        "</w:tbl>",
    )

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())
    assert "Kept A | Kept B" in parsed.text
    assert "Deleted Row" not in parsed.text

    cell_doc = Document()
    _append_body_xml(
        cell_doc,
        f"<w:tbl {nsdecls('w')}>"
        "<w:tr>"
        "<w:tc><w:p><w:r><w:t>Live Cell</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:tcPr><w:cellDel/></w:tcPr>"
        "<w:p><w:r><w:t>Deleted Cell</w:t></w:r></w:p></w:tc>"
        "</w:tr>"
        f"{_row_xml(['Second A', 'Second B'])}"
        "</w:tbl>",
    )
    cell_parsed = await parser.parse(doc_to_bytes(cell_doc), source=_source())
    assert "Live Cell" in cell_parsed.text
    assert "Second A" in cell_parsed.text
    assert "Deleted Cell" not in cell_parsed.text


@pytest.mark.asyncio
async def test_move_from_is_skipped_and_move_to_kept():
    doc = Document()
    _append_body_xml(
        doc,
        f"<w:p {nsdecls('w')}>"
        '<w:moveFromRangeStart w:id="1"/>'
        "<w:moveFrom><w:r><w:t>Moved Away</w:t></w:r></w:moveFrom>"
        '<w:moveToRangeEnd w:id="1"/>'
        "<w:moveTo><w:r><w:t>Moved Here</w:t></w:r></w:moveTo>"
        "</w:p>",
    )

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())
    assert "Moved Here" in parsed.text
    assert "Moved Away" not in parsed.text


@pytest.mark.asyncio
async def test_hidden_runs_and_vanish_paragraphs_are_skipped():
    doc = Document()
    _append_body_xml(
        doc,
        f"<w:p {nsdecls('w')}>"
        "<w:r><w:t>Visible</w:t></w:r>"
        "<w:r><w:rPr><w:vanish/></w:rPr><w:t>HiddenRun</w:t></w:r>"
        '<w:r><w:rPr><w:vanish w:val="0"/></w:rPr><w:t>KeptRun</w:t></w:r>'
        "<w:r><w:rPr><w:webHidden/></w:rPr><w:t>WebHiddenRun</w:t></w:r>"
        "</w:p>",
    )
    _append_body_xml(
        doc,
        f"<w:p {nsdecls('w')}><w:pPr><w:rPr><w:vanish/></w:rPr></w:pPr>"
        "<w:r><w:t>VanishedParagraph</w:t></w:r></w:p>",
    )
    _append_body_xml(
        doc,
        f"<w:p {nsdecls('w')}><w:pPr><w:rPr><w:vanish w:val=\"0\"/></w:rPr></w:pPr>"
        "<w:r><w:t>KeptParagraph</w:t></w:r></w:p>",
    )

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())
    assert "Visible" in parsed.text
    assert "KeptRun" in parsed.text
    assert "KeptParagraph" in parsed.text
    assert "HiddenRun" not in parsed.text
    assert "WebHiddenRun" not in parsed.text
    assert "VanishedParagraph" not in parsed.text


@pytest.mark.asyncio
async def test_sdt_in_table_cells_and_customxml_in_body():
    doc = Document()
    _append_body_xml(
        doc,
        f"<w:customXml {nsdecls('w')}>"
        "<w:p><w:r><w:t>Custom XML Body</w:t></w:r></w:p>"
        "</w:customXml>",
    )
    _append_body_xml(
        doc,
        f"<w:tbl {nsdecls('w')}>"
        "<w:tr>"
        "<w:tc><w:sdt><w:sdtContent><w:p><w:r><w:t>SDT Cell</w:t></w:r></w:p>"
        "</w:sdtContent></w:sdt></w:tc>"
        "<w:tc><w:p><w:r><w:t>Plain Cell</w:t></w:r></w:p></w:tc>"
        "</w:tr>"
        f"{_row_xml(['R2 A', 'R2 B'])}"
        "</w:tbl>",
    )

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())
    assert "Custom XML Body" in parsed.text
    assert "SDT Cell" in parsed.text
    assert "Plain Cell" in parsed.text


@pytest.mark.asyncio
async def test_textbox_content_extracted_once_without_mc_fallback_duplicate():
    doc = Document()
    _append_body_xml(
        doc,
        f"<w:p {nsdecls('w')} "
        'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">'
        "<w:r><w:t>Before box</w:t></w:r>"
        "<w:r><w:drawing>"
        "<mc:AlternateContent>"
        '<mc:Choice Requires="wps">'
        "<w:txbxContent><w:p><w:r><w:t>Box Text</w:t></w:r></w:p></w:txbxContent>"
        "</mc:Choice>"
        "<mc:Fallback>"
        "<w:txbxContent><w:p><w:r><w:t>Box Text</w:t></w:r></w:p></w:txbxContent>"
        "</mc:Fallback>"
        "</mc:AlternateContent>"
        "</w:drawing></w:r>"
        "</w:p>",
    )

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())
    assert "Before box" in parsed.text
    assert parsed.text.count("Box Text") == 1


@pytest.mark.asyncio
async def test_excessive_xml_nesting_fails_as_parse_error():
    doc = Document()
    nested = (
        "<w:customXml>" * 40
        + "<w:p><w:r><w:t>Too deep</w:t></w:r></w:p>"
        + "</w:customXml>" * 40
    )
    _append_body_xml(doc, f"<w:customXml {nsdecls('w')}>{nested}</w:customXml>")

    parser = LightweightDocxParser()
    with pytest.raises(IngestionError) as exc_info:
        await parser.parse(doc_to_bytes(doc), source=_source())
    assert exc_info.value.code is IngestionErrorCode.PARSE_FAILED


@pytest.mark.asyncio
async def test_localized_heading_style_id_matches_heading_level():
    doc = Document()
    doc.styles.element.append(
        parse_xml(
            f'<w:style {nsdecls("w")} w:type="paragraph" w:styleId="Heading1">'
            '<w:name w:val="Título 1"/>'
            '<w:pPr><w:outlineLvl w:val="0"/></w:pPr>'
            "</w:style>"
        )
    )
    _append_body_xml(
        doc,
        f"<w:p {nsdecls('w')}><w:pPr><w:pStyle w:val=\"Heading1\"/></w:pPr>"
        "<w:r><w:t>Título del documento</w:t></w:r></w:p>",
    )

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())
    assert "# Título del documento" in parsed.text


@pytest.mark.asyncio
async def test_toc_sdt_gallery_and_contents_style_are_skipped():
    doc = Document()
    doc.styles.element.append(
        parse_xml(
            f'<w:style {nsdecls("w")} w:type="paragraph" w:styleId="Contents1">'
            '<w:name w:val="Contents 1"/>'
            "</w:style>"
        )
    )
    _append_body_xml(
        doc,
        f"<w:sdt {nsdecls('w')}>"
        "<w:sdtPr><w:docPartObj>"
        '<w:docPartGallery w:val="Table of Contents"/>'
        "</w:docPartObj></w:sdtPr>"
        "<w:sdtContent><w:p><w:r><w:t>TOC Gallery Entry</w:t></w:r></w:p></w:sdtContent>"
        "</w:sdt>",
    )
    _append_body_xml(
        doc,
        f"<w:p {nsdecls('w')}><w:pPr><w:pStyle w:val=\"Contents1\"/></w:pPr>"
        "<w:r><w:t>Contents Style Entry</w:t></w:r></w:p>",
    )
    _append_body_xml(
        doc,
        f"<w:p {nsdecls('w')}><w:r><w:t>Real body text.</w:t></w:r></w:p>",
    )

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())
    assert "TOC Gallery Entry" not in parsed.text
    assert "Contents Style Entry" not in parsed.text
    assert "Real body text." in parsed.text


@pytest.mark.asyncio
async def test_style_inherited_numid_keeps_explicit_ilvl_and_four_space_nesting():
    doc = Document()
    _append_body_xml(
        doc,
        f"<w:p {nsdecls('w')}><w:pPr><w:pStyle w:val=\"ListNumber\"/></w:pPr>"
        "<w:r><w:t>Parent step</w:t></w:r></w:p>",
    )
    _append_body_xml(
        doc,
        f"<w:p {nsdecls('w')}><w:pPr><w:pStyle w:val=\"ListNumber\"/>"
        '<w:numPr><w:ilvl w:val="1"/></w:numPr></w:pPr>'
        "<w:r><w:t>Child step</w:t></w:r></w:p>",
    )

    result = walk_docx_body(doc)
    assert "1. Parent step" in result.blocks
    assert "    1. Child step" in result.blocks

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())
    assert "1. Parent step" in parsed.text
    assert "\n    1. Child step" in parsed.text


@pytest.mark.asyncio
async def test_numfmt_none_renders_as_normal_paragraph():
    doc = Document()
    numbering = doc.part.numbering_part.element
    numbering.append(
        parse_xml(
            f'<w:abstractNum {nsdecls("w")} w:abstractNumId="99">'
            '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="none"/>'
            '<w:lvlText w:val=""/></w:lvl>'
            "</w:abstractNum>"
        )
    )
    numbering.append(
        parse_xml(
            f'<w:num {nsdecls("w")} w:numId="99">'
            '<w:abstractNumId w:val="99"/>'
            "</w:num>"
        )
    )
    _append_body_xml(
        doc,
        f"<w:p {nsdecls('w')}><w:pPr><w:numPr>"
        '<w:ilvl w:val="0"/><w:numId w:val="99"/>'
        "</w:numPr></w:pPr>"
        "<w:r><w:t>Unnumbered paragraph</w:t></w:r></w:p>",
    )

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())
    assert "Unnumbered paragraph" in parsed.text
    assert "1. Unnumbered paragraph" not in parsed.text


@pytest.mark.asyncio
async def test_no_break_hyphen_and_soft_hyphen_cleanup():
    doc = Document()
    _append_body_xml(
        doc,
        f"<w:p {nsdecls('w')}>"
        "<w:r><w:t>Well</w:t></w:r>"
        "<w:r><w:noBreakHyphen/><w:t>known</w:t></w:r>"
        "</w:p>",
    )
    _append_body_xml(
        doc,
        f"<w:p {nsdecls('w')}><w:r><w:t>Soft\u00adhyphen</w:t></w:r></w:p>",
    )

    parser = LightweightDocxParser()
    parsed = await parser.parse(doc_to_bytes(doc), source=_source())
    assert "Well-known" in parsed.text
    assert "Softhyphen" in parsed.text
    assert "\u00ad" not in parsed.text


@pytest.mark.asyncio
async def test_paragraph_mark_deletion_preserves_live_runs_while_dropping_deleted_runs():
    doc = Document()
    _append_body_xml(
        doc,
        f"<w:p {nsdecls('w')}>"
        '<w:pPr><w:rPr><w:del w:id="1"/></w:rPr></w:pPr>'
        "<w:r><w:t>Surviving merged paragraph. </w:t></w:r>"
        '<w:del w:id="2"><w:r><w:delText>Removed clause.</w:delText></w:r></w:del>'
        "<w:r><w:t>Continued clause.</w:t></w:r>"
        "</w:p>",
    )

    parsed = await LightweightDocxParser().parse(doc_to_bytes(doc), source=_source())
    assert "Surviving merged paragraph. Continued clause." in parsed.text
    assert "Removed clause." not in parsed.text

"""Shared python-docx builder for DOCX unit tests and KB fixtures.

Regenerate the checked-in KB fixtures with:
    uv run python -m tests.support.docx_builder
"""

from __future__ import annotations

import io
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt
from PIL import Image, ImageDraw


def make_png_bytes(
    width: int = 160,
    height: int = 96,
    *,
    color: tuple[int, int, int] = (24, 92, 168),
    label: str | None = None,
) -> bytes:
    """Create a valid RGB PNG byte string."""
    img = Image.new("RGB", (width, height), color)
    if label:
        draw = ImageDraw.Draw(img)
        draw.rectangle((8, 8, width - 9, height - 9), outline=(255, 255, 255), width=2)
        draw.text((16, height // 2 - 6), label, fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_jpeg_bytes(width: int = 160, height: int = 96) -> bytes:
    """Create a valid RGB JPEG byte string."""
    img = Image.new("RGB", (width, height), (200, 90, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def doc_to_bytes(doc: Document) -> bytes:
    """Serialize a ``python-docx`` Document to bytes."""
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def add_external_hyperlink(paragraph: object, text: str, url: str) -> None:
    """Append an external ``w:hyperlink`` element to ``paragraph``."""
    part = paragraph.part  # type: ignore[attr-defined]
    r_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)  # type: ignore[attr-defined]


def add_content_control_paragraph(doc: Document, text: str, *, style: str | None = None) -> None:
    """Append a ``w:sdt`` content control wrapping a single paragraph."""
    style_xml = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    sdt = parse_xml(
        f"<w:sdt {nsdecls('w')}>"
        "<w:sdtContent>"
        f"<w:p>{style_xml}<w:r><w:t>{text}</w:t></w:r></w:p>"
        "</w:sdtContent>"
        "</w:sdt>"
    )
    doc.element.body.append(sdt)


def build_en_sample_policy_docx() -> bytes:
    """Build the English sample-policy DOCX fixture."""
    doc = Document()
    doc.add_heading("Returns and Refunds Policy", level=0)
    doc.add_paragraph("Customers may request a full refund within 30 days of delivery.")

    doc.add_heading("Eligibility Rules", level=1)
    doc.add_paragraph("Item must be unused and in original packaging.", style="List Bullet")
    doc.add_paragraph("Proof of purchase or order number is required.", style="List Bullet")

    doc.add_heading("Return Steps", level=2)
    doc.add_paragraph("Open your order history in the portal.", style="List Number")
    doc.add_paragraph("Select the item and print the prepaid label.", style="List Number")

    table = doc.add_table(rows=3, cols=3)
    headers = ["Region", "Processing Window", "Fee"]
    for idx, text in enumerate(headers):
        table.cell(0, idx).text = text
    rows = [
        ["Domestic", "3 business days", "Free"],
        ["International", "7 business days", "$15"],
    ]
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            table.cell(r_idx, c_idx).text = val
    # Merge Region vertically across row 1 and 2? No, keep distinct, or add a merged note row:
    doc.add_paragraph("See the workflow diagram below for escalation paths:")
    img_bytes = make_png_bytes(180, 100, label="Refund Flow")
    doc.add_picture(io.BytesIO(img_bytes), width=Inches(2.0))
    return doc_to_bytes(doc)


def build_ar_sample_policy_docx() -> bytes:
    """Build the Arabic sample-policy DOCX fixture."""
    doc = Document()
    h0 = doc.add_heading("سياسة الاسترجاع والاستبدال", level=1)
    h0.paragraph_format.bidi = True
    p1 = doc.add_paragraph("يمكن للعملاء طلب استرداد كامل المبلغ خلال 14 يوماً من تاريخ الاستلام.")
    p1.paragraph_format.bidi = True

    h1 = doc.add_heading("شروط الاسترجاع", level=2)
    h1.paragraph_format.bidi = True
    b1 = doc.add_paragraph("يجب أن يكون المنتج غير مستخدم وفي عبوته الأصلية.", style="List Bullet")
    b1.paragraph_format.bidi = True
    b2 = doc.add_paragraph("إرفاق فاتورة الشراء أو رقم الطلب.", style="List Bullet")
    b2.paragraph_format.bidi = True

    table = doc.add_table(rows=3, cols=2)
    table.cell(0, 0).text = "المنطقة"
    table.cell(0, 1).text = "مدة المعالجة"
    table.cell(1, 0).text = "داخل المدينة"
    table.cell(1, 1).text = "يومان عمل"
    table.cell(2, 0).text = "خارج المدينة"
    table.cell(2, 1).text = "5 أيام عمل"

    p_end = doc.add_paragraph("للمزيد من التفاصيل يرجى التواصل مع خدمة العملاء.")
    p_end.paragraph_format.bidi = True
    for p in doc.paragraphs:
        for r in p.runs:
            r.font.size = Pt(12)
    return doc_to_bytes(doc)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    en_path = root / "fixtures" / "kb" / "en" / "sample-policy.docx"
    ar_path = root / "fixtures" / "kb" / "ar" / "sample-policy.ar.docx"
    en_path.write_bytes(build_en_sample_policy_docx())
    ar_path.write_bytes(build_ar_sample_policy_docx())
    print(f"Wrote {en_path} ({en_path.stat().st_size} bytes)")
    print(f"Wrote {ar_path} ({ar_path.stat().st_size} bytes)")

"""Page classification, digital Markdown layout extraction, and text sanitization for PDFs."""

from __future__ import annotations

import logging
import re
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from felops.domain.ingestion import PageRoute

logger = logging.getLogger(__name__)

_CID_RE = re.compile(r"\(cid:\d+\)")
_BULLET_RE = re.compile(r"^(?:[•▪◦●‣⁃]\s*|[\-*]\s+)(.+)$")
_NUMBERED_RE = re.compile(r"^\d+[.)]\s+.+$")
_SENTENCE_END_RE = re.compile(r"[.?!:;,]$")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MAX_TABLE_FIND_EDGES = 2000

BBox = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class PageElement:
    """Positioned Markdown block emitted on a digital PDF page."""

    top: float
    x0: float
    markdown: str


@dataclass(frozen=True, slots=True)
class PdfClassifierThresholds:
    """Thresholds controlling per-page routing between digital extraction and Vision OCR."""

    min_digital_chars: int = 40
    arabic_char_ratio: float = 0.10
    arabic_min_chars: int = 15
    garbled_char_ratio: float = 0.15
    scan_image_area_ratio: float = 0.85
    scan_max_chars: int = 80


def is_arabic_char(char: str) -> bool:
    """Return True when ``char`` falls in an Arabic or Arabic Presentation Forms block."""
    cp = ord(char)
    return (
        0x0600 <= cp <= 0x06FF
        or 0x0750 <= cp <= 0x077F
        or 0x0870 <= cp <= 0x08FF
        or 0xFB50 <= cp <= 0xFDFF
        or 0xFE70 <= cp <= 0xFEFC
    )


def _page_box(page: Any) -> BBox:
    mb_raw = getattr(page, "mediabox", None) or getattr(page, "bbox", None)
    cb_raw = getattr(page, "cropbox", None) or mb_raw
    if mb_raw is not None and cb_raw is not None:
        mb = (float(mb_raw[0]), float(mb_raw[1]), float(mb_raw[2]), float(mb_raw[3]))
        cb = (float(cb_raw[0]), float(cb_raw[1]), float(cb_raw[2]), float(cb_raw[3]))
        x0 = max(mb[0], cb[0])
        top = max(mb[1], cb[1])
        x1 = min(mb[2], cb[2])
        bottom = min(mb[3], cb[3])
        if x1 > x0 and bottom > top:
            return (x0, top, x1, bottom)
        if mb[2] > mb[0] and mb[3] > mb[1]:
            return mb
    pw = float(page.width) if getattr(page, "width", 0) > 0 else 1.0
    ph = float(page.height) if getattr(page, "height", 0) > 0 else 1.0
    return (0.0, 0.0, pw, ph)


def classify_page(page: Any, thresholds: PdfClassifierThresholds) -> PageRoute:
    """Classify a pdfplumber page into EMPTY, DIGITAL, OCR_SCANNED, or OCR_ARABIC."""
    raw_text = page.extract_text() or ""
    cid_count = len(_CID_RE.findall(raw_text))
    stripped = _CID_RE.sub("", raw_text)
    garbled_in_clean = 0
    clean_chars: list[str] = []
    for ch in stripped:
        if ch.isspace():
            continue
        cp = ord(ch)
        if ch == "\ufffd" or 0xE000 <= cp <= 0xF8FF or cp < 0x20 or 0x7F <= cp <= 0x9F:
            garbled_in_clean += 1
        else:
            clean_chars.append(ch)

    total_tokens = len(clean_chars) + garbled_in_clean + cid_count
    garbled_ratio = (cid_count + garbled_in_clean) / total_tokens if total_tokens > 0 else 0.0

    arabic_count = sum(1 for ch in clean_chars if is_arabic_char(ch))
    arabic_alpha_count = sum(1 for ch in clean_chars if ch.isalpha() and is_arabic_char(ch))
    alpha_count = sum(1 for ch in clean_chars if ch.isalpha())
    arabic_ratio = arabic_alpha_count / alpha_count if alpha_count > 0 else 0.0

    bx0, btop, bx1, bbottom = _page_box(page)
    page_area = max((bx1 - bx0) * (bbottom - btop), 1.0)
    images = list(getattr(page, "images", None) or ())
    ratios: list[float] = []
    has_significant_image = False
    for img in images:
        if all(k in img for k in ("x0", "top", "x1", "bottom")):
            ix0 = max(bx0, float(img["x0"]))
            itop = max(btop, float(img["top"]))
            ix1 = min(bx1, float(img["x1"]))
            ibottom = min(bbottom, float(img["bottom"]))
            cw = max(0.0, ix1 - ix0)
            ch_h = max(0.0, ibottom - itop)
        else:
            cw = max(0.0, float(img["width"]))
            ch_h = max(0.0, float(img["height"]))
        ratio = (cw * ch_h) / page_area
        ratios.append(ratio)
        if (cw >= 64.0 and ch_h >= 64.0) or ratio >= 0.05:
            has_significant_image = True

    max_image_area_ratio = max(ratios, default=0.0)
    total_image_area_ratio = min(1.0, sum(ratios))
    has_drawings = (
        len(getattr(page, "curves", None) or ())
        + len(getattr(page, "lines", None) or ())
        + len(getattr(page, "rects", None) or ())
    ) > 20

    if arabic_count >= thresholds.arabic_min_chars or (
        arabic_alpha_count >= 3
        and alpha_count > 0
        and arabic_ratio >= thresholds.arabic_char_ratio
    ):
        return PageRoute.OCR_ARABIC
    if total_tokens > 0 and garbled_ratio >= thresholds.garbled_char_ratio:
        return PageRoute.OCR_SCANNED
    if len(clean_chars) < thresholds.min_digital_chars:
        if has_significant_image or has_drawings:
            return PageRoute.OCR_SCANNED
        if not clean_chars:
            return PageRoute.EMPTY
        return PageRoute.DIGITAL
    if (
        max(max_image_area_ratio, total_image_area_ratio) >= thresholds.scan_image_area_ratio
        and len(clean_chars) < thresholds.scan_max_chars
    ):
        return PageRoute.OCR_SCANNED
    return PageRoute.DIGITAL


def compute_body_font_size(pages: Sequence[Any], routes: Sequence[PageRoute]) -> float:
    """Compute modal body font size (0.5pt precision) across digital pages."""
    counts: Counter[float] = Counter()
    for page, route in zip(pages, routes, strict=True):
        if route is not PageRoute.DIGITAL:
            continue
        for ch in page.chars or ():
            text = ch.get("text", "")
            size = ch.get("size")
            if text and not str(text).isspace() and isinstance(size, (int, float)) and size > 0:
                rounded = round(float(size) * 2.0) / 2.0
                counts[rounded] += 1
    if not counts:
        return 11.0
    return float(counts.most_common(1)[0][0])


def _clean_cell(value: str | None) -> str:
    if value is None:
        return ""
    collapsed = " ".join(str(value).split())
    return re.sub(r"(\\*)\|", lambda m: m.group(1) * 2 + r"\|", collapsed)


def format_gfm_table(rows: Sequence[Sequence[str | None]]) -> str | None:
    """Format extracted table rows as a GitHub-Flavored Markdown pipe table."""
    cleaned_rows = [[_clean_cell(cell) for cell in row] for row in rows]
    non_empty_rows = [row for row in cleaned_rows if any(cell for cell in row)]
    if len(non_empty_rows) < 2:
        return None
    ncols = max(len(row) for row in non_empty_rows)
    if ncols < 2:
        return None

    header = non_empty_rows[0] + [""] * (ncols - len(non_empty_rows[0]))
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in range(ncols)) + " |",
    ]
    for row in non_empty_rows[1:]:
        padded = row + [""] * (ncols - len(row))
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def extract_tables_and_bboxes(page: Any) -> tuple[list[PageElement], list[BBox]]:
    """Extract bordered tables as GFM Markdown and return their bounding boxes."""
    raw_vectors = len(getattr(page, "lines", None) or ()) + len(getattr(page, "rects", None) or ())
    if raw_vectors > _MAX_TABLE_FIND_EDGES:
        logger.warning(
            "skipping table detection on vector-heavy page",
            extra={"vector_count": raw_vectors},
        )
        return [], []
    edge_count = len(getattr(page, "edges", None) or ())
    if edge_count > _MAX_TABLE_FIND_EDGES:
        logger.warning(
            "skipping table detection on edge-heavy page",
            extra={"edge_count": edge_count},
        )
        return [], []

    elements: list[PageElement] = []
    bboxes: list[BBox] = []
    for table in page.find_tables() or ():
        markdown = format_gfm_table(table.extract() or ())
        if markdown is None:
            continue
        x0, top, x1, bottom = (float(v) for v in table.bbox)
        bboxes.append((x0, top, x1, bottom))
        elements.append(PageElement(top=top, x0=x0, markdown=markdown))
    return elements, bboxes


def _word_in_any_bbox(word: dict[str, Any], bboxes: Sequence[BBox]) -> bool:
    cx = (float(word["x0"]) + float(word["x1"])) / 2.0
    cy = (float(word["top"]) + float(word["bottom"])) / 2.0
    return any(
        bx0 - 1.0 <= cx <= bx1 + 1.0 and btop - 1.0 <= cy <= bbottom + 1.0
        for bx0, btop, bx1, bbottom in bboxes
    )


def _is_bold_font(fontname: object) -> bool:
    name = str(fontname or "").lower()
    return any(token in name for token in ("bold", "black", "heavy", "demi", "semibold"))


@dataclass(frozen=True, slots=True)
class _Line:
    top: float
    bottom: float
    x0: float
    text: str
    size: float
    is_bold: bool


def _word_size(word: dict[str, Any], fallback: float) -> float:
    size = word.get("size")
    if isinstance(size, (int, float)) and float(size) > 0:
        return float(size)
    return fallback


def _group_words_into_lines(words: Sequence[dict[str, Any]], body_size: float) -> list[_Line]:
    if not words:
        return []
    ordered = sorted(words, key=lambda w: (float(w["top"]), float(w["x0"])))
    grouped: list[list[dict[str, Any]]] = []
    for word in ordered:
        w_top = float(word["top"])
        w_size = _word_size(word, body_size)
        if grouped:
            first_word = grouped[-1][0]
            first_size = _word_size(first_word, body_size)
            tol = max(2.0, min(first_size, w_size) * 0.4)
            if abs(w_top - float(first_word["top"])) <= tol:
                grouped[-1].append(word)
                continue
        grouped.append([word])

    lines: list[_Line] = []
    for line_words in grouped:
        line_words.sort(key=lambda w: float(w["x0"]))
        text = " ".join(str(w["text"]).strip() for w in line_words if str(w["text"]).strip())
        if not text:
            continue
        sizes = [
            float(w["size"])
            for w in line_words
            if isinstance(w.get("size"), (int, float)) and float(w["size"]) > 0
        ]
        size = statistics.median(sizes) if sizes else body_size
        is_bold = all(_is_bold_font(w.get("fontname")) for w in line_words)
        lines.append(
            _Line(
                top=min(float(w["top"]) for w in line_words),
                bottom=max(float(w["bottom"]) for w in line_words),
                x0=min(float(w["x0"]) for w in line_words),
                text=text,
                size=size,
                is_bold=is_bold,
            )
        )
    return lines


def _heading_prefix(line: _Line, body_size: float) -> str | None:
    if len(line.text) <= 160:
        if line.size >= body_size * 1.6:
            return "#"
        if line.size >= body_size * 1.3:
            return "##"
        if line.size >= body_size * 1.15:
            return "###"
    if (
        line.is_bold
        and len(line.text) <= 100
        and not _SENTENCE_END_RE.search(line.text)
        and not _BULLET_RE.match(line.text)
        and not _NUMBERED_RE.match(line.text)
    ):
        return "###"
    return None


def _join_wrapped_lines(lines: Sequence[_Line]) -> str:
    merged = ""
    for line in lines:
        part = line.text
        if not merged:
            merged = part
        elif (
            len(merged) >= 2
            and merged.endswith("-")
            and merged[-2].isalpha()
            and part
            and part[0].islower()
        ):
            merged = merged[:-1] + part
        else:
            merged = f"{merged} {part}"
    return merged


def extract_text_blocks(
    page: Any,
    *,
    body_size: float,
    exclude_bboxes: Sequence[BBox],
) -> list[PageElement]:
    """Extract headings, lists, and paragraphs outside table regions as Markdown blocks."""
    raw_words = page.extract_words(
        extra_attrs=["size", "fontname"],
        keep_blank_chars=False,
    ) or ()
    words = [w for w in raw_words if not _word_in_any_bbox(w, exclude_bboxes)]
    lines = _group_words_into_lines(words, body_size)
    if not lines:
        return []

    elements: list[PageElement] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        heading = _heading_prefix(line, body_size)
        if heading is not None:
            heading_lines = [line]
            while idx + 1 < len(lines):
                nxt = lines[idx + 1]
                if (
                    _heading_prefix(nxt, body_size) == heading
                    and (nxt.top - heading_lines[-1].bottom) <= max(6.0, heading_lines[-1].size)
                ):
                    heading_lines.append(nxt)
                    idx += 1
                else:
                    break
            elements.append(
                PageElement(
                    top=heading_lines[0].top,
                    x0=heading_lines[0].x0,
                    markdown=f"{heading} {_join_wrapped_lines(heading_lines)}",
                )
            )
            idx += 1
            continue

        bullet_match = _BULLET_RE.match(line.text)
        if bullet_match or _NUMBERED_RE.match(line.text):
            list_lines: list[str] = []
            start_top = line.top
            start_x0 = line.x0
            while idx < len(lines):
                cur = lines[idx]
                b_match = _BULLET_RE.match(cur.text)
                if b_match:
                    item_lines = [
                        _Line(
                            top=cur.top,
                            bottom=cur.bottom,
                            x0=cur.x0,
                            text=b_match.group(1).strip(),
                            size=cur.size,
                            is_bold=cur.is_bold,
                        )
                    ]
                    item_prefix = "- "
                elif _NUMBERED_RE.match(cur.text):
                    item_lines = [cur]
                    item_prefix = ""
                else:
                    break

                while idx + 1 < len(lines):
                    nxt = lines[idx + 1]
                    if (
                        _heading_prefix(nxt, body_size) is not None
                        or _BULLET_RE.match(nxt.text) is not None
                        or _NUMBERED_RE.match(nxt.text) is not None
                        or (nxt.top - item_lines[-1].bottom) > max(6.0, item_lines[-1].size * 0.9)
                    ):
                        break
                    item_lines.append(nxt)
                    idx += 1

                list_lines.append(f"{item_prefix}{_join_wrapped_lines(item_lines)}")
                last_line = item_lines[-1]
                if idx + 1 < len(lines) and (lines[idx + 1].top - last_line.bottom) > max(
                    8.0, last_line.size * 1.2
                ):
                    idx += 1
                    break
                idx += 1
            elements.append(
                PageElement(top=start_top, x0=start_x0, markdown="\n".join(list_lines))
            )
            continue

        para_lines = [line]
        while idx + 1 < len(lines):
            nxt = lines[idx + 1]
            if (
                _heading_prefix(nxt, body_size) is not None
                or _BULLET_RE.match(nxt.text) is not None
                or _NUMBERED_RE.match(nxt.text) is not None
                or (nxt.top - para_lines[-1].bottom) > max(6.0, para_lines[-1].size * 0.9)
            ):
                break
            para_lines.append(nxt)
            idx += 1
        elements.append(
            PageElement(
                top=para_lines[0].top,
                x0=para_lines[0].x0,
                markdown=_join_wrapped_lines(para_lines),
            )
        )
        idx += 1

    return elements


def sanitize_markdown(text: str) -> str:
    """Normalize line endings and strip disallowed PDF control characters."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n").replace(
        "\x0b", "\n"
    )
    kept_chars = []
    for ch in cleaned:
        cp = ord(ch)
        if ch == "\x00" or (cp < 0x20 and ch not in "\n\t") or cp == 0x7F or 0x80 <= cp <= 0x9F:
            continue
        kept_chars.append(ch)
    collapsed = "\n".join(line.rstrip() for line in "".join(kept_chars).split("\n"))
    return _MULTI_NEWLINE_RE.sub("\n\n", collapsed).strip()

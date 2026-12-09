"""XML walking, style/numbering resolution, and Markdown assembly for DOCX files."""

from __future__ import annotations

import re
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from felops.adapters.ingestion._markdown import clean_table_cell, format_gfm_table

_NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "v": "urn:schemas-microsoft-com:vml",
}

_W = f"{{{_NS['w']}}}"
_WP = f"{{{_NS['wp']}}}"
_A = f"{{{_NS['a']}}}"
_R = f"{{{_NS['r']}}}"
_M = f"{{{_NS['m']}}}"
_MC = f"{{{_NS['mc']}}}"
_V = f"{{{_NS['v']}}}"

_HEADING_NAME_RE = re.compile(r"^heading\s*([1-9]\d*)$", re.IGNORECASE)
_TOC_NAME_RE = re.compile(r"^toc(?:\s*(?:heading|\d+))?$", re.IGNORECASE)
_TOC_CONTENTS_RE = re.compile(r"^contents\s*\d*$", re.IGNORECASE)
_SENTENCE_END_RE = re.compile(r"[.?!:;,؟؛،]$")
_ALLOWED_LINK_SCHEMES = frozenset({"http", "https", "mailto"})
_FALSE_TOGGLE_VALUES = frozenset({"0", "false", "off"})
_MAX_WALK_DEPTH = 32

LINKED_IMAGE_PLACEHOLDER = "[Image omitted: linked image]"
UNSUPPORTED_IMAGE_PLACEHOLDER = "[Image omitted: unsupported vector format]"


@dataclass(frozen=True, slots=True)
class RawImageRef:
    """Reference to an embedded image discovered during the DOCX XML walk."""

    token: str
    rel_id: str
    part: Any
    context_hint: str | None
    extent_emu: tuple[int, int] | None


@dataclass(frozen=True, slots=True)
class _ParsedParagraph:
    text: str
    heading_level: int | None
    list_prefix: str | None
    font_size_pt: float | None
    all_bold: bool
    is_toc: bool = False
    is_styled_heading: bool = False


@dataclass
class DocxWalkResult:
    """Intermediate blocks and discovered image references from a DOCX body walk."""

    blocks: list[str] = field(default_factory=list)
    images: list[RawImageRef] = field(default_factory=list)
    body_text_chars: int = 0


def _w_attr(el: Any, local: str) -> str | None:
    return el.get(f"{_W}{local}")


def _is_toggle_on(el: Any) -> bool:
    """Return True for an OOXML on/off property element (absent val means on)."""
    if el is None:
        return False
    val = _w_attr(el, "val")
    return val is None or val.strip().lower() not in _FALSE_TOGGLE_VALUES


def _run_is_hidden_or_deleted(r_el: Any) -> bool:
    rpr = r_el.find(f"{_W}rPr")
    if rpr is None:
        return False
    if rpr.find(f"{_W}del") is not None or rpr.find(f"{_W}moveFrom") is not None:
        return True
    return _is_toggle_on(rpr.find(f"{_W}vanish")) or _is_toggle_on(rpr.find(f"{_W}webHidden"))


def _paragraph_is_hidden_or_deleted(p_el: Any) -> bool:
    ppr = p_el.find(f"{_W}pPr")
    if ppr is None:
        return False
    rpr = ppr.find(f"{_W}rPr")
    if rpr is None:
        return False
    if rpr.find(f"{_W}del") is not None or rpr.find(f"{_W}moveFrom") is not None:
        return True
    return _is_toggle_on(rpr.find(f"{_W}vanish")) or _is_toggle_on(rpr.find(f"{_W}webHidden"))


def _ensure_walk_depth(depth: int) -> None:
    if depth > _MAX_WALK_DEPTH:
        raise ValueError("DOCX XML exceeds maximum nesting depth")


def _local_name(el: Any) -> str:
    tag = el.tag
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


_TABLE_WRAPPER_TAGS = frozenset({f"{_W}sdt", f"{_W}sdtContent", f"{_W}customXml"})


def _iter_unwrapped_children(parent: Any, tag: str) -> list[Any]:
    """Collect direct ``tag`` children, descending through sdt/customXml wrappers."""
    found: list[Any] = []
    for child in parent:
        if child.tag == tag:
            found.append(child)
        elif child.tag in _TABLE_WRAPPER_TAGS:
            found.extend(_iter_unwrapped_children(child, tag))
    return found


def _iter_table_rows(tbl_el: Any) -> list[Any]:
    """Return live ``w:tr`` rows, unwrapping sdt/customXml wrappers."""
    return [
        tr
        for tr in _iter_unwrapped_children(tbl_el, f"{_W}tr")
        if tr.find(f"{_W}trPr/{_W}del") is None
    ]


def _iter_row_cells(tr_el: Any) -> list[Any]:
    """Return live ``w:tc`` cells, unwrapping sdt/customXml wrappers."""
    return [
        tc
        for tc in _iter_unwrapped_children(tr_el, f"{_W}tc")
        if tc.find(f"{_W}tcPr/{_W}cellDel") is None
    ]


def _build_style_map(document: Any) -> dict[str, dict[str, Any]]:
    """Build style_id -> metadata dict from ``styles.xml``."""
    styles: dict[str, dict[str, Any]] = {}
    try:
        root = document.styles.element
    except Exception:
        return styles
    if root is None:
        return styles
    for st in root.findall(f"{_W}style"):
        if _w_attr(st, "type") != "paragraph":
            continue
        style_id = _w_attr(st, "styleId")
        if not style_id:
            continue
        name_el = st.find(f"{_W}name")
        name = _w_attr(name_el, "val") if name_el is not None else None
        based_el = st.find(f"{_W}basedOn")
        based_on = _w_attr(based_el, "val") if based_el is not None else None

        ppr = st.find(f"{_W}pPr")
        outline_lvl: int | None = None
        num_id: str | None = None
        ilvl: int = 0
        if ppr is not None:
            ol = ppr.find(f"{_W}outlineLvl")
            if ol is not None:
                val = _w_attr(ol, "val")
                if val is not None and val.isdigit():
                    outline_lvl = int(val)
            npr = ppr.find(f"{_W}numPr")
            if npr is not None:
                nid_el = npr.find(f"{_W}numId")
                ilvl_el = npr.find(f"{_W}ilvl")
                if nid_el is not None:
                    num_id = _w_attr(nid_el, "val")
                if ilvl_el is not None:
                    iv = _w_attr(ilvl_el, "val")
                    if iv is not None and iv.isdigit():
                        ilvl = int(iv)

        rpr = st.find(f"{_W}rPr")
        sz_pt: float | None = None
        bold: bool | None = None
        if rpr is not None:
            sz_el = rpr.find(f"{_W}sz")
            if sz_el is not None:
                val = _w_attr(sz_el, "val")
                if val is not None and val.isdigit():
                    sz_pt = int(val) / 2.0
            b_el = rpr.find(f"{_W}b")
            if b_el is not None:
                bval = _w_attr(b_el, "val")
                bold = bval not in ("0", "false", "off")

        styles[style_id] = {
            "style_id": style_id,
            "name": name,
            "based_on": based_on,
            "outline_lvl": outline_lvl,
            "num_id": num_id,
            "ilvl": ilvl,
            "sz_pt": sz_pt,
            "bold": bold,
        }
    return styles


def _build_numbering_map(document: Any) -> dict[tuple[str, int], str]:
    """Map ``(numId, ilvl)`` -> ``numFmt`` from ``numbering.xml``."""
    result: dict[tuple[str, int], str] = {}
    try:
        num_part = document.part.numbering_part
    except Exception:
        return result
    if num_part is None:
        return result
    root = num_part.element
    abstract_fmts: dict[str, dict[int, str]] = {}
    for abs_el in root.findall(f"{_W}abstractNum"):
        abs_id = _w_attr(abs_el, "abstractNumId")
        if abs_id is None:
            continue
        lvl_map: dict[int, str] = {}
        for lvl_el in abs_el.findall(f"{_W}lvl"):
            ilvl_raw = _w_attr(lvl_el, "ilvl")
            if ilvl_raw is None or not ilvl_raw.isdigit():
                continue
            fmt_el = lvl_el.find(f"{_W}numFmt")
            fmt_val = _w_attr(fmt_el, "val") if fmt_el is not None else "decimal"
            lvl_map[int(ilvl_raw)] = fmt_val or "decimal"
        abstract_fmts[abs_id] = lvl_map

    for num_el in root.findall(f"{_W}num"):
        num_id = _w_attr(num_el, "numId")
        abs_ref = num_el.find(f"{_W}abstractNumId")
        abs_id = _w_attr(abs_ref, "val") if abs_ref is not None else None
        if num_id is None or abs_id is None:
            continue
        lvl_map = dict(abstract_fmts.get(abs_id, {}))
        for ovr in num_el.findall(f"{_W}lvlOverride"):
            ilvl_raw = _w_attr(ovr, "ilvl")
            lvl_el = ovr.find(f"{_W}lvl")
            if ilvl_raw is not None and ilvl_raw.isdigit() and lvl_el is not None:
                fmt_el = lvl_el.find(f"{_W}numFmt")
                if fmt_el is not None:
                    fmt_val = _w_attr(fmt_el, "val")
                    if fmt_val:
                        lvl_map[int(ilvl_raw)] = fmt_val
        for ilvl, fmt_val in lvl_map.items():
            result[(num_id, ilvl)] = fmt_val
    return result


def _resolve_style_chain(
    style_id: str | None, styles: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    chain: list[dict[str, Any]] = []
    seen: set[str] = set()
    cur = style_id
    while cur and cur not in seen and cur in styles:
        seen.add(cur)
        entry = styles[cur]
        chain.append(entry)
        cur = entry.get("based_on")
    return chain


def _heading_from_style(
    p_el: Any, styles: dict[str, dict[str, Any]]
) -> tuple[int | None, bool, bool]:
    """Return ``(heading_level, is_toc, is_styled_heading)`` from style/outlineLvl."""
    ppr = p_el.find(f"{_W}pPr")
    style_id: str | None = None
    direct_outline: int | None = None
    if ppr is not None:
        ps = ppr.find(f"{_W}pStyle")
        if ps is not None:
            style_id = _w_attr(ps, "val")
        ol = ppr.find(f"{_W}outlineLvl")
        if ol is not None:
            val = _w_attr(ol, "val")
            if val is not None and val.isdigit():
                direct_outline = int(val)

    chain = _resolve_style_chain(style_id, styles)
    for entry in chain:
        for candidate in (entry.get("style_id"), entry.get("name")):
            if not candidate:
                continue
            label = candidate.strip()
            if _TOC_NAME_RE.match(label) or _TOC_CONTENTS_RE.match(label):
                return None, True, False
            if label.lower() == "title":
                return 1, False, True
            m = _HEADING_NAME_RE.match(label)
            if m:
                return min(int(m.group(1)), 6), False, True

    if direct_outline is not None and 0 <= direct_outline <= 8:
        return min(direct_outline + 1, 6), False, True
    for entry in chain:
        ol = entry.get("outline_lvl")
        if ol is not None and 0 <= ol <= 8:
            return min(ol + 1, 6), False, True
    return None, False, False


def _list_prefix_from_p(
    p_el: Any,
    styles: dict[str, dict[str, Any]],
    numbering: dict[tuple[str, int], str],
) -> str | None:
    ppr = p_el.find(f"{_W}pPr")
    num_id: str | None = None
    ilvl: int = 0
    has_explicit_ilvl = False
    style_id: str | None = None
    if ppr is not None:
        ps = ppr.find(f"{_W}pStyle")
        if ps is not None:
            style_id = _w_attr(ps, "val")
        npr = ppr.find(f"{_W}numPr")
        if npr is not None:
            nid_el = npr.find(f"{_W}numId")
            ilvl_el = npr.find(f"{_W}ilvl")
            if nid_el is not None:
                num_id = _w_attr(nid_el, "val")
            if ilvl_el is not None:
                iv = _w_attr(ilvl_el, "val")
                if iv is not None and iv.isdigit():
                    ilvl = int(iv)
                    has_explicit_ilvl = True

    if num_id is None and style_id:
        for entry in _resolve_style_chain(style_id, styles):
            if entry.get("num_id") is not None:
                num_id = entry["num_id"]
                if not has_explicit_ilvl:
                    ilvl = entry.get("ilvl", 0)
                break

    if not num_id or num_id == "0":
        return None
    fmt = numbering.get(
        (num_id, ilvl),
        "bullet" if "bullet" in (style_id or "").lower() else "decimal",
    )
    if fmt == "none":
        return None
    indent = "    " * min(ilvl, 4)
    marker = "-" if fmt == "bullet" else "1."
    return f"{indent}{marker} "


def _extract_run_style(
    r_el: Any, style_chain: Sequence[dict[str, Any]]
) -> tuple[float | None, bool]:
    rpr = r_el.find(f"{_W}rPr")
    sz_pt: float | None = None
    bold: bool | None = None
    if rpr is not None:
        sz_el = rpr.find(f"{_W}sz")
        if sz_el is not None:
            val = _w_attr(sz_el, "val")
            if val is not None and val.isdigit():
                sz_pt = int(val) / 2.0
        b_el = rpr.find(f"{_W}b")
        if b_el is not None:
            bval = _w_attr(b_el, "val")
            bold = bval not in ("0", "false", "off")
    if sz_pt is None:
        for entry in style_chain:
            if entry.get("sz_pt") is not None:
                sz_pt = entry["sz_pt"]
                break
    if bold is None:
        for entry in style_chain:
            if entry.get("bold") is not None:
                bold = entry["bold"]
                break
    return sz_pt, bool(bold)


def _is_safe_hyperlink(url: str) -> bool:
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        return False
    return parsed.scheme.lower() in _ALLOWED_LINK_SCHEMES and bool(
        parsed.netloc or parsed.scheme == "mailto"
    )


class _DocxWalker:
    """Stateful walker turning a ``python-docx`` Document into blocks + image refs."""

    def __init__(self, document: Any) -> None:
        self._doc = document
        self._part = document.part
        self._styles = _build_style_map(document)
        self._numbering = _build_numbering_map(document)
        self._img_counter = 0
        self._images: list[RawImageRef] = []
        self._last_heading: str | None = None
        self._last_para: str | None = None

    def _context_hint(self, current_text: str | None = None) -> str | None:
        parts = [p for p in (self._last_heading, current_text or self._last_para) if p]
        if not parts:
            return None
        return " — ".join(parts)[:200]

    def _register_embedded_image(
        self,
        rel_id: str,
        extent_emu: tuple[int, int] | None,
        current_text: str | None,
    ) -> str:
        rel = self._part.rels.get(rel_id)
        if rel is not None and getattr(rel, "is_external", False):
            return LINKED_IMAGE_PLACEHOLDER
        self._img_counter += 1
        token = f"[[DOCX_IMG:{self._img_counter}]]"
        self._images.append(
            RawImageRef(
                token=token,
                rel_id=rel_id,
                part=self._part,
                context_hint=self._context_hint(current_text),
                extent_emu=extent_emu,
            )
        )
        return token

    def _extract_inline_nodes(
        self,
        node: Any,
        *,
        style_chain: Sequence[dict[str, Any]],
        out_text: list[str],
        out_txbx: list[Any],
        run_sizes: list[float],
        run_bolds: list[bool],
        context_text_parts: list[str],
        depth: int = 0,
    ) -> None:
        _ensure_walk_depth(depth)
        tag = node.tag
        if tag in (
            f"{_W}del",
            f"{_W}delText",
            f"{_W}moveFrom",
            f"{_W}moveFromRangeStart",
            f"{_W}moveFromRangeEnd",
            f"{_W}instrText",
            f"{_W}footnoteReference",
            f"{_W}endnoteReference",
        ):
            return
        if tag == f"{_MC}AlternateContent":
            choice = node.find(f"{_MC}Choice")
            if choice is not None:
                for child in choice:
                    self._extract_inline_nodes(
                        child,
                        style_chain=style_chain,
                        out_text=out_text,
                        out_txbx=out_txbx,
                        run_sizes=run_sizes,
                        run_bolds=run_bolds,
                        context_text_parts=context_text_parts,
                        depth=depth + 1,
                    )
            return
        if tag == f"{_W}txbxContent":
            out_txbx.append(node)
            return
        if tag == f"{_W}t" or tag == f"{_M}t":
            if node.text:
                out_text.append(node.text)
                context_text_parts.append(node.text)
            return
        if tag == f"{_W}tab":
            out_text.append(" ")
            return
        if tag == f"{_W}noBreakHyphen":
            out_text.append("-")
            return
        if tag in (f"{_W}br", f"{_W}cr"):
            out_text.append("\n")
            return
        if tag == f"{_W}hyperlink":
            rel_id = node.get(f"{_R}id")
            link_parts: list[str] = []
            for child in node:
                self._extract_inline_nodes(
                    child,
                    style_chain=style_chain,
                    out_text=link_parts,
                    out_txbx=out_txbx,
                    run_sizes=run_sizes,
                    run_bolds=run_bolds,
                    context_text_parts=context_text_parts,
                    depth=depth + 1,
                )
            link_text = "".join(link_parts).strip()
            if not link_text:
                return
            url: str | None = None
            if rel_id and rel_id in self._part.rels:
                rel = self._part.rels[rel_id]
                if getattr(rel, "is_external", False):
                    candidate = getattr(rel, "target_ref", None) or getattr(rel, "_target", None)
                    if isinstance(candidate, str) and _is_safe_hyperlink(candidate):
                        url = candidate.strip()
            if url:
                out_text.append(f"[{link_text}]({url})")
            else:
                out_text.append(link_text)
            return
        if tag == f"{_W}drawing":
            extent_el = node.find(f".//{_WP}extent")
            extent_emu: tuple[int, int] | None = None
            if extent_el is not None:
                cx = extent_el.get("cx")
                cy = extent_el.get("cy")
                if cx and cy and cx.isdigit() and cy.isdigit():
                    extent_emu = (int(cx), int(cy))
            blip = node.find(f".//{_A}blip")
            if blip is not None:
                embed_id = blip.get(f"{_R}embed")
                link_id = blip.get(f"{_R}link")
                ctx = "".join(context_text_parts).strip() or None
                if embed_id:
                    tok = self._register_embedded_image(embed_id, extent_emu, ctx)
                    out_text.append(f"\n\n{tok}\n\n")
                elif link_id:
                    out_text.append(f"\n\n{LINKED_IMAGE_PLACEHOLDER}\n\n")
            # Also descend into any text boxes embedded inside the drawing,
            # respecting mc:AlternateContent Choice-only and skipping deletions.
            self._collect_txbx_in_subtree(node, out_txbx, depth=depth + 1)
            return
        if tag == f"{_V}imagedata":
            rid = node.get(f"{_R}id")
            if rid:
                ctx = "".join(context_text_parts).strip() or None
                tok = self._register_embedded_image(rid, None, ctx)
                out_text.append(f"\n\n{tok}\n\n")
            return

        if tag == f"{_W}r":
            if _run_is_hidden_or_deleted(node):
                return
            has_text = any(
                el.tag in (f"{_W}t", f"{_M}t") and (el.text or "").strip()
                for el in node.iter()
            )
            if has_text:
                sz, bold = _extract_run_style(node, style_chain)
                if sz is not None:
                    run_sizes.append(sz)
                run_bolds.append(bold)

        for child in node:
            self._extract_inline_nodes(
                child,
                style_chain=style_chain,
                out_text=out_text,
                out_txbx=out_txbx,
                run_sizes=run_sizes,
                run_bolds=run_bolds,
                context_text_parts=context_text_parts,
                depth=depth + 1,
            )

    def _collect_txbx_in_subtree(
        self, node: Any, out_txbx: list[Any], *, depth: int = 0
    ) -> None:
        _ensure_walk_depth(depth)
        for child in node:
            tag = child.tag
            if tag in (
                f"{_W}del",
                f"{_W}delText",
                f"{_W}moveFrom",
                f"{_W}moveFromRangeStart",
                f"{_W}moveFromRangeEnd",
                f"{_MC}Fallback",
            ):
                continue
            if tag == f"{_MC}AlternateContent":
                choice = child.find(f"{_MC}Choice")
                if choice is not None:
                    self._collect_txbx_in_subtree(choice, out_txbx, depth=depth + 1)
                continue
            if tag == f"{_W}txbxContent":
                out_txbx.append(child)
                continue
            self._collect_txbx_in_subtree(child, out_txbx, depth=depth + 1)

    def _parse_paragraph(self, p_el: Any, *, depth: int = 0) -> tuple[_ParsedParagraph, list[Any]]:
        _ensure_walk_depth(depth)
        if _paragraph_is_hidden_or_deleted(p_el):
            return (
                _ParsedParagraph(
                    text="",
                    heading_level=None,
                    list_prefix=None,
                    font_size_pt=None,
                    all_bold=False,
                ),
                [],
            )
        ppr = p_el.find(f"{_W}pPr")
        style_id: str | None = None
        if ppr is not None:
            ps = ppr.find(f"{_W}pStyle")
            if ps is not None:
                style_id = _w_attr(ps, "val")
        style_chain = _resolve_style_chain(style_id, self._styles)
        heading_level, is_toc, is_styled_heading = _heading_from_style(p_el, self._styles)
        list_prefix = (
            None
            if heading_level is not None or is_toc
            else _list_prefix_from_p(p_el, self._styles, self._numbering)
        )

        out_text: list[str] = []
        out_txbx: list[Any] = []
        run_sizes: list[float] = []
        run_bolds: list[bool] = []
        ctx_parts: list[str] = []
        for child in p_el:
            if child.tag == f"{_W}pPr":
                continue
            self._extract_inline_nodes(
                child,
                style_chain=style_chain,
                out_text=out_text,
                out_txbx=out_txbx,
                run_sizes=run_sizes,
                run_bolds=run_bolds,
                context_text_parts=ctx_parts,
                depth=depth + 1,
            )

        raw_text = "".join(out_text).replace("\u00ad", "").strip()
        font_size = statistics.median(run_sizes) if run_sizes else None
        all_bold = bool(run_bolds) and all(run_bolds)
        parsed = _ParsedParagraph(
            text=raw_text,
            heading_level=heading_level,
            list_prefix=list_prefix,
            font_size_pt=font_size,
            all_bold=all_bold,
            is_toc=is_toc,
            is_styled_heading=is_styled_heading,
        )
        return parsed, out_txbx

    def _collect_cell_content(
        self,
        tc_el: Any,
        *,
        cell_images: list[str],
        depth: int = 0,
    ) -> tuple[str, list[_ParsedParagraph]]:
        """Extract cell text (joining paragraphs with '; ') and raw parsed paragraphs."""
        _ensure_walk_depth(depth)
        para_texts: list[str] = []
        parsed_paras: list[_ParsedParagraph] = []
        for child in tc_el:
            if child.tag == f"{_W}p":
                parsed, txbxs = self._parse_paragraph(child, depth=depth + 1)
                parsed_paras.append(parsed)
                cleaned_parts: list[str] = []
                for line in parsed.text.splitlines():
                    s = line.strip()
                    if s.startswith("[[DOCX_IMG:") and s.endswith("]]"):
                        cell_images.append(s)
                    elif s:
                        cleaned_parts.append(s)
                if cleaned_parts:
                    joined = " ".join(cleaned_parts)
                    if parsed.list_prefix:
                        joined = f"{parsed.list_prefix.strip()} {joined}"
                    para_texts.append(joined)
                for tb in txbxs:
                    for tb_p in tb.findall(f"{_W}p"):
                        tb_parsed, _ = self._parse_paragraph(tb_p, depth=depth + 1)
                        if tb_parsed.text:
                            para_texts.append(tb_parsed.text)
            elif child.tag == f"{_W}tbl":
                nested_rows = self._extract_table_grid(
                    child, cell_images=cell_images, depth=depth + 1
                )
                flat_rows = [
                    " / ".join(c for c in row if c)
                    for row in nested_rows
                    if any(row)
                ]
                if flat_rows:
                    para_texts.append("; ".join(flat_rows))
            elif child.tag == f"{_W}sdt":
                sdt_content = child.find(f"{_W}sdtContent")
                if sdt_content is not None:
                    nested_text, nested_paras = self._collect_cell_content(
                        sdt_content, cell_images=cell_images, depth=depth + 1
                    )
                    if nested_text:
                        para_texts.append(nested_text)
                    parsed_paras.extend(nested_paras)
            elif child.tag == f"{_W}customXml":
                nested_text, nested_paras = self._collect_cell_content(
                    child, cell_images=cell_images, depth=depth + 1
                )
                if nested_text:
                    para_texts.append(nested_text)
                parsed_paras.extend(nested_paras)
        return "; ".join(para_texts), parsed_paras

    def _extract_table_grid(
        self,
        tbl_el: Any,
        *,
        cell_images: list[str],
        depth: int = 0,
    ) -> list[list[str]]:
        """Extract a ``w:tbl`` into a 2D grid, repeating merged cell values."""
        _ensure_walk_depth(depth)
        grid: list[list[str]] = []
        for tr_el in _iter_table_rows(tbl_el):
            row: list[str] = []
            col_idx = 0
            for tc_el in _iter_row_cells(tr_el):
                tc_pr = tc_el.find(f"{_W}tcPr")
                grid_span = 1
                v_merge: str | None = None
                if tc_pr is not None:
                    gs = tc_pr.find(f"{_W}gridSpan")
                    if gs is not None:
                        gv = _w_attr(gs, "val")
                        if gv and gv.isdigit() and int(gv) > 1:
                            grid_span = int(gv)
                    vm = tc_pr.find(f"{_W}vMerge")
                    if vm is not None:
                        v_merge = _w_attr(vm, "val") or "continue"

                cell_text, _ = self._collect_cell_content(
                    tc_el, cell_images=cell_images, depth=depth + 1
                )
                if v_merge == "continue" and not cell_text and grid:
                    prev_row = grid[-1]
                    for offset in range(grid_span):
                        if col_idx + offset < len(prev_row):
                            row.append(prev_row[col_idx + offset])
                        else:
                            row.append("")
                else:
                    row.extend([cell_text] * grid_span)
                col_idx += grid_span
            if row:
                grid.append(row)
        return grid

    @staticmethod
    def _table_dims(tbl_el: Any) -> tuple[int, int]:
        tr_els = _iter_table_rows(tbl_el)
        max_cols = 0
        for tr_el in tr_els:
            cols = 0
            for tc_el in _iter_row_cells(tr_el):
                tc_pr = tc_el.find(f"{_W}tcPr")
                span = 1
                if tc_pr is not None:
                    gs = tc_pr.find(f"{_W}gridSpan")
                    if gs is not None:
                        gv = _w_attr(gs, "val")
                        if gv and gv.isdigit() and int(gv) > 1:
                            span = int(gv)
                cols += span
            max_cols = max(max_cols, cols)
        return len(tr_els), max_cols

    def _walk_table(
        self, tbl_el: Any, out_items: list[tuple[str, Any]], *, depth: int = 0
    ) -> None:
        _ensure_walk_depth(depth)
        nrows, max_cols = self._table_dims(tbl_el)
        if nrows == 0 or max_cols == 0:
            return
        if max_cols < 2 or (nrows == 1 and max_cols == 1):
            # Layout table (1 column or single cell): emit cell paragraphs as normal blocks.
            for tr_el in _iter_table_rows(tbl_el):
                for tc_el in _iter_row_cells(tr_el):
                    self._walk_container(tc_el, out_items, depth=depth + 1)
            return

        cell_images: list[str] = []
        rows = self._extract_table_grid(tbl_el, cell_images=cell_images, depth=depth + 1)
        if not rows:
            return

        # Reorder header row(s) if w:tblHeader is explicitly set on a non-first row.
        tr_els = _iter_table_rows(tbl_el)
        header_indices = [
            idx
            for idx, tr in enumerate(tr_els)
            if (tr.find(f"{_W}trPr") is not None and tr.find(f"{_W}trPr/{_W}tblHeader") is not None)
        ]
        if header_indices and header_indices[0] == 0 and len(header_indices) > 1:
            # Collapse multi-row header into first row for GFM.
            hdr_end = header_indices[-1] + 1
            merged_hdr = [
                " ".join(
                    rows[r][c] for r in range(hdr_end) if c < len(rows[r]) and rows[r][c]
                ).strip()
                for c in range(max_cols)
            ]
            rows = [merged_hdr, *rows[hdr_end:]]

        gfm = format_gfm_table(rows)
        if gfm:
            out_items.append(("block", gfm))
            self._last_para = gfm[:200]
        else:
            # format_gfm_table returns None for single-row/sparse tables; keep the text.
            lines = [
                " | ".join(cell for cell in cleaned if cell)
                for cleaned in ([clean_table_cell(cell) for cell in row] for row in rows)
                if any(cleaned)
            ]
            if lines:
                fallback_text = "\n".join(lines)
                out_items.append(("block", fallback_text))
                self._last_para = fallback_text[:200]
        for img_tok in cell_images:
            out_items.append(("block", img_tok))

    def _walk_container(
        self, container: Any, out_items: list[tuple[str, Any]], *, depth: int = 0
    ) -> None:
        _ensure_walk_depth(depth)
        for child in container:
            tag = child.tag
            if tag == f"{_W}sectPr":
                continue
            if tag == f"{_W}sdt":
                gallery = child.find(f"{_W}sdtPr/{_W}docPartObj/{_W}docPartGallery")
                if gallery is not None and "table of contents" in (
                    _w_attr(gallery, "val") or ""
                ).strip().lower():
                    continue
                sdt_content = child.find(f"{_W}sdtContent")
                if sdt_content is not None:
                    self._walk_container(sdt_content, out_items, depth=depth + 1)
                continue
            if tag in (f"{_W}customXml", f"{_W}sdtContent"):
                self._walk_container(child, out_items, depth=depth + 1)
                continue
            if tag == f"{_W}p":
                parsed, txbxs = self._parse_paragraph(child, depth=depth + 1)
                if not parsed.is_toc and parsed.text:
                    out_items.append(("para", parsed))
                    if parsed.is_styled_heading and parsed.heading_level is not None:
                        self._last_heading = parsed.text
                    else:
                        self._last_para = parsed.text
                for tb in txbxs:
                    self._walk_container(tb, out_items, depth=depth + 1)
                continue
            if tag == f"{_W}tbl":
                self._walk_table(child, out_items, depth=depth + 1)

    def walk(self) -> DocxWalkResult:
        body = self._doc.element.body
        raw_items: list[tuple[str, Any]] = []
        self._walk_container(body, raw_items)

        has_styled_headings = any(
            kind == "para" and val.is_styled_heading for kind, val in raw_items
        )
        body_size = 11.0
        if not has_styled_headings:
            sizes = [
                round(val.font_size_pt, 1)
                for kind, val in raw_items
                if kind == "para" and val.font_size_pt is not None and len(val.text) >= 20
            ]
            if sizes:
                body_size = Counter(sizes).most_common(1)[0][0]

        blocks: list[str] = []
        body_text_chars = 0
        for kind, val in raw_items:
            if kind == "block":
                blocks.append(val)
                if not val.startswith("[[DOCX_IMG:"):
                    body_text_chars += sum(1 for ch in val if not ch.isspace())
                continue

            para: _ParsedParagraph = val
            text = para.text
            # Count non-token non-whitespace chars toward body_text_chars.
            stripped_for_count = re.sub(r"\[\[DOCX_IMG:\d+\]\]", "", text)
            body_text_chars += sum(1 for ch in stripped_for_count if not ch.isspace())

            level = para.heading_level
            if (
                level is None
                and not has_styled_headings
                and para.list_prefix is None
                and "\n" not in text
                and len(text) <= 120
                and not _SENTENCE_END_RE.search(text)
                and not text.startswith("[[DOCX_IMG:")
            ):
                if para.font_size_pt is not None and para.font_size_pt >= body_size * 1.6:
                    level = 2
                elif para.font_size_pt is not None and para.font_size_pt >= body_size * 1.3:
                    level = 3
                elif para.all_bold:
                    level = 3

            if level is not None:
                blocks.append(f"{'#' * level} {text}")
            elif para.list_prefix is not None:
                blocks.append(f"{para.list_prefix}{text}")
            else:
                blocks.append(text)

        return DocxWalkResult(
            blocks=blocks,
            images=self._images,
            body_text_chars=body_text_chars,
        )


def walk_docx_body(document: Any) -> DocxWalkResult:
    """Walk a ``python-docx`` Document body into Markdown blocks and image refs."""
    return _DocxWalker(document).walk()

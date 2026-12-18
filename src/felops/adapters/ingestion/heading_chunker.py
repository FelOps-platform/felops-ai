"""Deterministic heading-aware, context-enriched Markdown text chunking adapter."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from felops.domain.ingestion import ChunkingConfig, IngestionSource, TextChunk

HEADING_CHUNKER_VERSION = "heading-v1"

_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_FENCE_CLOSE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*$")
_ATX_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*$")
_CLOSING_HASHES_RE = re.compile(r"(?:^|[ \t]+)#+[ \t]*$")
_IMAGE_LINE_RE = re.compile(r"^!\[[^\]\n]*\]\([^)\n]+\)[ \t]*$")
_GFM_DELIM_CELL_RE = re.compile(r":?-+:?")
_SENTENCE_END_RE = re.compile(r"[.!?؟؛]+[\"'”’»)\]]*(?=\s)")


@dataclass(frozen=True, slots=True)
class _LineSpan:
    start: int
    content_end: int
    next_start: int
    content: str


@dataclass(frozen=True, slots=True)
class _Section:
    headings: tuple[tuple[int, str], ...]
    lines: tuple[_LineSpan, ...]
    body_start: int
    body_end: int


@dataclass(frozen=True, slots=True)
class _Block:
    start: int
    end: int
    kind: str  # "code" | "table" | "image" | "text"
    lines: tuple[_LineSpan, ...]


def _scan_lines(text: str) -> list[_LineSpan]:
    """Scan *text* into line spans preserving exact character offsets."""
    lines: list[_LineSpan] = []
    pos = 0
    total = len(text)
    while pos < total:
        nl = text.find("\n", pos)
        cr = text.find("\r", pos)
        if cr != -1 and (nl == -1 or cr < nl):
            content_end = cr
            next_start = cr + 2 if (cr + 1 < total and text[cr + 1] == "\n") else cr + 1
        elif nl != -1:
            content_end = nl
            next_start = nl + 1
        else:
            content_end = total
            next_start = total
        lines.append(_LineSpan(pos, content_end, next_start, text[pos:content_end]))
        pos = next_start
    return lines


def _match_fence_open(line: str) -> tuple[str, int] | None:
    """Return ``(fence_char, length)`` if *line* opens a CommonMark fenced code block."""
    match = _FENCE_OPEN_RE.match(line)
    if match is None:
        return None
    fence_str, info = match.group(1), match.group(2)
    fence_char = fence_str[0]
    if fence_char == "`" and "`" in info:
        return None
    return fence_char, len(fence_str)


def _matches_fence_close(line: str, fence: tuple[str, int]) -> bool:
    """Return whether *line* closes the active CommonMark fenced code block."""
    match = _FENCE_CLOSE_RE.match(line)
    if match is None:
        return False
    closing = match.group(1)
    return closing[0] == fence[0] and len(closing) >= fence[1]


def _parse_atx_heading(line: str) -> tuple[int, str] | None:
    """Parse a CommonMark ATX heading line, returning ``(level, normalized_text)``."""
    match = _ATX_HEADING_RE.match(line)
    if match is None:
        return None
    level = len(match.group(1))
    raw_title = _CLOSING_HASHES_RE.sub("", match.group(2))
    normalized = " ".join(raw_title.split())
    if not normalized:
        return None
    return level, normalized


def _trim_blank_lines(lines: list[_LineSpan]) -> list[_LineSpan]:
    start = 0
    end = len(lines)
    while start < end and not lines[start].content.strip():
        start += 1
    while end > start and not lines[end - 1].content.strip():
        end -= 1
    return lines[start:end]


def _parse_sections(
    lines: list[_LineSpan],
) -> tuple[list[_Section], list[tuple[tuple[tuple[int, str], ...], int, int]]]:
    """Split lines into heading-scoped body sections plus all heading spans."""
    heading_stack: list[tuple[int, str]] = []
    current_headings: tuple[tuple[int, str], ...] = ()
    body_lines: list[_LineSpan] = []
    sections: list[_Section] = []
    heading_spans: list[tuple[tuple[tuple[int, str], ...], int, int]] = []
    active_fence: tuple[str, int] | None = None

    def flush_section() -> None:
        trimmed = _trim_blank_lines(body_lines)
        if trimmed:
            sections.append(
                _Section(
                    headings=current_headings,
                    lines=tuple(trimmed),
                    body_start=trimmed[0].start,
                    body_end=trimmed[-1].content_end,
                )
            )
        body_lines.clear()

    for line in lines:
        if active_fence is not None:
            body_lines.append(line)
            if _matches_fence_close(line.content, active_fence):
                active_fence = None
            continue

        opened = _match_fence_open(line.content)
        if opened is not None:
            active_fence = opened
            body_lines.append(line)
            continue

        parsed_heading = _parse_atx_heading(line.content)
        if parsed_heading is not None:
            flush_section()
            level, title = parsed_heading
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_headings = tuple(heading_stack)
            heading_spans.append((current_headings, line.start, line.content_end))
            continue

        body_lines.append(line)

    flush_section()
    return sections, heading_spans


def _is_gfm_delimiter_row(line: str) -> bool:
    """Return whether *line* is a valid GFM pipe table delimiter row."""
    stripped = line.strip()
    if "|" not in stripped:
        return False
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    if not stripped:
        return False
    cells = stripped.split("|")
    return all(_GFM_DELIM_CELL_RE.fullmatch(cell.strip()) for cell in cells)


def _is_table_start(lines: tuple[_LineSpan, ...], idx: int) -> bool:
    if idx + 1 >= len(lines):
        return False
    header = lines[idx].content
    if "|" not in header or header.lstrip().startswith(">"):
        return False
    return _is_gfm_delimiter_row(lines[idx + 1].content)


def _is_image_caption_start(lines: tuple[_LineSpan, ...], idx: int) -> bool:
    if idx + 1 >= len(lines):
        return False
    if _IMAGE_LINE_RE.match(lines[idx].content) is None:
        return False
    return lines[idx + 1].content.lstrip().startswith(">")


def _parse_blocks(lines: tuple[_LineSpan, ...]) -> list[_Block]:
    """Group trimmed section body lines into atomic Markdown blocks."""
    blocks: list[_Block] = []
    idx = 0
    total = len(lines)

    while idx < total:
        line = lines[idx]
        if not line.content.strip():
            idx += 1
            continue

        fence = _match_fence_open(line.content)
        if fence is not None:
            end_idx = idx + 1
            while end_idx < total:
                if _matches_fence_close(lines[end_idx].content, fence):
                    end_idx += 1
                    break
                end_idx += 1
            block_lines = lines[idx:end_idx]
            blocks.append(
                _Block(
                    start=block_lines[0].start,
                    end=block_lines[-1].content_end,
                    kind="code",
                    lines=block_lines,
                )
            )
            idx = end_idx
            continue

        if _is_table_start(lines, idx):
            end_idx = idx + 2
            while end_idx < total:
                candidate = lines[end_idx].content
                if not candidate.strip() or "|" not in candidate:
                    break
                if _match_fence_open(candidate) is not None:
                    break
                end_idx += 1
            block_lines = lines[idx:end_idx]
            blocks.append(
                _Block(
                    start=block_lines[0].start,
                    end=block_lines[-1].content_end,
                    kind="table",
                    lines=block_lines,
                )
            )
            idx = end_idx
            continue

        if _is_image_caption_start(lines, idx):
            end_idx = idx + 2
            while end_idx < total and lines[end_idx].content.lstrip().startswith(">"):
                end_idx += 1
            block_lines = lines[idx:end_idx]
            blocks.append(
                _Block(
                    start=block_lines[0].start,
                    end=block_lines[-1].content_end,
                    kind="image",
                    lines=block_lines,
                )
            )
            idx = end_idx
            continue

        end_idx = idx + 1
        while end_idx < total:
            candidate = lines[end_idx].content
            if not candidate.strip():
                break
            if (
                _match_fence_open(candidate) is not None
                or _is_table_start(lines, end_idx)
                or _is_image_caption_start(lines, end_idx)
            ):
                break
            end_idx += 1
        block_lines = lines[idx:end_idx]
        blocks.append(
            _Block(
                start=block_lines[0].start,
                end=block_lines[-1].content_end,
                kind="text",
                lines=block_lines,
            )
        )
        idx = end_idx

    return blocks


def _build_prefix(
    active_headings: tuple[tuple[int, str], ...],
    *,
    chunk_size: int,
    include_heading_context: bool,
) -> str:
    """Render ancestor-to-leaf Markdown headings within ``chunk_size // 2``."""
    if not include_heading_context or not active_headings:
        return ""
    max_prefix_chars = chunk_size // 2
    for start_idx in range(len(active_headings)):
        candidate = "\n".join(
            f"{'#' * lvl} {txt}" for lvl, txt in active_headings[start_idx:]
        )
        if len(candidate) + 2 <= max_prefix_chars:
            return candidate

    leaf_level, leaf_text = active_headings[-1]
    marker = f"{'#' * leaf_level} "
    available = max_prefix_chars - len(marker) - 2
    if available >= 4:
        trimmed = leaf_text[: available - 3].rstrip()
        if trimmed:
            return f"{marker}{trimmed}..."
    return ""


def _trim_end(text: str, pos: int, end: int) -> int:
    while end > pos and text[end - 1].isspace():
        end -= 1
    return end


def _find_split_end(
    text: str,
    pos: int,
    limit: int,
    span_end: int,
    min_end: int,
) -> int:
    """Choose the best split point in ``[min_end, limit]`` by structural hierarchy."""
    # 1. Double-newline (paragraph) break
    if limit + 1 < span_end and text[limit : limit + 2] == "\n\n":
        trimmed = _trim_end(text, pos, limit)
        if trimmed >= min_end:
            return trimmed
    para_idx = text.rfind("\n\n", min_end, limit)
    if para_idx != -1:
        trimmed = _trim_end(text, pos, para_idx)
        if trimmed >= min_end:
            return trimmed

    # 2. Single-newline (line) break
    if limit < span_end and text[limit] == "\n":
        trimmed = _trim_end(text, pos, limit)
        if trimmed >= min_end:
            return trimmed
    nl_idx = text.rfind("\n", min_end, limit)
    if nl_idx != -1:
        trimmed = _trim_end(text, pos, nl_idx)
        if trimmed >= min_end:
            return trimmed

    # 3. Sentence boundaries (English .!? and Arabic ؟؛ followed by whitespace)
    window_end = min(span_end, limit + 1)
    best_sentence_end: int | None = None
    for match in _SENTENCE_END_RE.finditer(text, pos, window_end):
        end_pos = match.end()
        if min_end <= end_pos <= limit:
            best_sentence_end = end_pos
    if best_sentence_end is not None:
        return best_sentence_end

    # 4. Whitespace / word boundary
    if limit < span_end and text[limit].isspace():
        trimmed = _trim_end(text, pos, limit)
        if trimmed >= min_end:
            return trimmed
    for idx in range(limit - 1, min_end - 1, -1):
        if text[idx].isspace():
            trimmed = _trim_end(text, pos, idx)
            if trimmed >= min_end:
                return trimmed

    # 5. Hard character bound fallback
    return limit


def _snap_overlap_start(
    text: str,
    raw_next: int,
    end: int,
    *,
    allow_raw_fallback: bool = True,
) -> int | None:
    """Snap overlap start forward to a line or whitespace boundary inside ``[raw_next, end)``."""
    if raw_next > 0 and text[raw_next - 1] == "\n" and not text[raw_next].isspace():
        return raw_next

    nl_idx = text.find("\n", raw_next, end)
    if nl_idx != -1:
        candidate = nl_idx + 1
        while candidate < end and text[candidate].isspace():
            candidate += 1
        if candidate < end:
            return candidate

    if raw_next > 0 and text[raw_next - 1].isspace() and not text[raw_next].isspace():
        return raw_next

    for idx in range(raw_next, end):
        if text[idx].isspace():
            candidate = idx + 1
            while candidate < end and text[candidate].isspace():
                candidate += 1
            if candidate < end:
                return candidate

    return raw_next if allow_raw_fallback else None


def _split_span(
    text: str,
    span_start: int,
    span_end: int,
    body_budget: int,
    effective_overlap: int,
) -> list[tuple[int, int, str]]:
    """Split ``text[span_start:span_end]`` into bounded, overlapping non-blank slices."""
    slices: list[tuple[int, int, str]] = []
    pos = span_start
    while pos < span_end:
        while pos < span_end and text[pos].isspace():
            pos += 1
        if pos >= span_end:
            break
        if span_end - pos <= body_budget:
            end = _trim_end(text, pos, span_end)
            if end > pos:
                slices.append((pos, end, text[pos:end]))
            break

        limit = pos + body_budget
        min_end = pos + effective_overlap + 1
        end = _find_split_end(text, pos, limit, span_end, min_end)
        slices.append((pos, end, text[pos:end]))
        if end >= span_end:
            break

        raw_next = max(pos + 1, end - effective_overlap) if effective_overlap > 0 else end
        if raw_next >= end:
            pos = end
        else:
            snapped = _snap_overlap_start(text, raw_next, end, allow_raw_fallback=True)
            pos = raw_next if snapped is None else snapped
    return slices


def _split_table(
    text: str,
    block: _Block,
    body_budget: int,
    effective_overlap: int,
) -> list[tuple[int, int, str]]:
    """Split an oversized GFM table on row boundaries with repeated 2-line headers."""
    if len(block.lines) <= 2:
        return _split_span(text, block.start, block.end, body_budget, effective_overlap)

    header, delim = block.lines[0], block.lines[1]
    rows = block.lines[2:]
    header_prefix = f"{header.content}\n{delim.content}"
    repeat_header = (
        len(header_prefix) <= body_budget // 2 and body_budget - len(header_prefix) - 1 >= 1
    )

    # First chunk includes the original header + delimiter + as many rows as fit.
    first_end_row = 0
    while first_end_row < len(rows):
        if rows[first_end_row].content_end - header.start > body_budget:
            break
        first_end_row += 1

    if first_end_row == 0 and not repeat_header:
        return _split_span(text, block.start, block.end, body_budget, effective_overlap)

    slices: list[tuple[int, int, str]] = []
    row_idx = first_end_row
    if first_end_row > 0:
        first_end = rows[first_end_row - 1].content_end
        slices.append((header.start, first_end, text[header.start : first_end]))

    while row_idx < len(rows):
        avail = body_budget - len(header_prefix) - 1 if repeat_header else body_budget
        batch_start = rows[row_idx].start
        last_fit = row_idx - 1
        while last_fit + 1 < len(rows) and rows[last_fit + 1].content_end - batch_start <= avail:
            last_fit += 1

        if last_fit >= row_idx:
            batch_end = rows[last_fit].content_end
            row_slice = text[batch_start:batch_end]
            body = f"{header_prefix}\n{row_slice}" if repeat_header else row_slice
            slices.append((batch_start, batch_end, body))
            row_idx = last_fit + 1
        else:
            row = rows[row_idx]
            if repeat_header:
                row_overlap = min(effective_overlap, max(0, avail // 2))
                row_slices = _split_span(
                    text, row.start, row.content_end, avail, row_overlap
                )
                slices.extend(
                    (sub_start, sub_end, f"{header_prefix}\n{sub_text}")
                    for sub_start, sub_end, sub_text in row_slices
                )
            else:
                slices.extend(
                    _split_span(text, row.start, row.content_end, body_budget, effective_overlap)
                )
            row_idx += 1

    return slices


def _compute_overlap_start(
    text: str,
    *,
    overlap_floor: int,
    prev_end: int,
    next_block: _Block,
    prev_block_kind: str,
    body_budget: int,
    effective_overlap: int,
) -> int:
    """Compute overlapped start for *next_block* or fall back to ``next_block.start``."""
    if (
        effective_overlap <= 0
        or prev_block_kind in {"code", "table", "image"}
        or next_block.kind in {"table", "code"}
    ):
        return next_block.start

    block_len = next_block.end - next_block.start
    if block_len <= body_budget:
        min_lookback = max(
            overlap_floor,
            prev_end - effective_overlap,
            next_block.end - body_budget,
        )
    else:
        if next_block.kind != "text":
            return next_block.start
        min_lookback = max(overlap_floor, prev_end - effective_overlap)

    if min_lookback >= prev_end:
        return next_block.start

    snapped = _snap_overlap_start(
        text, min_lookback, prev_end, allow_raw_fallback=False
    )
    if snapped is None:
        return next_block.start
    if block_len > body_budget or next_block.end - snapped <= body_budget:
        return snapped
    return next_block.start


def _pack_and_split_section(
    text: str,
    section: _Section,
    *,
    body_budget: int,
    effective_overlap: int,
) -> list[tuple[int, int, str]]:
    """Pack contiguous section blocks up to ``body_budget``, splitting oversized blocks."""
    blocks = _parse_blocks(section.lines)
    if not blocks:
        return []

    slices: list[tuple[int, int, str]] = []
    idx = 0
    total_blocks = len(blocks)
    chunk_start = blocks[0].start

    while idx < total_blocks:
        block = blocks[idx]
        if block.end - chunk_start <= body_budget:
            chunk_first_idx = idx
            chunk_end = block.end
            idx += 1
            while idx < total_blocks and blocks[idx].end - chunk_start <= body_budget:
                chunk_end = blocks[idx].end
                idx += 1
            slices.append((chunk_start, chunk_end, text[chunk_start:chunk_end]))
            if idx >= total_blocks:
                break

            first_trailing_text_idx = idx - 1
            while (
                first_trailing_text_idx > chunk_first_idx
                and blocks[first_trailing_text_idx - 1].kind == "text"
            ):
                first_trailing_text_idx -= 1
            has_structural_before_trailing_text = any(
                packed_block.kind in {"code", "table", "image"}
                and packed_block.end > chunk_start
                for packed_block in blocks[chunk_first_idx:first_trailing_text_idx]
            )
            overlap_floor = chunk_start + 1
            if has_structural_before_trailing_text:
                overlap_floor = max(
                    overlap_floor, blocks[first_trailing_text_idx].start
                )
            chunk_start = _compute_overlap_start(
                text,
                overlap_floor=overlap_floor,
                prev_end=chunk_end,
                next_block=blocks[idx],
                prev_block_kind=blocks[idx - 1].kind,
                body_budget=body_budget,
                effective_overlap=effective_overlap,
            )
            continue

        if block.kind == "table":
            slices.extend(_split_table(text, block, body_budget, effective_overlap))
        else:
            span_start = (
                chunk_start
                if (chunk_start < block.start and block.kind == "text")
                else block.start
            )
            slices.extend(_split_span(text, span_start, block.end, body_budget, effective_overlap))

        idx += 1
        if idx >= total_blocks:
            break
        last_start, last_end, _ = slices[-1]
        if block.kind != "table" and last_end == block.end:
            chunk_start = _compute_overlap_start(
                text,
                overlap_floor=last_start + 1,
                prev_end=last_end,
                next_block=blocks[idx],
                prev_block_kind=block.kind,
                body_budget=body_budget,
                effective_overlap=effective_overlap,
            )
        else:
            chunk_start = blocks[idx].start

    return slices


def _heading_only_chunks(
    text: str,
    heading_spans: list[tuple[tuple[tuple[int, str], ...], int, int]],
    *,
    chunk_size: int,
    chunk_overlap: int,
    include_heading_context: bool,
) -> list[tuple[tuple[tuple[int, str], ...], int, int, str]]:
    """Emit fallback chunks for valid non-blank documents containing only headings."""
    leaf_spans: list[tuple[tuple[tuple[int, str], ...], int, int]] = []
    for idx, (headings, span_start, span_end) in enumerate(heading_spans):
        if idx + 1 < len(heading_spans):
            next_headings = heading_spans[idx + 1][0]
            if len(next_headings) > len(headings) and next_headings[: len(headings)] == headings:
                continue
        leaf_spans.append((headings, span_start, span_end))

    emitted: list[tuple[tuple[tuple[int, str], ...], int, int, str]] = []
    effective_overlap = min(chunk_overlap, max(0, chunk_size // 2))
    for headings, span_start, span_end in leaf_spans:
        if include_heading_context:
            rendered = ""
            for start_idx in range(len(headings)):
                candidate = "\n".join(
                    f"{'#' * lvl} {txt}" for lvl, txt in headings[start_idx:]
                )
                if len(candidate) <= chunk_size:
                    rendered = candidate
                    break
            if rendered:
                emitted.append((headings, span_start, span_end, rendered))
                continue

        for sub_start, sub_end, sub_text in _split_span(
            text, span_start, span_end, chunk_size, effective_overlap
        ):
            emitted.append((headings, sub_start, sub_end, sub_text))

    return emitted


class HeadingAwareChunker:
    """Split normalized Markdown into heading-scoped, context-enriched chunks."""

    version: str = HEADING_CHUNKER_VERSION

    def __init__(
        self,
        config: ChunkingConfig = ChunkingConfig(),
        *,
        include_heading_context: bool = True,
    ) -> None:
        self.config = config
        self.include_heading_context = include_heading_context

    @property
    def index_identity(self) -> str:
        return (
            f"{HEADING_CHUNKER_VERSION}:size={self.config.chunk_size}:"
            f"overlap={self.config.chunk_overlap}:ctx={int(self.include_heading_context)}"
        )

    def chunk(
        self,
        text: str,
        *,
        source: IngestionSource,
        content_hash: str,
    ) -> list[TextChunk]:
        if not text or not text.strip():
            return []

        lines = _scan_lines(text)
        sections, heading_spans = _parse_sections(lines)

        raw_chunks: list[tuple[tuple[tuple[int, str], ...], int, int, str]] = []
        if sections:
            for section in sections:
                prefix = _build_prefix(
                    section.headings,
                    chunk_size=self.config.chunk_size,
                    include_heading_context=self.include_heading_context,
                )
                prefix_overhead = len(prefix) + 2 if prefix else 0
                body_budget = self.config.chunk_size - prefix_overhead
                effective_overlap = min(self.config.chunk_overlap, max(0, body_budget // 2))
                for char_start, char_end, body_slice in _pack_and_split_section(
                    text,
                    section,
                    body_budget=body_budget,
                    effective_overlap=effective_overlap,
                ):
                    if not body_slice.strip():
                        continue
                    chunk_text = f"{prefix}\n\n{body_slice}" if prefix else body_slice
                    raw_chunks.append((section.headings, char_start, char_end, chunk_text))
        elif heading_spans:
            raw_chunks = _heading_only_chunks(
                text,
                heading_spans,
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                include_heading_context=self.include_heading_context,
            )

        total = len(raw_chunks)
        result: list[TextChunk] = []
        for idx, (headings, char_start, char_end, chunk_text) in enumerate(raw_chunks):
            heading_path = tuple(title for _, title in headings)
            leaf_heading = heading_path[-1] if heading_path else None
            heading_path_key = json.dumps(
                list(heading_path),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            identity = (
                f"{source.workspace_id}|{source.agent_id}|{source.source_id}|"
                f"{content_hash}|{self.index_identity}|{idx}|{char_start}|{char_end}|"
                f"{heading_path_key}"
            )
            chunk_id = "chk_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
            result.append(
                TextChunk(
                    id=chunk_id,
                    text=chunk_text,
                    chunk_index=idx,
                    total_chunks=total,
                    char_start=char_start,
                    char_end=char_end,
                    heading=leaf_heading,
                    heading_path=heading_path,
                )
            )
        return result

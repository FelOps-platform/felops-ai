"""Format-neutral Markdown and async helpers shared by the PDF, DOCX, and URL parsers."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Sequence
from typing import TypeVar

OMITTED_IMAGE_NOTE = "[Image omitted: vision model not configured]"

_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_T = TypeVar("_T")


def clean_table_cell(value: str | None) -> str:
    """Collapse whitespace and escape pipes so a value fits in one GFM table cell."""
    if value is None:
        return ""
    collapsed = " ".join(str(value).split())
    return re.sub(r"(\\*)\|", lambda m: m.group(1) * 2 + r"\|", collapsed)


def format_gfm_table(rows: Sequence[Sequence[str | None]]) -> str | None:
    """Format extracted table rows as a GitHub-Flavored Markdown pipe table."""
    cleaned_rows = [[clean_table_cell(cell) for cell in row] for row in rows]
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


def sanitize_markdown(text: str) -> str:
    """Normalize line endings and strip disallowed control characters."""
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


def format_image_markdown(
    image_id: str,
    storage_key: str,
    description: str | None,
    *,
    note: str = OMITTED_IMAGE_NOTE,
) -> str:
    """Render an image link followed by its quoted description (or an omission note)."""
    if description is None:
        return f"![Image {image_id}]({storage_key})\n> {note}"
    full_text = f"Image description: {description.strip()}"
    quoted = "\n".join(f"> {line}" if line else ">" for line in full_text.splitlines())
    return f"![Image {image_id}]({storage_key})\n{quoted}"


async def gather_checked(coros: Sequence[Awaitable[_T]]) -> list[_T]:
    """Run coroutines concurrently, cancelling remaining tasks on first error or cancellation."""
    tasks = [asyncio.ensure_future(coro) for coro in coros]
    if not tasks:
        return []
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        first_exc: BaseException | None = None
        for task in done:
            if task.cancelled():
                first_exc = asyncio.CancelledError()
                break
            exc = task.exception()
            if exc is not None:
                first_exc = exc
                break
        if first_exc is not None:
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            raise first_exc
        return [task.result() for task in tasks]
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

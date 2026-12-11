"""Lightweight CPU web URL parser converting HTML to Markdown via trafilatura."""

from __future__ import annotations

import asyncio
import codecs
import copy
import re
import threading
from configparser import ConfigParser
from urllib.parse import urlsplit, urlunsplit

import charset_normalizer
import trafilatura
from lxml import etree
from trafilatura import settings as trafilatura_settings
from trafilatura import utils as trafilatura_utils

from felops.adapters.ingestion._markdown import sanitize_markdown
from felops.adapters.ingestion._url_config import UrlParserConfig
from felops.domain.ingestion import (
    IngestionError,
    IngestionErrorCode,
    IngestionSource,
    ParsedDocument,
)

__all__ = ["TrafilaturaUrlParser", "UrlParserConfig"]

_BINARY_MAGIC_PREFIXES = (
    b"\x1f\x8b",  # gzip
    b"\x28\xb5\x2f\xfd",  # zstd
    b"%PDF-",
    b"PK\x03\x04",  # zip / docx
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",  # jpeg
    b"GIF87a",
    b"GIF89a",
)
_META_CHARSET_RE = re.compile(
    rb"""<meta\b[^>]{0,512}?\bcharset\s*=\s*["']?\s*([A-Za-z0-9._-]+)""",
    re.IGNORECASE,
)
_META_CONTENT_CHARSET_RE = re.compile(
    rb"""<meta\b[^>]{0,512}?\bcontent\s*=\s*["'][^"']*?\bcharset\s*=\s*([A-Za-z0-9._-]+)""",
    re.IGNORECASE,
)
_XML_ENCODING_RE = re.compile(
    rb"""<\?xml\b[^>]{0,256}?\bencoding\s*=\s*["']([A-Za-z0-9._-]+)["']""",
    re.IGNORECASE,
)
_NON_ASCII_SPAN_RE = re.compile(rb"[^\x00-\x7f](?:.{0,64}[^\x00-\x7f])*", re.DOTALL)
_HEAD_SCAN_BYTES = 8192
_MAX_CHARSET_SAMPLE_BYTES = 65_536
_CONFIG_LOCK = threading.Lock()
_BASE_TRAFILATURA_CONFIG: ConfigParser | None = None


def _get_base_trafilatura_config() -> ConfigParser:
    global _BASE_TRAFILATURA_CONFIG
    if _BASE_TRAFILATURA_CONFIG is None:
        with _CONFIG_LOCK:
            if _BASE_TRAFILATURA_CONFIG is None:
                _BASE_TRAFILATURA_CONFIG = trafilatura_settings.use_config()
    return _BASE_TRAFILATURA_CONFIG


def _strip_url_secrets(ref: str) -> str:
    """Strip credentials, query parameters, and fragments before passing URLs to trafilatura."""
    parts = urlsplit(ref)
    if not parts.scheme or not parts.hostname:
        return ""
    host = parts.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _declared_charsets(head: bytes) -> list[str]:
    found: list[str] = []
    for pattern in (_META_CHARSET_RE, _META_CONTENT_CHARSET_RE, _XML_ENCODING_RE):
        for match in pattern.finditer(head):
            codec_name = match.group(1).decode("ascii", errors="ignore").strip()
            if codec_name and codec_name not in found:
                found.append(codec_name)
    return found


def _decode_html_bytes(raw: bytes) -> str:
    """Strictly decode HTML bytes without speculative decompression or U+FFFD replacement."""
    if raw.startswith(_BINARY_MAGIC_PREFIXES):
        raise IngestionError(
            IngestionErrorCode.PARSE_FAILED,
            "Input is not valid HTML",
            retryable=False,
        )

    for bom, encoding in (
        (codecs.BOM_UTF8, "utf-8-sig"),
        (codecs.BOM_UTF32_LE, "utf-32"),
        (codecs.BOM_UTF32_BE, "utf-32"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
    ):
        if raw.startswith(bom):
            try:
                decoded = raw.decode(encoding, errors="strict")
            except UnicodeDecodeError as exc:
                raise IngestionError(
                    IngestionErrorCode.PARSE_FAILED,
                    "Input is not valid HTML",
                    retryable=False,
                ) from exc
            if "<" not in decoded or ">" not in decoded:
                raise IngestionError(
                    IngestionErrorCode.PARSE_FAILED,
                    "Input is not valid HTML",
                    retryable=False,
                )
            return decoded

    for declared in _declared_charsets(raw[:_HEAD_SCAN_BYTES]):
        try:
            codecs.lookup(declared)
            decoded = raw.decode(declared, errors="strict")
        except (LookupError, UnicodeDecodeError):
            continue
        if "<" in decoded and ">" in decoded:
            return decoded

    try:
        decoded = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        decoded = ""
    else:
        if "<" not in decoded or ">" not in decoded:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Input is not valid HTML",
                retryable=False,
            )
        return decoded

    # Sample non-ASCII spans so long ASCII CSS/JS headers cannot drown out charset detection.
    sample_parts: list[bytes] = []
    sample_len = 0
    for span in _NON_ASCII_SPAN_RE.findall(raw):
        sample_parts.append(span)
        sample_len += len(span) + 1
        if sample_len >= _MAX_CHARSET_SAMPLE_BYTES:
            break
    sample = b" ".join(sample_parts) if sample_parts else raw
    matches = charset_normalizer.from_bytes(sample) or charset_normalizer.from_bytes(raw)
    for match in matches:
        encoding_name = match.encoding.lower()
        if encoding_name in {"ascii", "us-ascii"} or match.chaos > 0.25:
            continue
        try:
            candidate = raw.decode(match.encoding, errors="strict")
        except (LookupError, UnicodeDecodeError):
            continue
        if "\x00" not in candidate and "<" in candidate and ">" in candidate:
            return candidate

    raise IngestionError(
        IngestionErrorCode.PARSE_FAILED,
        "Input is not valid HTML",
        retryable=False,
    )


def _has_h1_heading(markdown_text: str) -> bool:
    fence_marker: str | None = None
    for line in markdown_text.splitlines():
        if line.startswith("\t"):
            continue
        stripped = line.lstrip(" ")
        leading_spaces = len(line) - len(stripped)
        if leading_spaces <= 3 and stripped.startswith(("```", "~~~")):
            marker = stripped[:3]
            if fence_marker is None:
                fence_marker = marker
            elif fence_marker == marker:
                fence_marker = None
            continue
        if fence_marker is not None or leading_spaces > 3:
            continue
        if stripped.startswith("# "):
            return True
    return False


def _first_non_empty_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _clean_title(raw_title: str | None) -> str:
    if not raw_title:
        return ""
    sanitized = sanitize_markdown(raw_title)
    return " ".join(sanitized.split())


class TrafilaturaUrlParser:
    """Convert fetched HTML bytes into clean Markdown without secondary network calls."""

    def __init__(self, config: UrlParserConfig = UrlParserConfig()) -> None:
        self._config = config

    def _build_trafilatura_config(self) -> ConfigParser:
        cfg = copy.deepcopy(_get_base_trafilatura_config())
        # Keep MIN_EXTRACTED_SIZE and MIN_OUTPUT_SIZE at 1 so valid short FAQ/policy pages
        # are extracted cleanly instead of falling back to raw baseline() DOM dumps.
        cfg.set("DEFAULT", "MIN_EXTRACTED_SIZE", "1")
        cfg.set("DEFAULT", "MIN_OUTPUT_SIZE", "1")
        return cfg

    def _parse_sync(self, raw: bytes, source: IngestionSource) -> ParsedDocument:
        if not raw or not raw.strip():
            raise IngestionError(
                IngestionErrorCode.EMPTY_CONTENT,
                "HTML document is empty",
                retryable=False,
            )

        html_text = _decode_html_bytes(raw)

        try:
            # Pass decoded str so trafilatura.utils.decode_file skips decompression.
            tree = trafilatura_utils.load_html(html_text)
        except (etree.Error, ValueError, TypeError, UnicodeError, RecursionError) as exc:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Input is not valid HTML",
                retryable=False,
            ) from exc

        if tree is None:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Input is not valid HTML",
                retryable=False,
            )

        for count, _ in enumerate(tree.iter(), start=1):
            if count > self._config.max_html_elements:
                raise IngestionError(
                    IngestionErrorCode.VALIDATION_ERROR,
                    "HTML document exceeds maximum DOM limit of "
                    f"{self._config.max_html_elements} elements",
                    retryable=False,
                )

        cfg = self._build_trafilatura_config()
        safe_url = (
            _strip_url_secrets(source.ref)
            if (self._config.include_links or self._config.include_images)
            else None
        )
        try:
            extracted = trafilatura.extract(
                tree,
                url=safe_url,
                output_format="markdown",
                include_formatting=True,
                include_tables=self._config.include_tables,
                include_links=self._config.include_links,
                include_images=self._config.include_images,
                include_comments=self._config.include_comments,
                favor_recall=self._config.favor_recall,
                favor_precision=self._config.favor_precision,
                with_metadata=False,
                deduplicate=False,
                config=cfg,
            )
        except (etree.Error, ValueError, TypeError, UnicodeError, RecursionError) as exc:
            raise IngestionError(
                IngestionErrorCode.PARSE_FAILED,
                "Unable to extract content from HTML document",
                retryable=False,
            ) from exc

        if extracted is None or not extracted.strip():
            raise IngestionError(
                IngestionErrorCode.EMPTY_CONTENT,
                "No extractable content found in web page",
                retryable=False,
            )

        assembled = extracted
        if self._config.prepend_title and not _has_h1_heading(assembled):
            try:
                metadata = trafilatura.extract_metadata(
                    tree,
                    default_url=None,
                    extensive=False,
                )
                title = _clean_title(getattr(metadata, "title", None))
            except (etree.Error, ValueError, TypeError, UnicodeError, RecursionError):
                title = ""
            if title:
                first_line = _first_non_empty_line(assembled)
                if first_line.lstrip("#").strip().casefold() != title.casefold():
                    assembled = f"# {title}\n\n{assembled}"

        cleaned = sanitize_markdown(assembled)
        if not cleaned:
            raise IngestionError(
                IngestionErrorCode.EMPTY_CONTENT,
                "No extractable content found in web page",
                retryable=False,
            )
        if len(cleaned) > self._config.max_extracted_chars:
            raise IngestionError(
                IngestionErrorCode.VALIDATION_ERROR,
                "Extracted text exceeds maximum size of "
                f"{self._config.max_extracted_chars} characters",
                retryable=False,
            )
        return ParsedDocument(
            text=cleaned,
            page_count=None,
            page_routes=(),
            images=(),
        )

    async def parse(self, raw: bytes, *, source: IngestionSource) -> ParsedDocument:
        """Parse fetched HTML bytes into clean Markdown off the event loop."""
        return await asyncio.to_thread(self._parse_sync, raw, source)

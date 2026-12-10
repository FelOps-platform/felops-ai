"""Lightweight CPU web URL parser converting HTML to Markdown via trafilatura."""

from __future__ import annotations

import asyncio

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

_MIN_CONFIG_FILE_SIZE = 20_000_000


def _has_h1_heading(markdown_text: str) -> bool:
    for line in markdown_text.splitlines():
        if line.lstrip().startswith("# "):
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

    def _build_trafilatura_config(self, raw_size: int) -> object:
        cfg = trafilatura_settings.use_config()
        # Allow any fetched byte payload up to the pipeline/fetcher cap while letting
        # short valid FAQ/policy pages pass trafilatura's length checks.
        cfg.set("DEFAULT", "MAX_FILE_SIZE", str(max(raw_size + 1024, _MIN_CONFIG_FILE_SIZE)))
        cfg.set("DEFAULT", "MIN_FILE_SIZE", "1")
        cfg.set("DEFAULT", "MIN_OUTPUT_SIZE", "1")
        return cfg

    def _parse_sync(self, raw: bytes, source: IngestionSource) -> ParsedDocument:
        if not raw or not raw.strip():
            raise IngestionError(
                IngestionErrorCode.EMPTY_CONTENT,
                "HTML document is empty",
                retryable=False,
            )

        try:
            tree = trafilatura_utils.load_html(raw)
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

        cfg = self._build_trafilatura_config(len(raw))
        try:
            extracted = trafilatura.extract(
                tree,
                url=source.ref,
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
                config=cfg,  # type: ignore[arg-type]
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
                    default_url=source.ref,
                    extensive=False,
                )
                title = _clean_title(getattr(metadata, "title", None))
            except (etree.Error, ValueError, TypeError, UnicodeError):
                title = ""
            if title:
                first_line = _first_non_empty_line(assembled)
                if first_line.casefold() != title.casefold():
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

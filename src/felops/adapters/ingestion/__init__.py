"""Adapters for source fetching, document parsing, image storage, and chunking."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from felops.adapters.ingestion.chunker import FixedSizeChunker
from felops.adapters.ingestion.fetcher import HttpSourceFetcher, HttpTextFetcher
from felops.adapters.ingestion.heading_chunker import (
    HEADING_CHUNKER_VERSION,
    HeadingAwareChunker,
)
from felops.adapters.ingestion.image_store import LocalFileImageStore

if TYPE_CHECKING:
    from felops.adapters.ingestion._docx_config import DocxParserConfig
    from felops.adapters.ingestion._pdf_config import PdfParserConfig
    from felops.adapters.ingestion._url_config import UrlParserConfig
    from felops.adapters.ingestion.docx_parser import LightweightDocxParser
    from felops.adapters.ingestion.pdf_parser import LightweightPdfParser
    from felops.adapters.ingestion.url_parser import TrafilaturaUrlParser

_LAZY_PDF_EXPORTS = frozenset({"LightweightPdfParser", "PdfParserConfig"})
_LAZY_DOCX_EXPORTS = frozenset({"DocxParserConfig", "LightweightDocxParser"})
_LAZY_URL_EXPORTS = frozenset({"TrafilaturaUrlParser", "UrlParserConfig"})

__all__ = [
    "DocxParserConfig",
    "FixedSizeChunker",
    "HEADING_CHUNKER_VERSION",
    "HeadingAwareChunker",
    "HttpSourceFetcher",
    "HttpTextFetcher",
    "LightweightDocxParser",
    "LightweightPdfParser",
    "LocalFileImageStore",
    "PdfParserConfig",
    "TrafilaturaUrlParser",
    "UrlParserConfig",
]


def __getattr__(name: str) -> Any:
    """Lazily load heavy PDF/DOCX/URL dependencies only when parser symbols are requested."""
    if name == "PdfParserConfig":
        from felops.adapters.ingestion._pdf_config import PdfParserConfig

        return PdfParserConfig
    if name == "DocxParserConfig":
        from felops.adapters.ingestion._docx_config import DocxParserConfig

        return DocxParserConfig
    if name == "UrlParserConfig":
        from felops.adapters.ingestion._url_config import UrlParserConfig

        return UrlParserConfig
    if name in _LAZY_PDF_EXPORTS:
        from felops.adapters.ingestion import pdf_parser

        return getattr(pdf_parser, name)
    if name in _LAZY_DOCX_EXPORTS:
        from felops.adapters.ingestion import docx_parser

        return getattr(docx_parser, name)
    if name in _LAZY_URL_EXPORTS:
        from felops.adapters.ingestion import url_parser

        return getattr(url_parser, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

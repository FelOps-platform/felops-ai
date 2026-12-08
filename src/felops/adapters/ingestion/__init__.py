"""Adapters for source fetching, document parsing, image storage, and chunking."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from felops.adapters.ingestion.chunker import FixedSizeChunker
from felops.adapters.ingestion.fetcher import HttpSourceFetcher, HttpTextFetcher
from felops.adapters.ingestion.image_store import LocalFileImageStore

if TYPE_CHECKING:
    from felops.adapters.ingestion._pdf_config import PdfParserConfig
    from felops.adapters.ingestion.pdf_parser import LightweightPdfParser

_LAZY_PDF_EXPORTS = frozenset({"LightweightPdfParser", "PdfParserConfig"})

__all__ = [
    "FixedSizeChunker",
    "HttpSourceFetcher",
    "HttpTextFetcher",
    "LightweightPdfParser",
    "LocalFileImageStore",
    "PdfParserConfig",
]


def __getattr__(name: str) -> Any:
    """Lazily load heavy PDF dependencies only when PDF parser symbols are requested."""
    if name == "PdfParserConfig":
        from felops.adapters.ingestion._pdf_config import PdfParserConfig

        return PdfParserConfig
    if name in _LAZY_PDF_EXPORTS:
        from felops.adapters.ingestion import pdf_parser

        return getattr(pdf_parser, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

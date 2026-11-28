"""Ingestion service implementations."""

from felops.services.ingestion.chunking import CHUNKER_VERSION, FixedSizeChunker
from felops.services.ingestion.fetcher import HttpTextFetcher
from felops.services.ingestion.pipeline import IngestionPipeline
from felops.services.ingestion.text import MAX_INGESTION_BYTES

__all__ = [
    "CHUNKER_VERSION",
    "FixedSizeChunker",
    "HttpTextFetcher",
    "IngestionPipeline",
    "MAX_INGESTION_BYTES",
]

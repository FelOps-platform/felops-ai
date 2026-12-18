"""Ingestion pipeline and text processing helpers."""

from felops.services.ingestion.fingerprint import (
    INGESTION_INDEX_VERSION,
    compute_index_fingerprint,
)
from felops.services.ingestion.pipeline import IngestionPipeline
from felops.services.ingestion.text import (
    MAX_INGESTION_BYTES,
    compute_content_hash,
    decode_utf8_strict,
    normalize_and_validate_text,
)

# The chunker version is an implementation identifier retained here for callers
# that need to record the current ingestion format.
CHUNKER_VERSION = "heading-v1"

__all__ = [
    "CHUNKER_VERSION",
    "INGESTION_INDEX_VERSION",
    "IngestionPipeline",
    "MAX_INGESTION_BYTES",
    "compute_content_hash",
    "compute_index_fingerprint",
    "decode_utf8_strict",
    "normalize_and_validate_text",
]

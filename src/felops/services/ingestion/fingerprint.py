"""Shared indexing fingerprint used for same-source dedupe (Task 3.11)."""

from __future__ import annotations

import hashlib

# Bump when the chunker or indexed vector representation changes.
INGESTION_INDEX_VERSION = "heading-v1"
DEFAULT_CHUNKER_IDENTITY = f"{INGESTION_INDEX_VERSION}:size=1000:overlap=100:ctx=1"


def resolve_chunker_identity(chunker: object) -> str:
    """Resolve a stable chunker identity via duck-typing without importing adapters."""
    if chunker is None:
        return DEFAULT_CHUNKER_IDENTITY
    identity = getattr(chunker, "index_identity", None)
    if callable(identity):
        identity = identity()
    if isinstance(identity, str) and identity.strip():
        return identity.strip()
    config = getattr(chunker, "config", None)
    chunk_size = getattr(config, "chunk_size", None)
    chunk_overlap = getattr(config, "chunk_overlap", None)
    if (
        isinstance(chunk_size, int)
        and not isinstance(chunk_size, bool)
        and isinstance(chunk_overlap, int)
        and not isinstance(chunk_overlap, bool)
    ):
        return f"{INGESTION_INDEX_VERSION}:size={chunk_size}:overlap={chunk_overlap}"
    return INGESTION_INDEX_VERSION


def compute_index_fingerprint(
    *,
    content_hash: str,
    model_id: str,
    chunker_identity: str = DEFAULT_CHUNKER_IDENTITY,
) -> str:
    """Return a stable fingerprint covering index version, chunker, content, and model."""
    if not isinstance(content_hash, str) or not content_hash.strip():
        raise ValueError("content_hash must not be blank")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must not be blank")
    if not isinstance(chunker_identity, str) or not chunker_identity.strip():
        raise ValueError("chunker_identity must not be blank")
    identity = f"{INGESTION_INDEX_VERSION}|{chunker_identity}|{content_hash}|{model_id}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()

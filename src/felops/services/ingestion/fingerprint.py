"""Shared indexing fingerprint used for same-source dedupe (Task 3.11)."""

from __future__ import annotations

import hashlib

# Bump when the chunker or indexed vector representation changes.
INGESTION_INDEX_VERSION = "fixed-v0"


def compute_index_fingerprint(*, content_hash: str, model_id: str) -> str:
    """Return a stable fingerprint covering content, index version, and embedding model."""
    if not isinstance(content_hash, str) or not content_hash.strip():
        raise ValueError("content_hash must not be blank")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must not be blank")
    identity = f"{INGESTION_INDEX_VERSION}|{content_hash}|{model_id}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()

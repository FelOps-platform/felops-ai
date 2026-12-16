"""Domain validation tests for the durable knowledge-source status model."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from felops.domain.ingestion import IngestionStatus, SourceType
from felops.domain.knowledge_source import KnowledgeSource


def _base(**overrides):
    values = {
        "source_id": "101",
        "workspace_id": "ws-1",
        "agent_id": "12",
        "type": SourceType.TEXT,
        "name": "faq",
        "status": IngestionStatus.PROCESSING,
    }
    values.update(overrides)
    return KnowledgeSource(**values)


def test_processing_source_defaults_and_validation() -> None:
    source = _base()
    assert source.status is IngestionStatus.PROCESSING
    assert source.chunks == 0
    assert source.error is None
    assert source.content_hash is None
    assert source.index_fingerprint is None
    assert source.job_id is None
    assert source.updated_at is not None

    with pytest.raises(ValidationError):
        _base(error="boom")
    for field in ("source_id", "workspace_id", "agent_id", "name"):
        with pytest.raises(ValidationError):
            _base(**{field: "   "})
    with pytest.raises(ValidationError):
        _base(job_id="   ")
    with pytest.raises(ValidationError):
        _base(chunks=-1)
    with pytest.raises(ValidationError):
        _base(content_hash="   ")
    with pytest.raises(ValidationError):
        _base(index_fingerprint="   ")


def test_ready_invariants_require_chunk_hash_fingerprint_and_no_error() -> None:
    ready = _base(
        status=IngestionStatus.READY,
        chunks=1,
        content_hash="hash",
        index_fingerprint="fingerprint",
    )
    assert ready.chunks == 1
    for overrides in (
        {"chunks": 0},
        {"content_hash": None},
        {"index_fingerprint": None},
        {"error": "boom"},
    ):
        values = {
            "status": IngestionStatus.READY,
            "chunks": 1,
            "content_hash": "hash",
            "index_fingerprint": "fingerprint",
        }
        values.update(overrides)
        with pytest.raises(ValidationError):
            _base(**values)


def test_failed_invariants_require_nonblank_error() -> None:
    failed = _base(status=IngestionStatus.FAILED, error="fetch_failed")
    assert failed.error == "fetch_failed"
    for error in (None, "", "   "):
        with pytest.raises(ValidationError):
            _base(status=IngestionStatus.FAILED, error=error)

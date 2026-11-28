"""Tests for ingestion text normalization and fixed-size chunking."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from felops.domain.ingestion import (
    ChunkingConfig,
    IngestionError,
    IngestionErrorCode,
    IngestionSource,
    SourceType,
)
from felops.services.ingestion.chunking import FixedSizeChunker
from felops.services.ingestion.text import (
    compute_content_hash,
    decode_utf8_strict,
    normalize_and_validate_text,
)


def test_strips_one_leading_bom_for_english_and_arabic() -> None:
    assert normalize_and_validate_text("\ufeffHello") == "Hello"
    assert normalize_and_validate_text("\ufeffمرحبا") == "مرحبا"
    assert normalize_and_validate_text("\ufeff\ufeffx") == "\ufeffx"


def test_decode_is_strict_and_enforces_byte_limit() -> None:
    with pytest.raises(IngestionError) as invalid:
        decode_utf8_strict(b"\xff")
    assert invalid.value.code is IngestionErrorCode.PARSE_FAILED
    with pytest.raises(IngestionError) as oversized:
        decode_utf8_strict(b"abc", max_bytes=2)
    assert oversized.value.code is IngestionErrorCode.VALIDATION_ERROR


@pytest.mark.parametrize("value", ["a\x00b", "a\x01b", "a\x7fb", "a\x80b", "a\x9fb"])
def test_rejects_nul_and_disallowed_controls(value: str) -> None:
    with pytest.raises(IngestionError) as error:
        normalize_and_validate_text(value)
    assert error.value.code is IngestionErrorCode.PARSE_FAILED


def test_normalizes_crlf_and_cr() -> None:
    assert normalize_and_validate_text("a\r\nb\rc\n") == "a\nb\nc\n"


def test_enforces_character_limit() -> None:
    with pytest.raises(IngestionError) as error:
        normalize_and_validate_text("abcd", max_chars=3)
    assert error.value.code is IngestionErrorCode.VALIDATION_ERROR


@pytest.mark.parametrize("value", ["", " \t\r\n"])
def test_rejects_empty_or_whitespace(value: str) -> None:
    with pytest.raises(IngestionError) as error:
        normalize_and_validate_text(value)
    assert error.value.code is IngestionErrorCode.EMPTY_CONTENT


def test_preserves_arabic_and_mixed_text_losslessly() -> None:
    value = "مَرْحَبًا، هذا نص عربي مع English 123 وى"
    assert normalize_and_validate_text(value) == value
    fixture = Path("fixtures/kb/ar/shipping-delivery.ar.txt").read_text(encoding="utf-8")
    normalized = normalize_and_validate_text(fixture)
    assert normalized == fixture
    assert "الشحن" in normalized
    assert compute_content_hash(value) == hashlib.sha256(value.encode()).hexdigest()


def source(
    workspace_id: str = "workspace",
    agent_id: str = "agent",
    source_id: str = "source",
) -> IngestionSource:
    return IngestionSource(
        workspace_id=workspace_id,
        agent_id=agent_id,
        source_id=source_id,
        type=SourceType.TEXT,
        name="test",
        ref="",
    )


@pytest.mark.parametrize(
    ("text", "size", "overlap", "expected"),
    [
        ("abc", 4, 1, [(0, 3)]),
        ("abcd", 4, 1, [(0, 4)]),
        ("abcde", 4, 1, [(0, 4), (3, 5)]),
        ("abcdefgh", 4, 0, [(0, 4), (4, 8)]),
        ("abcdefghij", 4, 2, [(0, 4), (2, 6), (4, 8), (6, 10)]),
    ],
)
def test_chunk_boundaries(
    text: str, size: int, overlap: int, expected: list[tuple[int, int]]
) -> None:
    chunks = FixedSizeChunker(ChunkingConfig(chunk_size=size, chunk_overlap=overlap)).chunk(
        text, source=source(), content_hash="hash"
    )
    assert [(chunk.char_start, chunk.char_end) for chunk in chunks] == expected
    assert all(text[chunk.char_start : chunk.char_end] == chunk.text for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.total_chunks == len(chunks) for chunk in chunks)


@pytest.mark.parametrize("text", ["", "   ", " \t\n "])
def test_chunker_omits_empty_or_whitespace_input(text: str) -> None:
    assert FixedSizeChunker(ChunkingConfig(chunk_size=4, chunk_overlap=0)).chunk(
        text, source=source(), content_hash="hash"
    ) == []


def test_chunker_skips_whitespace_only_intermediate_and_trailing_slices() -> None:
    chunker = FixedSizeChunker(ChunkingConfig(chunk_size=4, chunk_overlap=0))

    chunks = chunker.chunk("abcd    efgh  ", source=source(), content_hash="hash")

    assert [chunk.text for chunk in chunks] == ["abcd", "efgh"]
    assert [chunk.char_start for chunk in chunks] == [0, 8]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert all(chunk.total_chunks == 2 for chunk in chunks)


def test_chunk_ids_are_deterministic_and_isolated_by_source_scope() -> None:
    chunker = FixedSizeChunker(ChunkingConfig(chunk_size=4, chunk_overlap=1))
    base = chunker.chunk("abcdefgh", source=source(), content_hash="hash")
    again = chunker.chunk("abcdefgh", source=source(), content_hash="hash")
    assert [chunk.id for chunk in base] == [chunk.id for chunk in again]
    for other in (
        source(workspace_id="other-workspace"),
        source(agent_id="other-agent"),
        source(source_id="other-source"),
    ):
        other_chunks = chunker.chunk("abcdefgh", source=other, content_hash="hash")
        assert {chunk.id for chunk in base}.isdisjoint(chunk.id for chunk in other_chunks)


def test_chunk_ids_depend_on_content_hash_and_chunking_config() -> None:
    base = FixedSizeChunker(ChunkingConfig(chunk_size=4, chunk_overlap=1)).chunk(
        "abcdefgh", source=source(), content_hash="hash"
    )
    changed_hash = FixedSizeChunker(ChunkingConfig(chunk_size=4, chunk_overlap=1)).chunk(
        "abcdefgh", source=source(), content_hash="different-hash"
    )
    changed_config = FixedSizeChunker(ChunkingConfig(chunk_size=5, chunk_overlap=1)).chunk(
        "abcdefgh", source=source(), content_hash="hash"
    )

    assert {chunk.id for chunk in base}.isdisjoint(chunk.id for chunk in changed_hash)
    assert {chunk.id for chunk in base}.isdisjoint(chunk.id for chunk in changed_config)

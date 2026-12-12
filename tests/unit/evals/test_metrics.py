"""Offline metric-engine tests for the retrieval eval seed (Task 2.9)."""

from __future__ import annotations

import pytest

from evals.retrieval.dataset import load_eval_cases
from evals.retrieval.metrics import (
    ATOMIC_SLICES,
    ROLLUP_SLICES,
    aggregate_slices,
    compute_recall_at_k,
    compute_reciprocal_rank,
    match_section,
    score_query,
)
from evals.retrieval.schema import EvalQueryCase, QueryEvalResult, SectionSpan
from felops.adapters.ingestion.chunker import FixedSizeChunker
from felops.domain.ingestion import ChunkingConfig, IngestionSource, SourceType
from felops.domain.retrieval_types import RetrievedChunk

SLICE_META = {
    "en_on_en": ("en", "en"),
    "ar_on_en": ("en", "ar"),
    "ar_variants_on_en": ("en", "ar_variants"),
    "ar_on_ar": ("ar", "ar"),
    "en_on_ar": ("ar", "en"),
    "ar_variants_on_ar": ("ar", "ar_variants"),
}


def _chunk(
    chunk_id: str,
    *,
    source_id: str = "doc-a",
    content: str = "content",
    heading: str | None = None,
) -> RetrievedChunk:
    metadata = {"heading": heading} if heading is not None else {}
    return RetrievedChunk(
        chunk_id=chunk_id, source_id=source_id, content=content, metadata=metadata
    )


def _case(*, span: SectionSpan | None = None) -> EvalQueryCase:
    return EvalQueryCase(
        case_id="qa-001::en_on_en",
        qa_id="qa-001",
        slice_name="en_on_en",
        corpus="en",
        query_language="en",
        query_text="Question?",
        gold_doc_id="doc-a",
        gold_section_en="Alpha",
        gold_section_heading="Alpha",
        gold_section_index=0,
        gold_section_span=span
        or SectionSpan(heading="Alpha", heading_start=0, body_start=8, end=20),
    )


def _result(slice_name: str, index: int, *, hit: bool) -> QueryEvalResult:
    corpus, language = SLICE_META[slice_name]
    return QueryEvalResult(
        case_id=f"{slice_name}-{index}",
        qa_id=f"qa-{index}",
        slice_name=slice_name,
        corpus=corpus,
        query_language=language,
        query_text="Question?",
        gold_doc_id="doc-a",
        gold_section_heading="Alpha",
        doc_first_rank=1 if hit else None,
        section_first_rank=1 if hit else None,
        doc_recall_at_k={k: 1.0 if hit else 0.0 for k in (1, 3, 5)},
        section_recall_at_k={k: 1.0 if hit else 0.0 for k in (1, 3, 5)},
        doc_reciprocal_rank=1.0 if hit else 0.0,
        section_reciprocal_rank=1.0 if hit else 0.0,
        hits=[],
    )


def test_recall_at_k_math() -> None:
    flags = [False, True, False, True]

    assert compute_recall_at_k(flags, 1) == 0.0
    assert compute_recall_at_k(flags, 2) == 1.0
    assert compute_recall_at_k(flags, 4) == 1.0
    assert compute_recall_at_k(flags, 0) == 0.0
    assert compute_recall_at_k([], 3) == 0.0


def test_reciprocal_rank_math() -> None:
    assert compute_reciprocal_rank([False, False, True], 3) == (3, pytest.approx(1 / 3))
    assert compute_reciprocal_rank([True, True], 2) == (1, 1.0)
    assert compute_reciprocal_rank([False, False], 2) == (None, 0.0)
    assert compute_reciprocal_rank([], 5) == (None, 0.0)
    assert compute_reciprocal_rank([False, True], 0) == (None, 0.0)


def test_score_query_handles_ties_and_duplicates() -> None:
    chunks = [
        _chunk("c1", source_id="other", heading="Alpha"),
        _chunk("c2", source_id="doc-a", heading="Other"),
        _chunk("c3", source_id="doc-a", heading="Alpha"),
        _chunk("c4", source_id="doc-a", heading="alpha"),
    ]

    result = score_query(_case(), chunks, doc_text="", ks=(1, 3))

    assert result.doc_recall_at_k == {1: 0.0, 3: 1.0}
    assert result.section_recall_at_k == {1: 0.0, 3: 1.0}
    assert result.doc_first_rank == 2
    assert result.doc_reciprocal_rank == 0.5
    assert result.section_first_rank == 3
    assert result.section_reciprocal_rank == pytest.approx(1 / 3)
    assert [hit.rank for hit in result.hits] == [1, 2, 3, 4]
    assert [hit.doc_hit for hit in result.hits] == [False, True, True, True]
    assert [hit.section_hit for hit in result.hits] == [False, False, True, True]
    assert result.hits[0].chunk_id == "c1"
    assert result.hits[1].chunk_id == "c2"


def test_score_query_with_no_hits() -> None:
    result = score_query(_case(), [], doc_text="", ks=(1, 3, 5))

    assert result.doc_first_rank is None
    assert result.section_first_rank is None
    assert result.doc_reciprocal_rank == 0.0
    assert result.section_reciprocal_rank == 0.0
    assert result.doc_recall_at_k == {1: 0.0, 3: 0.0, 5: 0.0}
    assert result.section_recall_at_k == {1: 0.0, 3: 0.0, 5: 0.0}
    assert result.hits == []


def test_score_query_supports_custom_ks() -> None:
    chunks = [
        _chunk("c1", source_id="other", heading="Alpha"),
        _chunk("c2", source_id="doc-a", heading="Other"),
        _chunk("c3", source_id="doc-a", heading="Alpha"),
    ]

    result = score_query(_case(), chunks, doc_text="", ks=(2, 4))

    assert set(result.doc_recall_at_k) == {2, 4}
    assert result.doc_recall_at_k == {2: 1.0, 4: 1.0}
    assert result.section_recall_at_k == {2: 0.0, 4: 1.0}
    assert result.section_reciprocal_rank == pytest.approx(1 / 3)


def test_boundary_overlap_excludes_small_tail() -> None:
    corpus, cases = load_eval_cases()
    case = next(
        item for item in cases if item.qa_id == "qa-019" and item.slice_name == "ar_on_ar"
    )
    doc = corpus["ar"]["orders-support"]
    source = IngestionSource(
        workspace_id="ws-ar",
        agent_id="customer_support",
        source_id="orders-support",
        type=SourceType.TEXT,
        name="orders-support.ar.txt",
        ref=doc.text,
    )
    chunks = FixedSizeChunker(
        ChunkingConfig(chunk_size=1000, chunk_overlap=100)
    ).chunk(doc.text, source=source, content_hash="hash")
    spans = {chunk.id: (chunk.char_start, chunk.char_end) for chunk in chunks}

    def matches(chunk_index: int) -> bool:
        chunk = chunks[chunk_index]
        return match_section(
            RetrievedChunk(
                chunk_id=chunk.id,
                source_id="orders-support",
                content=chunk.text,
            ),
            gold_doc_id=case.gold_doc_id,
            gold_section_heading=case.gold_section_heading,
            gold_section_span=case.gold_section_span,
            normalized_doc_text=doc.text,
            chunk_span=spans[chunk.id],
            overlap_threshold=0.50,
        )

    assert len(chunks) == 2
    assert matches(0) is True
    assert matches(1) is False

    tail = chunks[1]
    overlap = min(tail.char_end, case.gold_section_span.end) - max(
        tail.char_start, case.gold_section_span.body_start
    )
    section_len = case.gold_section_span.end - case.gold_section_span.body_start
    assert overlap / section_len < 0.05


def test_span_fallback_finds_chunk_content() -> None:
    doc_text = "# Title\n\n## Alpha\n\nbody text\n"
    span = SectionSpan(
        heading="Alpha",
        heading_start=doc_text.index("## Alpha"),
        body_start=doc_text.index("body text"),
        end=len(doc_text),
    )
    chunk = _chunk("c1", content="body text")

    assert (
        match_section(
            chunk,
            gold_doc_id="doc-a",
            gold_section_heading="Alpha",
            gold_section_span=span,
            normalized_doc_text=doc_text,
        )
        is True
    )


def test_subsection_chunk_hits_via_chunk_purity() -> None:
    doc_text = "H" * 10 + "B" * 100 + "T" * 10
    span = SectionSpan(heading="Alpha", heading_start=0, body_start=10, end=110)
    chunk = _chunk("c1", content=doc_text[90:100])

    assert (
        match_section(
            chunk,
            gold_doc_id="doc-a",
            gold_section_heading="Alpha",
            gold_section_span=span,
            normalized_doc_text=doc_text,
            chunk_span=(90, 100),
        )
        is True
    )
    assert (100 - 90) / (110 - 10) < 0.50
    assert (100 - 90) / (100 - 90) >= 0.50


def test_heading_metadata_takes_precedence_over_span() -> None:
    span = SectionSpan(heading="Alpha", heading_start=0, body_start=10, end=20)
    doc_text = "x" * 40

    matching_heading = _chunk("c1", content="x", heading="  alpha  ")
    assert (
        match_section(
            matching_heading,
            gold_doc_id="doc-a",
            gold_section_heading="Alpha",
            gold_section_span=span,
            normalized_doc_text=doc_text,
            chunk_span=(30, 31),
        )
        is True
    )

    different_heading = _chunk("c2", content="x", heading="Beta")
    assert (
        match_section(
            different_heading,
            gold_doc_id="doc-a",
            gold_section_heading="Alpha",
            gold_section_span=span,
            normalized_doc_text=doc_text,
            chunk_span=(10, 20),
        )
        is False
    )

    blank_heading = _chunk("c3", content="x", heading="   ")
    assert (
        match_section(
            blank_heading,
            gold_doc_id="doc-a",
            gold_section_heading="Alpha",
            gold_section_span=span,
            normalized_doc_text=doc_text,
            chunk_span=(10, 20),
        )
        is True
    )


def test_aggregate_slices_counts_zero_hits() -> None:
    results = [_result("en_on_en", index, hit=False) for index in range(3)]

    slices = aggregate_slices(results, (1, 3, 5))

    assert slices["en_on_en"].doc.zero_hit_count == 3
    assert slices["en_on_en"].section.zero_hit_count == 3
    assert slices["en_on_en"].doc.mrr == 0.0
    assert slices["en_on_en"].doc.recall_at_k == {1: 0.0, 3: 0.0, 5: 0.0}
    assert slices["overall"].doc.zero_hit_count == 3


def test_aggregate_slices_counts_atomic_and_rollups() -> None:
    counts = {
        "en_on_en": 20,
        "ar_on_en": 20,
        "ar_on_ar": 20,
        "en_on_ar": 20,
        "ar_variants_on_en": 12,
        "ar_variants_on_ar": 12,
    }
    results = [
        _result(slice_name, index, hit=index % 2 == 0)
        for slice_name, count in counts.items()
        for index in range(count)
    ]

    slices = aggregate_slices(results, (1, 3, 5))

    assert set(slices) == set(ATOMIC_SLICES) | set(ROLLUP_SLICES)
    for slice_name, count in counts.items():
        assert slices[slice_name].query_count == count
    for slice_name, members in ROLLUP_SLICES.items():
        assert slices[slice_name].query_count == sum(counts[member] for member in members)

    assert slices["overall"].query_count == 80
    assert slices["ar_variants"].query_count == 24
    assert slices["same_language"].query_count == 40
    assert slices["cross_lingual"].query_count == 40
    assert slices["corpus_en"].query_count == 40
    assert slices["corpus_ar"].query_count == 40

    assert slices["overall"].doc.recall_at_k == {1: 0.5, 3: 0.5, 5: 0.5}
    assert slices["overall"].section.recall_at_k == {1: 0.5, 3: 0.5, 5: 0.5}
    assert slices["overall"].doc.mrr == 0.5
    assert slices["overall"].doc.mrr_k == 5
    assert slices["overall"].doc.zero_hit_count == 40
    assert slices["ar_variants"].doc.zero_hit_count == 12

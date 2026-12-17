"""Scoring and aggregation for the retrieval evaluation harness.

Doc-level relevance is ``chunk.source_id == gold_doc_id``.  Section-level
relevance first honours ``chunk.metadata["heading"]`` (heading-aware chunking,
Task 3.12+) and otherwise falls back to character-span overlap against the
gold section body.  A chunk counts as a section hit when it covers at least
half of the section body *or* is at least half inside it, so a small overlap
tail cannot mask a miss.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from evals.retrieval.schema import (
    EvalQueryCase,
    MetricSummary,
    QueryEvalResult,
    RetrievedHitRecord,
    SectionSpan,
    SliceMetrics,
)
from felops.domain.retrieval_types import RetrievedChunk

ATOMIC_SLICES = (
    "en_on_en",
    "ar_on_en",
    "ar_on_ar",
    "en_on_ar",
    "ar_variants_on_ar",
    "ar_variants_on_en",
)
ROLLUP_SLICES = {
    "same_language": ("en_on_en", "ar_on_ar"),
    "cross_lingual": ("ar_on_en", "en_on_ar"),
    "corpus_en": ("en_on_en", "ar_on_en"),
    "corpus_ar": ("ar_on_ar", "en_on_ar"),
    "overall": ("en_on_en", "ar_on_en", "ar_on_ar", "en_on_ar"),
    "ar_variants": ("ar_variants_on_ar", "ar_variants_on_en"),
}


def _normalize_heading(heading: str) -> str:
    return " ".join(heading.split()).casefold()


def match_document(chunk: RetrievedChunk, gold_doc_id: str) -> bool:
    """Return whether *chunk* comes from the gold document."""
    return chunk.source_id == gold_doc_id


def _chunk_span(
    chunk: RetrievedChunk,
    *,
    normalized_doc_text: str,
    chunk_span: tuple[int, int] | None,
) -> tuple[int, int] | None:
    if chunk_span is not None:
        return chunk_span
    start = normalized_doc_text.find(chunk.content)
    if start < 0:
        return None
    return start, start + len(chunk.content)


def match_section(
    chunk: RetrievedChunk,
    *,
    gold_doc_id: str,
    gold_section_heading: str,
    gold_section_span: SectionSpan,
    normalized_doc_text: str,
    chunk_span: tuple[int, int] | None = None,
    overlap_threshold: float = 0.50,
) -> bool:
    """Return whether *chunk* covers the gold section of the gold document."""
    if not match_document(chunk, gold_doc_id):
        return False

    heading = chunk.metadata.get("heading")
    if isinstance(heading, str) and heading.strip():
        return _normalize_heading(heading) == _normalize_heading(gold_section_heading)

    span = _chunk_span(
        chunk, normalized_doc_text=normalized_doc_text, chunk_span=chunk_span
    )
    if span is None:
        return False
    char_start, char_end = span

    body_start = gold_section_span.body_start
    body_end = gold_section_span.end
    overlap = max(0, min(char_end, body_end) - max(char_start, body_start))
    section_body_len = body_end - body_start
    chunk_len = char_end - char_start
    if section_body_len <= 0 or chunk_len <= 0:
        return False
    return (
        overlap / section_body_len >= overlap_threshold
        or overlap / chunk_len >= overlap_threshold
    )


def compute_recall_at_k(relevant_flags: Sequence[bool], k: int) -> float:
    """Return 1.0 when any of the first *k* flags is relevant, else 0.0."""
    if k <= 0:
        return 0.0
    return 1.0 if any(relevant_flags[:k]) else 0.0


def compute_reciprocal_rank(
    relevant_flags: Sequence[bool], k_max: int
) -> tuple[int | None, float]:
    """Return ``(rank, 1/rank)`` for the first relevant flag within *k_max*."""
    if k_max <= 0:
        return None, 0.0
    for rank, relevant in enumerate(relevant_flags[:k_max], start=1):
        if relevant:
            return rank, 1.0 / rank
    return None, 0.0


def score_query(
    case: EvalQueryCase,
    chunks: Sequence[RetrievedChunk],
    *,
    doc_text: str,
    ks: tuple[int, ...],
    chunk_spans: Mapping[str, tuple[int, int]] | None = None,
    overlap_threshold: float = 0.50,
) -> QueryEvalResult:
    """Score one query's ranked chunks against the case's doc and section."""
    spans = chunk_spans or {}
    hits: list[RetrievedHitRecord] = []
    doc_flags: list[bool] = []
    section_flags: list[bool] = []
    for rank, chunk in enumerate(chunks, start=1):
        doc_hit = match_document(chunk, case.gold_doc_id)
        section_hit = match_section(
            chunk,
            gold_doc_id=case.gold_doc_id,
            gold_section_heading=case.gold_section_heading,
            gold_section_span=case.gold_section_span,
            normalized_doc_text=doc_text,
            chunk_span=spans.get(chunk.chunk_id),
            overlap_threshold=overlap_threshold,
        )
        doc_flags.append(doc_hit)
        section_flags.append(section_hit)
        heading = chunk.metadata.get("heading")
        hits.append(
            RetrievedHitRecord(
                rank=rank,
                chunk_id=chunk.chunk_id,
                source_id=chunk.source_id,
                score=chunk.score,
                doc_hit=doc_hit,
                section_hit=section_hit,
                heading=heading if isinstance(heading, str) and heading.strip() else None,
            )
        )

    mrr_k = max(ks)
    doc_first_rank, doc_rr = compute_reciprocal_rank(doc_flags, mrr_k)
    section_first_rank, section_rr = compute_reciprocal_rank(section_flags, mrr_k)
    return QueryEvalResult(
        case_id=case.case_id,
        qa_id=case.qa_id,
        slice_name=case.slice_name,
        corpus=case.corpus,
        query_language=case.query_language,
        query_text=case.query_text,
        gold_doc_id=case.gold_doc_id,
        gold_section_heading=case.gold_section_heading,
        doc_first_rank=doc_first_rank,
        section_first_rank=section_first_rank,
        doc_recall_at_k={k: compute_recall_at_k(doc_flags, k) for k in ks},
        section_recall_at_k={k: compute_recall_at_k(section_flags, k) for k in ks},
        doc_reciprocal_rank=doc_rr,
        section_reciprocal_rank=section_rr,
        hits=hits,
    )


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _summarize(
    results: Sequence[QueryEvalResult], ks: tuple[int, ...], *, section: bool
) -> MetricSummary:
    recall_key = "section_recall_at_k" if section else "doc_recall_at_k"
    rr_key = "section_reciprocal_rank" if section else "doc_reciprocal_rank"
    rank_key = "section_first_rank" if section else "doc_first_rank"
    return MetricSummary(
        query_count=len(results),
        recall_at_k={
            k: _mean([getattr(result, recall_key).get(k, 0.0) for result in results])
            for k in ks
        },
        mrr=_mean([getattr(result, rr_key) for result in results]),
        mrr_k=max(ks),
        zero_hit_count=sum(1 for result in results if getattr(result, rank_key) is None),
    )


def _slice_metrics(results: Sequence[QueryEvalResult], ks: tuple[int, ...]) -> SliceMetrics:
    return SliceMetrics(
        query_count=len(results),
        doc=_summarize(results, ks, section=False),
        section=_summarize(results, ks, section=True),
    )


def aggregate_slices(
    results: Sequence[QueryEvalResult], ks: tuple[int, ...]
) -> dict[str, SliceMetrics]:
    """Aggregate query results into the 6 atomic slices and 6 roll-ups."""
    by_slice: dict[str, list[QueryEvalResult]] = {}
    for result in results:
        by_slice.setdefault(result.slice_name, []).append(result)

    aggregated: dict[str, SliceMetrics] = {
        name: _slice_metrics(by_slice.get(name, []), ks) for name in ATOMIC_SLICES
    }
    for name, members in ROLLUP_SLICES.items():
        rolled = [result for member in members for result in by_slice.get(member, [])]
        aggregated[name] = _slice_metrics(rolled, ks)
    return aggregated

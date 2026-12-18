"""Frozen value objects for the retrieval evaluation harness (Task 2.9).

``frozen=True`` prevents model-field reassignment, while list and dict payloads
remain shallowly mutable. The report schema is versioned by ``SCHEMA_VERSION``
so a committed baseline can be validated after upgrades.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

SCHEMA_VERSION = 1

CorpusLocale = Literal["en", "ar"]
QueryLanguage = Literal["en", "ar", "ar_variants"]


def _require_nonblank(value: str, field_name: str | None) -> str:
    """Return *value* unchanged or raise when it is empty/whitespace."""
    if not value.strip():
        raise ValueError(f"{field_name or 'value'} must not be blank")
    return value


def _validate_ks(value: object) -> tuple[int, ...]:
    """Validate positive, unique cutoffs and return them in ascending order."""
    if not isinstance(value, (tuple, list)):
        raise ValueError("ks must be a sequence of positive integers")
    if not value:
        raise ValueError("ks must not be empty")
    for k in value:
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("ks values must be positive integers")
    if len(set(value)) != len(value):
        raise ValueError("ks values must be unique")
    return tuple(sorted(value))


class SectionSpan(BaseModel, frozen=True):
    """Character offsets for one ``## `` section in a normalized document.

    ``heading_start`` points at the ``## `` marker, ``body_start`` at the first
    character after the heading line, and ``end`` at the next heading (or end
    of document).
    """

    heading: str
    heading_start: int = Field(ge=0)
    body_start: int
    end: int

    @model_validator(mode="after")
    def validate_span(self) -> SectionSpan:
        _require_nonblank(self.heading, "heading")
        if not (0 <= self.heading_start < self.body_start <= self.end):
            raise ValueError(
                "section span must satisfy 0 <= heading_start < body_start <= end"
            )
        return self


class CorpusDocument(BaseModel, frozen=True):
    """One normalized knowledge-base document with its parsed sections."""

    doc_id: str
    locale: CorpusLocale
    title: str
    path: str
    text: str
    sections: tuple[SectionSpan, ...]


class EvalQueryCase(BaseModel, frozen=True):
    """One deterministic query instance derived from a Q&A seed row.

    ``gold_section_heading`` and ``gold_section_span`` belong to the queried
    corpus, while ``gold_section_en`` always carries the English heading.
    """

    case_id: str
    qa_id: str
    slice_name: str
    corpus: CorpusLocale
    query_language: QueryLanguage
    query_text: str
    gold_doc_id: str
    gold_section_en: str
    gold_section_heading: str
    gold_section_index: int
    gold_section_span: SectionSpan


class RetrievalEvalConfig(BaseModel, frozen=True):
    """Tunable settings for a retrieval eval run."""

    ks: tuple[int, ...] = (1, 3, 5)
    agent_id: str = "customer_support"
    workspace_prefix: str = "eval-seed"
    fixtures_root: str = "fixtures"
    section_overlap_threshold: float = 0.50

    @field_validator("ks", mode="before")
    @classmethod
    def validate_ks(cls, value: object) -> tuple[int, ...]:
        return _validate_ks(value)

    @field_validator("agent_id", "workspace_prefix", "fixtures_root")
    @classmethod
    def validate_nonblank(cls, value: str, info: ValidationInfo) -> str:
        return _require_nonblank(value, info.field_name)

    @field_validator("section_overlap_threshold", mode="before")
    @classmethod
    def validate_threshold(cls, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                "section_overlap_threshold must be a finite number in (0.0, 1.0]"
            )
        threshold = float(value)
        if not math.isfinite(threshold) or not 0.0 < threshold <= 1.0:
            raise ValueError("section_overlap_threshold must be finite and in (0.0, 1.0]")
        return threshold


class RetrievedHitRecord(BaseModel, frozen=True):
    """A single ranked hit recorded for a query."""

    rank: int = Field(ge=1)
    chunk_id: str
    source_id: str
    score: float
    doc_hit: bool
    section_hit: bool
    heading: str | None = None


class QueryEvalResult(BaseModel, frozen=True):
    """Per-query doc/section metrics and the ranked hits behind them."""

    case_id: str
    qa_id: str
    slice_name: str
    corpus: CorpusLocale
    query_language: QueryLanguage
    query_text: str
    gold_doc_id: str
    gold_section_heading: str
    doc_first_rank: int | None
    section_first_rank: int | None
    doc_recall_at_k: dict[int, float]
    section_recall_at_k: dict[int, float]
    doc_reciprocal_rank: float
    section_reciprocal_rank: float
    hits: list[RetrievedHitRecord]


class MetricSummary(BaseModel, frozen=True):
    """Aggregated doc-level or section-level metrics for one slice."""

    query_count: int
    recall_at_k: dict[int, float]
    mrr: float
    mrr_k: int
    zero_hit_count: int


class SliceMetrics(BaseModel, frozen=True):
    """Doc-level and section-level metrics for one atomic or rolled-up slice."""

    query_count: int
    doc: MetricSummary
    section: MetricSummary


class CorpusStats(BaseModel, frozen=True):
    """Ingested chunk counts for one corpus locale."""

    doc_count: int
    total_chunks: int
    chunks_per_doc: dict[str, int]


class EvalProvenance(BaseModel, frozen=True):
    """Everything needed to reproduce or compare an eval run."""

    embedding_model_id: str
    embedding_dim: int
    vector_store_mode: str
    retriever: str
    chunker: str
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    include_heading_context: bool | None = None
    chunker_identity: str | None = None
    ks: tuple[int, ...]
    section_overlap_threshold: float
    fixtures_root: str
    corpus_stats: dict[CorpusLocale, CorpusStats]

    @field_validator("ks", mode="before")
    @classmethod
    def validate_ks(cls, value: object) -> tuple[int, ...]:
        return _validate_ks(value)


class EvalReport(BaseModel, frozen=True):
    """Versioned retrieval eval report written to JSON and compared later."""

    schema_version: int = SCHEMA_VERSION
    suite: str = "retrieval"
    generated_at: str
    git_sha: str | None = None
    git_dirty: bool | None = None
    provenance: EvalProvenance
    slices: dict[str, SliceMetrics]
    queries: list[QueryEvalResult]

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_schema_version(cls, value: int) -> int:
        if isinstance(value, bool) or value != SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
        return value

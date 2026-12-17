"""Shared offline helpers for retrieval eval tests (Task 2.9)."""

from __future__ import annotations

import hashlib
import math

from evals.retrieval.schema import (
    CorpusStats,
    EvalProvenance,
    EvalReport,
    MetricSummary,
    SliceMetrics,
)
from felops.domain.retrieval_types import RetrievedChunk, Vector
from felops.domain.workspace import WorkspaceContext


class UnicodeHashEmbeddingModel:
    """Deterministic token + character n-gram embedding for Latin and Arabic.

    Both ingestion and query paths use the same function, so retrieval is
    deterministic and language-agnostic without any network access.
    """

    model_id = "fake-unicode-bge"

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _add(self, values: list[float], feature: str, weight: float = 1.0) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        values[int.from_bytes(digest, "big") % self.dim] += weight

    def _vector(self, text: str) -> Vector:
        values = [0.0] * self.dim
        normalized = text.casefold()
        for token in normalized.split():
            self._add(values, f"w:{token}", 3.0)
        compact = "".join(normalized.split())
        for size in (2, 3, 4):
            for start in range(len(compact) - size + 1):
                self._add(values, f"g:{compact[start : start + size]}")
        norm = math.sqrt(sum(value * value for value in values))
        if norm == 0.0:
            values[0] = 1.0
            norm = 1.0
        return Vector(dense=[value / norm for value in values])

    async def embed_documents(self, texts: list[str]) -> list[Vector]:
        return [self._vector(text) for text in texts]

    async def embed_query(self, text: str) -> Vector:
        return self._vector(text)


class WrongDimensionEmbeddingModel(UnicodeHashEmbeddingModel):
    """Embedding model whose vectors never match its advertised dimension."""

    async def embed_documents(self, texts: list[str]) -> list[Vector]:
        return [Vector(dense=[1.0, 0.0, 0.0, 0.0]) for _ in texts]

    async def embed_query(self, text: str) -> Vector:
        return Vector(dense=[1.0, 0.0, 0.0, 0.0])


class LeakingRetriever:
    """Retriever that returns a chunk from outside the queried namespace."""

    def __init__(self, embedding_model: object, vector_store: object) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    async def retrieve(
        self, q: object, ctx: WorkspaceContext
    ) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id="chk_forged",
                source_id="other-doc",
                content="leaked content",
            )
        ]


def make_summary(
    *,
    query_count: int = 20,
    recall: float = 0.5,
    mrr: float = 0.5,
    ks: tuple[int, ...] = (1, 3, 5),
) -> MetricSummary:
    return MetricSummary(
        query_count=query_count,
        recall_at_k={k: recall for k in ks},
        mrr=mrr,
        mrr_k=max(ks),
        zero_hit_count=0,
    )


def make_slice(
    *,
    query_count: int = 20,
    doc_recall: float = 0.5,
    section_recall: float = 0.5,
    doc_mrr: float = 0.5,
    section_mrr: float = 0.5,
    ks: tuple[int, ...] = (1, 3, 5),
) -> SliceMetrics:
    return SliceMetrics(
        query_count=query_count,
        doc=make_summary(
            query_count=query_count, recall=doc_recall, mrr=doc_mrr, ks=ks
        ),
        section=make_summary(
            query_count=query_count, recall=section_recall, mrr=section_mrr, ks=ks
        ),
    )


def make_report(
    *,
    ks: tuple[int, ...] = (1, 3, 5),
    section_overlap_threshold: float = 0.5,
    chunk_size: int | None = 1000,
    chunk_overlap: int | None = 100,
    slices: dict[str, SliceMetrics] | None = None,
) -> EvalReport:
    provenance = EvalProvenance(
        embedding_model_id="BAAI/bge-m3",
        embedding_dim=1024,
        vector_store_mode="qdrant",
        retriever="DenseRetriever",
        chunker="fixed-v0",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        ks=ks,
        section_overlap_threshold=section_overlap_threshold,
        fixtures_root="fixtures",
        corpus_stats={
            "en": CorpusStats(doc_count=5, total_chunks=12, chunks_per_doc={}),
            "ar": CorpusStats(doc_count=5, total_chunks=9, chunks_per_doc={}),
        },
    )
    return EvalReport(
        generated_at="2026-12-11T00:00:00+00:00",
        git_sha="abc1234",
        provenance=provenance,
        slices=slices
        if slices is not None
        else {
            "en_on_en": make_slice(ks=ks),
            "overall": make_slice(query_count=80, ks=ks),
        },
        queries=[],
    )

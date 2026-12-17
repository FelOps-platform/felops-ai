"""Retrieval evaluation harness (Task 2.9).

Run against live TEI + Qdrant via ``python -m evals.retrieval``, compare saved
reports with ``evals.retrieval.compare``, or call the Design §4 facade
``run_suite("retrieval", ...)`` with injected adapters.
"""

from __future__ import annotations

from collections.abc import Callable

from evals.retrieval.compare import (
    ComparisonReport,
    MetricDelta,
    SliceComparison,
    compare,
    format_comparison_table,
    format_report_table,
)
from evals.retrieval.runner import (
    load_report,
    run_retrieval_eval,
    save_report,
)
from evals.retrieval.schema import (
    EvalReport,
    RetrievalEvalConfig,
)
from felops.app.settings import Settings
from felops.ports.embedding import EmbeddingModel
from felops.ports.ingestion import Chunker
from felops.ports.retrieval import RetrievalStrategy
from felops.ports.vector import VectorStore


async def run_suite(
    name: str,
    cfg: RetrievalEvalConfig | None = None,
    *,
    embedding_model: EmbeddingModel | None = None,
    vector_store: VectorStore | None = None,
    chunker: Chunker | None = None,
    retriever_factory: (
        Callable[[EmbeddingModel, VectorStore], RetrievalStrategy] | None
    ) = None,
    in_memory_qdrant: bool = False,
    settings: Settings | None = None,
    vector_store_mode: str | None = None,
) -> EvalReport:
    """Run a named eval suite (Design §4 facade).

    ``retrieval`` accepts an injected ``(embedding_model, vector_store)`` pair
    for offline runs or, when both are omitted, builds the live TEI + Qdrant
    adapters from ``Settings`` (or the supplied ``settings``).
    """
    if name != "retrieval":
        raise ValueError(f"Unknown eval suite: {name!r}")

    if (embedding_model is None) != (vector_store is None):
        raise ValueError(
            "embedding_model and vector_store must be provided together"
        )

    if embedding_model is not None and vector_store is not None:
        return await run_retrieval_eval(
            embedding_model,
            vector_store,
            chunker=chunker,
            retriever_factory=retriever_factory,
            config=cfg,
            vector_store_mode=vector_store_mode,
        )

    from evals.retrieval.cli import run_live_eval

    return await run_live_eval(
        cfg,
        in_memory_qdrant=in_memory_qdrant,
        settings=settings,
        chunker=chunker,
        retriever_factory=retriever_factory,
    )


__all__ = [
    "ComparisonReport",
    "EvalReport",
    "MetricDelta",
    "RetrievalEvalConfig",
    "SliceComparison",
    "compare",
    "format_comparison_table",
    "format_report_table",
    "load_report",
    "run_retrieval_eval",
    "run_suite",
    "save_report",
]

"""Schema, dataset loading, metric scoring, runner, comparison, and CLI for
retrieval evals (Task 2.9).
"""

from __future__ import annotations

from evals.retrieval.cli import (
    EvalEnvironmentError,
    build_parser,
    main,
    run_live_eval,
)
from evals.retrieval.compare import (
    ComparisonReport,
    MetricDelta,
    SliceComparison,
    compare,
    format_comparison_table,
    format_report_table,
)
from evals.retrieval.dataset import (
    DatasetValidationError,
    load_corpus,
    load_eval_cases,
    parse_sections,
)
from evals.retrieval.metrics import (
    ATOMIC_SLICES,
    ROLLUP_SLICES,
    aggregate_slices,
    compute_recall_at_k,
    compute_reciprocal_rank,
    match_document,
    match_section,
    score_query,
)
from evals.retrieval.runner import load_report, run_retrieval_eval, save_report
from evals.retrieval.schema import (
    SCHEMA_VERSION,
    CorpusDocument,
    CorpusLocale,
    CorpusStats,
    EvalProvenance,
    EvalQueryCase,
    EvalReport,
    MetricSummary,
    QueryEvalResult,
    QueryLanguage,
    RetrievalEvalConfig,
    RetrievedHitRecord,
    SectionSpan,
    SliceMetrics,
)

__all__ = [
    "ATOMIC_SLICES",
    "ROLLUP_SLICES",
    "SCHEMA_VERSION",
    "ComparisonReport",
    "CorpusDocument",
    "CorpusLocale",
    "CorpusStats",
    "DatasetValidationError",
    "EvalEnvironmentError",
    "EvalProvenance",
    "EvalQueryCase",
    "EvalReport",
    "MetricDelta",
    "MetricSummary",
    "QueryEvalResult",
    "QueryLanguage",
    "RetrievalEvalConfig",
    "RetrievedHitRecord",
    "SectionSpan",
    "SliceComparison",
    "SliceMetrics",
    "aggregate_slices",
    "build_parser",
    "compare",
    "compute_recall_at_k",
    "compute_reciprocal_rank",
    "format_comparison_table",
    "format_report_table",
    "load_corpus",
    "load_eval_cases",
    "load_report",
    "main",
    "match_document",
    "match_section",
    "parse_sections",
    "run_live_eval",
    "run_retrieval_eval",
    "save_report",
    "score_query",
]

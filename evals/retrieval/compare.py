"""Baseline comparison and plain-text formatting for retrieval evals (Task 2.9).

``compare`` computes signed per-slice deltas (``candidate - baseline``) for
doc-level and section-level ``Recall@k`` and ``MRR`` on the intersecting ``ks``,
surfaces compatibility warnings, and flags regressions beyond ``tolerance`` so
downstream retrieval upgrades (Tasks 3.12, 4.9, 5.1, 8.1, 8.4) can detect
regressions reliably.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

from evals.retrieval.metrics import ATOMIC_SLICES, ROLLUP_SLICES
from evals.retrieval.schema import EvalReport

# Float noise guard: a delta of -1e-13 must not count as a regression.
_EPSILON = 1e-12


class MetricDelta(BaseModel, frozen=True):
    """Signed change for one metric between a baseline and a candidate."""

    metric: str
    level: Literal["doc", "section"]
    baseline: float
    candidate: float
    delta: float
    regressed: bool


class SliceComparison(BaseModel, frozen=True):
    """Per-slice metric deltas and regression flag."""

    slice_name: str
    baseline_count: int
    candidate_count: int
    deltas: list[MetricDelta]
    has_regression: bool


class ComparisonReport(BaseModel, frozen=True):
    """Result of comparing a candidate report against a baseline."""

    tolerance: float
    checked_ks: tuple[int, ...]
    warnings: list[str]
    slices: dict[str, SliceComparison]
    missing_candidate_slices: tuple[str, ...] = ()
    missing_baseline_slices: tuple[str, ...] = ()
    has_regression: bool


def _order_default_slices(baseline: EvalReport, candidate: EvalReport) -> list[str]:
    available = set(baseline.slices) | set(candidate.slices)
    ordered = [
        name
        for name in (*ATOMIC_SLICES, *ROLLUP_SLICES)
        if name in available
    ]
    extras = sorted(available - set(ordered))
    return [*ordered, *extras]


def _metric_delta(
    *,
    metric: str,
    level: Literal["doc", "section"],
    baseline: float,
    candidate: float,
    tolerance: float,
) -> MetricDelta:
    delta = candidate - baseline
    return MetricDelta(
        metric=metric,
        level=level,
        baseline=baseline,
        candidate=candidate,
        delta=delta,
        regressed=delta < (-tolerance - _EPSILON),
    )


def _recompute_slice_mrr(
    report: EvalReport,
    slice_name: str,
    *,
    level: Literal["doc", "section"],
    k_max: int,
) -> float | None:
    """Compute MRR at ``k_max`` from query ranks for one atomic or rollup slice."""
    atomic_slices = ROLLUP_SLICES.get(slice_name, ())
    ranks = [
        query.doc_first_rank if level == "doc" else query.section_first_rank
        for query in report.queries
        if query.slice_name == slice_name or query.slice_name in atomic_slices
    ]
    if not ranks:
        return None
    return sum(
        1.0 / rank if rank is not None and rank <= k_max else 0.0
        for rank in ranks
    ) / len(ranks)


def compare(
    baseline: EvalReport,
    candidate: EvalReport,
    *,
    tolerance: float = 0.0,
    slices: Sequence[str] | None = None,
) -> ComparisonReport:
    """Compare *candidate* against *baseline* and flag regressions."""
    if isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative")

    checked_ks = tuple(
        sorted(set(baseline.provenance.ks) & set(candidate.provenance.ks))
    )
    if not checked_ks:
        raise ValueError("baseline and candidate reports share no ks values")

    warnings: list[str] = []
    if baseline.provenance.ks != candidate.provenance.ks:
        warnings.append(
            "ks mismatch: baseline="
            f"{list(baseline.provenance.ks)} candidate={list(candidate.provenance.ks)}"
        )
    if (
        baseline.provenance.section_overlap_threshold
        != candidate.provenance.section_overlap_threshold
    ):
        warnings.append(
            "section_overlap_threshold mismatch: baseline="
            f"{baseline.provenance.section_overlap_threshold} candidate="
            f"{candidate.provenance.section_overlap_threshold}"
        )

    selected = (
        list(slices)
        if slices is not None
        else _order_default_slices(baseline, candidate)
    )
    if not selected:
        raise ValueError("baseline and candidate reports share no comparable slices")

    slice_comparisons: dict[str, SliceComparison] = {}
    missing_candidate_slices: list[str] = []
    missing_baseline_slices: list[str] = []
    for name in selected:
        baseline_slice = baseline.slices.get(name)
        candidate_slice = candidate.slices.get(name)
        if baseline_slice is None:
            missing_baseline_slices.append(name)
            warnings.append(f"slice {name!r} is missing from the baseline report")
            continue
        if candidate_slice is None:
            missing_candidate_slices.append(name)
            warnings.append(f"slice {name!r} is missing from the candidate report")
            continue
        if baseline_slice.query_count != candidate_slice.query_count:
            warnings.append(
                f"slice {name!r} query count mismatch: baseline="
                f"{baseline_slice.query_count} candidate="
                f"{candidate_slice.query_count}"
            )

        deltas: list[MetricDelta] = []
        for level, baseline_summary, candidate_summary in (
            ("doc", baseline_slice.doc, candidate_slice.doc),
            ("section", baseline_slice.section, candidate_slice.section),
        ):
            for k in checked_ks:
                deltas.append(
                    _metric_delta(
                        metric=f"Recall@{k}",
                        level=level,
                        baseline=baseline_summary.recall_at_k.get(k, 0.0),
                        candidate=candidate_summary.recall_at_k.get(k, 0.0),
                        tolerance=tolerance,
                    )
                )
            if baseline_summary.mrr_k == candidate_summary.mrr_k:
                deltas.append(
                    _metric_delta(
                        metric="MRR",
                        level=level,
                        baseline=baseline_summary.mrr,
                        candidate=candidate_summary.mrr,
                        tolerance=tolerance,
                    )
                )
            else:
                common_mrr_k = max(checked_ks)
                baseline_mrr = _recompute_slice_mrr(
                    baseline, name, level=level, k_max=common_mrr_k
                )
                candidate_mrr = _recompute_slice_mrr(
                    candidate, name, level=level, k_max=common_mrr_k
                )
                if baseline_mrr is not None and candidate_mrr is not None:
                    deltas.append(
                        _metric_delta(
                            metric=f"MRR@{common_mrr_k}",
                            level=level,
                            baseline=baseline_mrr,
                            candidate=candidate_mrr,
                            tolerance=tolerance,
                        )
                    )
                    warning = (
                        f"MRR recomputed at k={common_mrr_k} due to mrr_k mismatch "
                        f"(baseline={baseline_summary.mrr_k}, "
                        f"candidate={candidate_summary.mrr_k})"
                    )
                else:
                    warning = (
                        "MRR skipped due to mrr_k mismatch "
                        f"(baseline={baseline_summary.mrr_k}, "
                        f"candidate={candidate_summary.mrr_k}) without per-query ranks"
                    )
                if warning not in warnings:
                    warnings.append(warning)

        slice_comparisons[name] = SliceComparison(
            slice_name=name,
            baseline_count=baseline_slice.query_count,
            candidate_count=candidate_slice.query_count,
            deltas=deltas,
            has_regression=any(delta.regressed for delta in deltas),
        )

    if not slice_comparisons:
        raise ValueError("baseline and candidate reports share no comparable slices")

    return ComparisonReport(
        tolerance=tolerance,
        checked_ks=checked_ks,
        warnings=warnings,
        slices=slice_comparisons,
        missing_candidate_slices=tuple(missing_candidate_slices),
        missing_baseline_slices=tuple(missing_baseline_slices),
        has_regression=bool(missing_candidate_slices)
        or any(item.has_regression for item in slice_comparisons.values()),
    )


def format_report_table(report: EvalReport) -> str:
    """Render an ``EvalReport`` summary as a compact plain-text table."""
    provenance = report.provenance
    ks = provenance.ks
    col_width = max(
        (len(f"docR@{k}") for k in ks),
        default=4,
    ) + 2
    col_width = max(col_width, 7)

    def _recall_cell(value: float) -> str:
        return f"{value:>{col_width}.3f}"

    doc_columns = "  ".join(
        f"{f'docR@{k}':>{col_width}}" for k in ks
    )
    section_columns = "  ".join(
        f"{f'secR@{k}':>{col_width}}" for k in ks
    )
    header = (
        f"{'slice':<20} {'n':>4}  {doc_columns}  {'docMRR':>8}  "
        f"{section_columns}  {'secMRR':>8}"
    )

    chunk_config = ""
    if provenance.chunk_size is not None and provenance.chunk_overlap is not None:
        chunk_config = f" ({provenance.chunk_size}/{provenance.chunk_overlap})"
    elif provenance.chunk_size is not None:
        chunk_config = f" (size={provenance.chunk_size})"
    elif provenance.chunk_overlap is not None:
        chunk_config = f" (overlap={provenance.chunk_overlap})"

    lines = [
        f"Retrieval eval: {report.suite} (schema v{report.schema_version})",
        (
            f"  generated={report.generated_at}  "
            f"git={report.git_sha[:12] if report.git_sha else 'unknown'}  "
            f"ks={','.join(str(k) for k in ks)}  "
            f"section_overlap>={provenance.section_overlap_threshold:.2f}"
        ),
        (
            f"  embedding={provenance.embedding_model_id} ({provenance.embedding_dim}d)  "
            f"store={provenance.vector_store_mode}  retriever={provenance.retriever}  "
            f"chunker={provenance.chunker}{chunk_config}"
        ),
        "",
        header,
        "-" * len(header),
    ]

    for name, metrics in report.slices.items():
        recall_values = "  ".join(
            _recall_cell(metrics.doc.recall_at_k.get(k, 0.0)) for k in ks
        )
        section_values = "  ".join(
            _recall_cell(metrics.section.recall_at_k.get(k, 0.0)) for k in ks
        )
        lines.append(
            f"{name:<20} {metrics.query_count:>4}  {recall_values}  "
            f"{metrics.doc.mrr:>8.3f}  {section_values}  {metrics.section.mrr:>8.3f}"
        )

    return "\n".join(lines)


def format_comparison_table(comparison: ComparisonReport) -> str:
    """Render a ``ComparisonReport`` as a compact plain-text table."""
    header = (
        f"{'slice':<20} {'metric':<10} {'level':<7} "
        f"{'baseline':>9} {'candidate':>9} {'delta':>9}"
    )
    lines = [
        f"Comparison (tolerance={comparison.tolerance:.3f}, "
        f"ks={','.join(str(k) for k in comparison.checked_ks)})",
    ]
    for warning in comparison.warnings:
        lines.append(f"  warning: {warning}")
    if comparison.missing_candidate_slices:
        lines.append(
            "  missing_candidate_slices: "
            f"{', '.join(comparison.missing_candidate_slices)}"
        )
    lines.extend(
        [
            f"  regression: {'yes' if comparison.has_regression else 'no'}",
            "",
            header,
            "-" * len(header),
        ]
    )

    for item in comparison.slices.values():
        for delta in item.deltas:
            marker = "  <-- regression" if delta.regressed else ""
            lines.append(
                f"{item.slice_name:<20} {delta.metric:<10} {delta.level:<7} "
                f"{delta.baseline:>9.3f} {delta.candidate:>9.3f} "
                f"{delta.delta:>+9.3f}{marker}"
            )

    return "\n".join(lines)

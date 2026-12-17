"""Offline tests for baseline comparison and table formatting."""

from __future__ import annotations

import math

import pytest

from evals.retrieval.compare import (
    compare,
    format_comparison_table,
    format_report_table,
)
from evals.retrieval.metrics import ATOMIC_SLICES, ROLLUP_SLICES
from evals.retrieval.schema import QueryEvalResult
from tests.unit.evals.helpers import make_report, make_slice


def _deltas(comparison, slice_name: str, *, metric: str, level: str):
    item = comparison.slices[slice_name]
    return [
        delta
        for delta in item.deltas
        if delta.metric == metric and delta.level == level
    ]


def _query_result(
    slice_name: str, *, doc_rank: int | None, section_rank: int | None
) -> QueryEvalResult:
    return QueryEvalResult(
        case_id=f"{slice_name}-case",
        qa_id=f"{slice_name}-qa",
        slice_name=slice_name,
        corpus="en",
        query_language="en",
        query_text="query",
        gold_doc_id="doc-1",
        gold_section_heading="Section",
        doc_first_rank=doc_rank,
        section_first_rank=section_rank,
        doc_recall_at_k={1: 0.0, 3: 0.0, 5: 0.0},
        section_recall_at_k={1: 0.0, 3: 0.0, 5: 0.0},
        doc_reciprocal_rank=0.0,
        section_reciprocal_rank=0.0,
        hits=[],
    )


def test_signed_delta_uses_candidate_minus_baseline() -> None:
    baseline = make_report(slices={"en_on_en": make_slice(doc_recall=0.4)})
    candidate = make_report(slices={"en_on_en": make_slice(doc_recall=0.6)})

    comparison = compare(baseline, candidate)

    assert list(comparison.slices) == ["en_on_en"]
    (delta,) = _deltas(comparison, "en_on_en", metric="Recall@1", level="doc")
    assert delta.delta == pytest.approx(0.2)
    assert delta.regressed is False
    assert comparison.has_regression is False

    reversed_comparison = compare(candidate, baseline)
    (reversed_delta,) = _deltas(
        reversed_comparison, "en_on_en", metric="Recall@1", level="doc"
    )
    assert reversed_delta.delta == pytest.approx(-0.2)
    assert reversed_delta.regressed is True
    assert reversed_comparison.has_regression is True


def test_tolerance_boundary() -> None:
    baseline = make_report(
        slices={"en_on_en": make_slice(doc_recall=0.8, doc_mrr=0.8)}
    )
    candidate = make_report(
        slices={"en_on_en": make_slice(doc_recall=0.75, doc_mrr=0.75)}
    )

    within = compare(baseline, candidate, tolerance=0.05)
    assert within.has_regression is False

    beyond = compare(baseline, candidate, tolerance=0.04)
    assert beyond.has_regression is True


def test_float_noise_is_not_a_regression() -> None:
    baseline = make_report(slices={"en_on_en": make_slice(doc_recall=0.5)})
    candidate = make_report(
        slices={"en_on_en": make_slice(doc_recall=0.5 - 1e-13)}
    )

    comparison = compare(baseline, candidate, tolerance=0.0)

    (delta,) = _deltas(comparison, "en_on_en", metric="Recall@1", level="doc")
    assert delta.delta < 0.0
    assert delta.regressed is False
    assert comparison.has_regression is False


def test_compatibility_warnings() -> None:
    baseline = make_report(
        ks=(1, 3),
        section_overlap_threshold=0.5,
        slices={"en_on_en": make_slice(query_count=20, ks=(1, 3))},
    )
    candidate = make_report(
        ks=(1, 3, 5),
        section_overlap_threshold=0.6,
        slices={
            "en_on_en": make_slice(query_count=21, ks=(1, 3, 5)),
        },
    )

    comparison = compare(baseline, candidate)

    assert any("ks mismatch" in warning for warning in comparison.warnings)
    assert any(
        "section_overlap_threshold" in warning for warning in comparison.warnings
    )
    assert any("query count mismatch" in warning for warning in comparison.warnings)
    assert comparison.checked_ks == (1, 3)


def test_missing_slice_warnings_when_requested() -> None:
    baseline = make_report(slices={"en_on_en": make_slice()})
    candidate = make_report(slices={"en_on_en": make_slice(), "ar_on_ar": make_slice()})

    comparison = compare(
        baseline, candidate, slices=["en_on_en", "ar_on_ar"]
    )

    assert list(comparison.slices) == ["en_on_en"]
    assert any(
        "slice 'ar_on_ar' is missing from the baseline report" in warning
        for warning in comparison.warnings
    )
    assert comparison.missing_baseline_slices == ("ar_on_ar",)


def test_default_slice_order_matches_atomic_then_rollup() -> None:
    names = [*ATOMIC_SLICES, *ROLLUP_SLICES]
    baseline_slices = {name: make_slice() for name in reversed(names)}
    candidate_slices = {name: make_slice() for name in reversed(names)}

    comparison = compare(
        make_report(slices=baseline_slices),
        make_report(slices=candidate_slices),
    )

    assert list(comparison.slices) == names


def test_default_slices_use_union_and_warn_on_missing() -> None:
    baseline = make_report(
        slices={"en_on_en": make_slice(), "corpus_en": make_slice()}
    )
    candidate = make_report(
        slices={"en_on_en": make_slice(), "corpus_ar": make_slice()}
    )

    comparison = compare(baseline, candidate)

    assert list(comparison.slices) == ["en_on_en"]
    assert any(
        "slice 'corpus_en' is missing from the candidate report" in warning
        for warning in comparison.warnings
    )
    assert any(
        "slice 'corpus_ar' is missing from the baseline report" in warning
        for warning in comparison.warnings
    )
    assert comparison.missing_candidate_slices == ("corpus_en",)
    assert comparison.missing_baseline_slices == ("corpus_ar",)
    assert comparison.has_regression is True


def test_mrr_mismatch_recomputes_at_common_k_from_rollup_queries() -> None:
    baseline = make_report(
        slices={"overall": make_slice(ks=(1, 3, 5))}
    ).model_copy(
        update={
            "queries": [
                _query_result("en_on_en", doc_rank=2, section_rank=4),
                _query_result("ar_on_ar", doc_rank=None, section_rank=None),
            ]
        }
    )
    candidate = make_report(
        slices={"overall": make_slice(ks=(1, 3))}
    ).model_copy(
        update={
            "queries": [
                _query_result("en_on_en", doc_rank=5, section_rank=2),
                _query_result("ar_on_ar", doc_rank=6, section_rank=6),
            ]
        }
    )

    comparison = compare(baseline, candidate)

    (doc_delta,) = _deltas(
        comparison, "overall", metric="MRR@5", level="doc"
    )
    assert doc_delta.baseline == pytest.approx(0.25)
    assert doc_delta.candidate == pytest.approx(0.1)
    (section_delta,) = _deltas(
        comparison, "overall", metric="MRR@5", level="section"
    )
    assert section_delta.baseline == pytest.approx(0.125)
    assert section_delta.candidate == pytest.approx(0.25)
    assert sum("MRR recomputed at k=5" in warning for warning in comparison.warnings) == 1


def test_mrr_mismatch_without_queries_skips_delta_once() -> None:
    baseline = make_report(slices={"en_on_en": make_slice(ks=(1, 3, 5))})
    candidate = make_report(slices={"en_on_en": make_slice(ks=(1, 3))})

    comparison = compare(baseline, candidate)

    assert not any(delta.metric.startswith("MRR") for delta in comparison.slices[
        "en_on_en"
    ].deltas)
    assert sum("MRR skipped due to mrr_k mismatch" in w for w in comparison.warnings) == 1


def test_disjoint_slices_raise() -> None:
    baseline = make_report(slices={"en_on_en": make_slice()})
    candidate = make_report(slices={"ar_on_ar": make_slice()})

    with pytest.raises(ValueError, match="share no comparable slices"):
        compare(baseline, candidate)


def test_empty_reports_raise() -> None:
    empty = make_report(slices={})

    with pytest.raises(ValueError, match="share no comparable slices"):
        compare(empty, empty)


def test_empty_ks_intersection_raises() -> None:
    baseline = make_report(ks=(1,), slices={"en_on_en": make_slice(ks=(1,))})
    candidate = make_report(ks=(3,), slices={"en_on_en": make_slice(ks=(3,))})

    with pytest.raises(ValueError, match="share no ks"):
        compare(baseline, candidate)


@pytest.mark.parametrize("tolerance", [-0.1, math.inf, math.nan])
def test_invalid_tolerance_raises(tolerance: float) -> None:
    report = make_report()

    with pytest.raises(ValueError, match="tolerance"):
        compare(report, report, tolerance=tolerance)


@pytest.mark.parametrize("tolerance", [True, False])
def test_bool_tolerance_is_rejected(tolerance: bool) -> None:
    report = make_report()

    with pytest.raises(ValueError, match="tolerance"):
        compare(report, report, tolerance=tolerance)


def test_format_report_table_is_readable() -> None:
    output = format_report_table(make_report())

    assert "en_on_en" in output
    assert "overall" in output
    assert "docR@1" in output
    assert "fixed-v0" in output


def test_format_report_table_truncates_full_git_sha() -> None:
    report = make_report().model_copy(update={"git_sha": "a" * 40})

    output = format_report_table(report)

    assert f"git={'a' * 12}" in output
    assert "a" * 40 not in output


def test_format_report_table_omits_missing_chunk_config() -> None:
    output = format_report_table(make_report(chunk_size=None, chunk_overlap=None))

    assert "chunker=fixed-v0" in output
    assert "None/None" not in output


def test_format_report_table_aligns_wide_k_columns() -> None:
    report = make_report(ks=(1, 10), slices={"en_on_en": make_slice(ks=(1, 10))})

    lines = format_report_table(report).splitlines()
    header = next(line for line in lines if line.startswith("slice"))
    header_index = lines.index(header)
    separator = lines[header_index + 1]
    data_row = lines[header_index + 2]

    assert "docR@10" in header
    assert len(separator) == len(header)
    assert len(data_row) == len(header)


def test_format_comparison_table_shows_deltas_and_regressions() -> None:
    baseline = make_report(slices={"en_on_en": make_slice(doc_recall=0.8)})
    candidate = make_report(slices={"en_on_en": make_slice(doc_recall=0.4)})

    output = format_comparison_table(compare(baseline, candidate))

    assert "en_on_en" in output
    assert "Recall@1" in output
    assert "regression: yes" in output
    assert "-0.400" in output
    assert "regression" in output


def test_format_comparison_table_lists_missing_candidate_slices() -> None:
    baseline = make_report(
        slices={"en_on_en": make_slice(), "corpus_en": make_slice()}
    )
    candidate = make_report(slices={"en_on_en": make_slice()})

    output = format_comparison_table(compare(baseline, candidate))

    assert "missing_candidate_slices: corpus_en" in output

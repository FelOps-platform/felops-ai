"""Offline validation of committed live retrieval baselines (Tasks 2.9 & 3.12)."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pytest

from evals.retrieval.dataset import load_eval_cases
from evals.retrieval.metrics import (
    aggregate_slices,
    compute_recall_at_k,
    compute_reciprocal_rank,
)
from evals.retrieval.runner import load_report
from evals.retrieval.schema import SCHEMA_VERSION, EvalReport
from felops.adapters.ingestion.heading_chunker import HeadingAwareChunker
from felops.domain.ingestion import (
    ChunkingConfig,
    IngestionSource,
    SourceType,
)

_BASELINES_DIR = Path(__file__).resolve().parents[3] / "evals" / "baselines"
BASELINE_PATH = _BASELINES_DIR / "retrieval_dense_v0.json"
HEADING_V1_BASELINE_PATH = _BASELINES_DIR / "retrieval_heading_v1.json"


@dataclass(frozen=True)
class _BaselineExpectation:
    name: str
    path: Path
    chunker: str
    en_chunks: int
    ar_chunks: int
    require_headings: bool


_BASELINE_EXPECTATIONS = (
    _BaselineExpectation(
        name="dense-v0",
        path=BASELINE_PATH,
        chunker="fixed-v0",
        en_chunks=12,
        ar_chunks=9,
        require_headings=False,
    ),
    _BaselineExpectation(
        name="heading-v1",
        path=HEADING_V1_BASELINE_PATH,
        chunker="heading-v1",
        en_chunks=27,
        ar_chunks=27,
        require_headings=True,
    ),
)

EXPECTED_SLICE_COUNTS = {
    "en_on_en": 20,
    "ar_on_en": 20,
    "ar_on_ar": 20,
    "en_on_ar": 20,
    "ar_variants_on_ar": 12,
    "ar_variants_on_en": 12,
    "same_language": 40,
    "cross_lingual": 40,
    "corpus_en": 40,
    "corpus_ar": 40,
    "overall": 80,
    "ar_variants": 24,
}


@pytest.fixture(
    scope="module",
    params=_BASELINE_EXPECTATIONS,
    ids=[spec.name for spec in _BASELINE_EXPECTATIONS],
)
def baseline_case(
    request: pytest.FixtureRequest,
) -> tuple[_BaselineExpectation, EvalReport, str]:
    spec: _BaselineExpectation = request.param
    raw = spec.path.read_text(encoding="utf-8")
    return spec, load_report(spec.path), raw


@pytest.fixture(scope="module")
def baseline(baseline_case: tuple[_BaselineExpectation, EvalReport, str]) -> EvalReport:
    return baseline_case[1]


@pytest.fixture(scope="module")
def baseline_raw(baseline_case: tuple[_BaselineExpectation, EvalReport, str]) -> str:
    return baseline_case[2]


def test_baseline_schema_and_suite(baseline: EvalReport) -> None:
    assert baseline.schema_version == SCHEMA_VERSION
    assert baseline.suite == "retrieval"


def test_baseline_generated_at_is_valid_iso8601(baseline: EvalReport) -> None:
    parsed = datetime.fromisoformat(baseline.generated_at)
    assert parsed.tzinfo is not None


def test_baseline_git_sha_is_valid_and_reachable(baseline: EvalReport) -> None:
    assert isinstance(baseline.git_sha, str)
    assert re.fullmatch(r"[0-9a-f]{40}", baseline.git_sha) is not None
    assert baseline.git_dirty is False

    repo_root = BASELINE_PATH.parents[2]
    shallow = subprocess.run(
        ["git", "rev-parse", "--is-shallow-repository"],
        capture_output=True,
        text=True,
        check=False,
        cwd=repo_root,
    )
    if shallow.returncode == 0 and shallow.stdout.strip() == "false":
        cat_file = subprocess.run(
            ["git", "cat-file", "-e", f"{baseline.git_sha}^{{commit}}"],
            capture_output=True,
            text=True,
            check=False,
            cwd=repo_root,
        )
        assert cat_file.returncode == 0
        ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", baseline.git_sha, "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            cwd=repo_root,
        )
        assert ancestor.returncode == 0


def test_baseline_provenance_matches_live_bge_m3(
    baseline_case: tuple[_BaselineExpectation, EvalReport, str],
) -> None:
    spec, baseline, _ = baseline_case
    provenance = baseline.provenance
    assert provenance.embedding_model_id == "BAAI/bge-m3"
    assert provenance.embedding_dim == 1024
    assert provenance.vector_store_mode == "qdrant"
    assert provenance.retriever == "DenseRetriever"
    assert provenance.chunker == spec.chunker
    assert provenance.chunk_size == 1000
    assert provenance.chunk_overlap == 100
    assert provenance.ks == (1, 3, 5)
    assert provenance.section_overlap_threshold == 0.5
    assert provenance.fixtures_root == "fixtures"
    if spec.require_headings:
        if provenance.chunker_identity is not None:
            assert (
                provenance.chunker_identity
                == "heading-v1:size=1000:overlap=100:ctx=1"
            )
        if provenance.include_heading_context is not None:
            assert provenance.include_heading_context is True


def test_baseline_corpus_stats(
    baseline_case: tuple[_BaselineExpectation, EvalReport, str],
) -> None:
    spec, baseline, _ = baseline_case
    corpus_stats = baseline.provenance.corpus_stats
    assert corpus_stats["en"].doc_count == 5
    assert corpus_stats["en"].total_chunks == spec.en_chunks
    assert corpus_stats["ar"].doc_count == 5
    assert corpus_stats["ar"].total_chunks == spec.ar_chunks


def test_baseline_query_count(baseline: EvalReport) -> None:
    assert len(baseline.queries) == 104


def test_baseline_hit_headings_match_chunker(
    baseline_case: tuple[_BaselineExpectation, EvalReport, str],
) -> None:
    spec, baseline, _ = baseline_case
    headings = [
        hit.heading
        for query in baseline.queries
        for hit in query.hits
        if isinstance(hit.heading, str) and hit.heading.strip()
    ]
    if spec.require_headings:
        assert all(
            isinstance(hit.heading, str) and bool(hit.heading.strip())
            for query in baseline.queries
            for hit in query.hits
        )
        assert len(headings) == sum(len(query.hits) for query in baseline.queries)
    else:
        assert headings == []


def test_baseline_matches_fixture_chunks() -> None:
    baseline = load_report(HEADING_V1_BASELINE_PATH)
    provenance = baseline.provenance
    repo_root = Path(__file__).resolve().parents[3]
    corpus, _ = load_eval_cases(repo_root / provenance.fixtures_root)
    chunk_size = provenance.chunk_size or 1000
    chunk_overlap = provenance.chunk_overlap or 0
    include_heading_context = (
        True
        if provenance.include_heading_context is None
        else provenance.include_heading_context
    )
    chunker = HeadingAwareChunker(
        ChunkingConfig(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ),
        include_heading_context=include_heading_context,
    )
    headings_by_doc: dict[str, dict[str, set[str]]] = {"en": {}, "ar": {}}
    for locale in ("en", "ar"):
        actual_counts: dict[str, int] = {}
        for doc_id, doc in corpus[locale].items():
            source = IngestionSource(
                workspace_id=f"baseline-parity-{locale}",
                agent_id="customer_support",
                source_id=doc_id,
                type=SourceType.TEXT,
                name=Path(doc.path).name,
                ref=doc.text,
            )
            chunks = chunker.chunk(
                doc.text,
                source=source,
                content_hash="parity",
            )
            actual_counts[doc_id] = len(chunks)
            headings_by_doc[locale][doc_id] = {
                chunk.heading
                for chunk in chunks
                if isinstance(chunk.heading, str) and chunk.heading.strip()
            }
        assert (
            provenance.corpus_stats[locale].chunks_per_doc
            == actual_counts
        )

    for query in baseline.queries:
        for hit in query.hits:
            if hit.heading is None:
                continue
            assert hit.heading in headings_by_doc[query.corpus][hit.source_id]


@pytest.mark.parametrize(("slice_name", "expected"), EXPECTED_SLICE_COUNTS.items())
def test_baseline_slice_query_counts(
    baseline: EvalReport, slice_name: str, expected: int
) -> None:
    assert baseline.slices[slice_name].query_count == expected


def test_baseline_query_metrics_match_hits(baseline: EvalReport) -> None:
    mrr_k = max(baseline.provenance.ks)
    assert baseline.queries
    for query in baseline.queries:
        doc_flags = [hit.doc_hit for hit in query.hits]
        section_flags = [hit.section_hit for hit in query.hits]

        doc_rank, doc_rr = compute_reciprocal_rank(doc_flags, mrr_k)
        section_rank, section_rr = compute_reciprocal_rank(section_flags, mrr_k)

        assert query.doc_first_rank == doc_rank
        assert query.section_first_rank == section_rank
        assert query.doc_reciprocal_rank == pytest.approx(doc_rr)
        assert query.section_reciprocal_rank == pytest.approx(section_rr)

        for k in baseline.provenance.ks:
            assert query.doc_recall_at_k[k] == pytest.approx(
                compute_recall_at_k(doc_flags, k)
            )
            assert query.section_recall_at_k[k] == pytest.approx(
                compute_recall_at_k(section_flags, k)
            )


def test_baseline_slice_keys_and_aggregation_match_queries(
    baseline: EvalReport,
) -> None:
    assert set(baseline.slices) == set(EXPECTED_SLICE_COUNTS)
    assert (
        aggregate_slices(baseline.queries, baseline.provenance.ks)
        == baseline.slices
    )


def test_baseline_metric_bounds_and_recall_monotonicity(
    baseline: EvalReport,
) -> None:
    for metrics in baseline.slices.values():
        for summary in (metrics.doc, metrics.section):
            assert 0.0 <= summary.mrr <= 1.0
            for value in summary.recall_at_k.values():
                assert 0.0 <= value <= 1.0
            recalls = [summary.recall_at_k[k] for k in (1, 3, 5)]
            assert recalls[0] <= recalls[1] <= recalls[2]


def test_baseline_has_non_trivial_semantic_quality(baseline: EvalReport) -> None:
    assert baseline.slices["same_language"].doc.recall_at_k[5] > 0.5
    assert baseline.slices["same_language"].section.recall_at_k[5] > 0.5


def test_baseline_json_preserves_arabic_utf8(baseline_raw: str) -> None:
    assert "\\u" not in baseline_raw
    assert any("\u0600" <= char <= "\u06ff" for char in baseline_raw)
    # The file is still valid JSON after the raw check.
    assert json.loads(baseline_raw)["suite"] == "retrieval"

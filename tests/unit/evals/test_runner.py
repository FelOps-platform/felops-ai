"""Offline end-to-end tests for the dual-namespace retrieval eval runner."""

from __future__ import annotations

import subprocess
import uuid
from collections import Counter

import pytest
from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient

from evals import run_suite
from evals.retrieval import runner
from evals.retrieval.runner import (
    _REPO_ROOT,
    _current_git_sha,
    _is_git_dirty,
    _RecordingChunker,
    load_report,
    run_retrieval_eval,
    save_report,
)
from evals.retrieval.schema import EvalProvenance, EvalReport, RetrievalEvalConfig
from felops.adapters.ingestion.chunker import FixedSizeChunker
from felops.adapters.ingestion.heading_chunker import HeadingAwareChunker
from felops.adapters.vector import QdrantConfig, QdrantVectorStore
from felops.domain.ingestion import IngestionSource, SourceType, TextChunk
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.workspace import WorkspaceContext
from tests.unit.evals.helpers import (
    LeakingRetriever,
    UnicodeHashEmbeddingModel,
    WrongDimensionEmbeddingModel,
    make_report,
)

EXPECTED_SLICES = {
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


def _store() -> QdrantVectorStore:
    client = AsyncQdrantClient(location=":memory:")
    return QdrantVectorStore(
        QdrantConfig(collection_name=f"eval_test_{uuid.uuid4().hex}"),
        client=client,
    )


@pytest.mark.asyncio
async def test_run_retrieval_eval_end_to_end_offline(tmp_path) -> None:
    store = _store()
    try:
        report = await run_retrieval_eval(UnicodeHashEmbeddingModel(), store)
    finally:
        await store.close()

    provenance = report.provenance
    assert provenance.embedding_model_id == "fake-unicode-bge"
    assert provenance.embedding_dim == 64
    assert provenance.retriever == "DenseRetriever"
    assert provenance.chunker == "heading-v1"
    assert provenance.chunk_size == 1000
    assert provenance.chunk_overlap == 100
    assert provenance.include_heading_context is True
    assert (
        provenance.chunker_identity
        == "heading-v1:size=1000:overlap=100:ctx=1"
    )
    assert provenance.vector_store_mode == "qdrant-memory"

    stats = provenance.corpus_stats
    assert stats["en"].doc_count == 5
    assert stats["en"].total_chunks == 27
    assert stats["ar"].doc_count == 5
    assert stats["ar"].total_chunks == 27
    assert stats["en"].chunks_per_doc == {
        "shipping-delivery": 6,
        "returns-refunds": 7,
        "payments-invoices": 6,
        "warranty-repairs": 3,
        "orders-support": 5,
    }
    assert stats["ar"].chunks_per_doc == {
        "shipping-delivery": 6,
        "returns-refunds": 7,
        "payments-invoices": 6,
        "warranty-repairs": 3,
        "orders-support": 5,
    }
    assert sum(stats["en"].chunks_per_doc.values()) == 27
    assert sum(stats["ar"].chunks_per_doc.values()) == 27

    assert len(report.queries) == 104
    assert Counter(query.slice_name for query in report.queries) == {
        "en_on_en": 20,
        "ar_on_en": 20,
        "ar_variants_on_en": 12,
        "ar_on_ar": 20,
        "en_on_ar": 20,
        "ar_variants_on_ar": 12,
    }
    for name, expected_count in EXPECTED_SLICES.items():
        assert report.slices[name].query_count == expected_count

    for metrics in report.slices.values():
        for summary in (metrics.doc, metrics.section):
            for value in [*summary.recall_at_k.values(), summary.mrr]:
                assert 0.0 <= value <= 1.0

    assert all(query.hits for query in report.queries)
    assert all(
        hit.heading is not None and hit.heading.strip()
        for query in report.queries
        for hit in query.hits
    )
    assert report.slices["same_language"].doc.recall_at_k[5] > 0.5

    path = tmp_path / "report.json"
    saved = save_report(report, path)
    assert saved == path
    raw = path.read_text(encoding="utf-8")
    assert "\\u" not in raw
    assert "كيف" in raw

    assert load_report(path) == report


@pytest.mark.asyncio
async def test_run_retrieval_eval_with_fixed_chunker_stays_backward_compatible() -> None:
    store = _store()
    try:
        report = await run_retrieval_eval(
            UnicodeHashEmbeddingModel(), store, chunker=FixedSizeChunker()
        )
    finally:
        await store.close()

    provenance = report.provenance
    assert provenance.chunker == "fixed-v0"
    assert provenance.chunk_size == 1000
    assert provenance.chunk_overlap == 100
    assert provenance.include_heading_context is None
    assert provenance.chunker_identity == "fixed-v0:size=1000:overlap=100"
    assert provenance.corpus_stats["en"].total_chunks == 12
    assert provenance.corpus_stats["ar"].total_chunks == 9
    assert sum(provenance.corpus_stats["en"].chunks_per_doc.values()) == 12
    assert sum(provenance.corpus_stats["ar"].chunks_per_doc.values()) == 9


@pytest.mark.asyncio
async def test_run_suite_retrieval_and_unknown_suite() -> None:
    store = _store()
    try:
        report = await run_suite(
            "retrieval",
            embedding_model=UnicodeHashEmbeddingModel(),
            vector_store=store,
            vector_store_mode="test-store-mode",
        )
    finally:
        await store.close()

    assert len(report.queries) == 104
    assert report.slices["overall"].query_count == 80
    assert report.provenance.vector_store_mode == "test-store-mode"

    with pytest.raises(ValueError, match="Unknown eval suite"):
        await run_suite("nope")


@pytest.mark.asyncio
async def test_cross_namespace_leakage_raises() -> None:
    store = _store()
    try:
        with pytest.raises(RuntimeError, match="cross-namespace leakage"):
            await run_retrieval_eval(
                UnicodeHashEmbeddingModel(),
                store,
                retriever_factory=LeakingRetriever,
            )
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_failed_ingestion_raises() -> None:
    store = _store()
    try:
        with pytest.raises(RuntimeError, match="ingestion failed") as excinfo:
            await run_retrieval_eval(WrongDimensionEmbeddingModel(), store)
    finally:
        await store.close()

    assert "embed_failed" in str(excinfo.value)
    assert "locale='en'" in str(excinfo.value)


def test_config_rejects_bool_ks_before_coercion() -> None:
    with pytest.raises(ValidationError):
        RetrievalEvalConfig(ks=(True, 3))


def test_provenance_rejects_bool_ks_before_coercion() -> None:
    payload = make_report().provenance.model_dump()
    payload["ks"] = [True, 3]

    with pytest.raises(ValidationError, match="ks values must be positive integers"):
        EvalProvenance.model_validate(payload)


@pytest.mark.parametrize("ks", [(), (0,), (-1, 3), (1, 1), (1, "3")])
def test_config_rejects_invalid_ks(ks: tuple[object, ...]) -> None:
    with pytest.raises(ValidationError):
        RetrievalEvalConfig(ks=ks)


@pytest.mark.parametrize("threshold", [True, False])
def test_config_rejects_bool_overlap_threshold(threshold: bool) -> None:
    with pytest.raises(ValidationError, match="section_overlap_threshold"):
        RetrievalEvalConfig(section_overlap_threshold=threshold)


def test_config_blank_field_names_the_field() -> None:
    with pytest.raises(ValidationError, match="agent_id must not be blank"):
        RetrievalEvalConfig(agent_id="   ")


def test_report_rejects_unknown_schema_version() -> None:
    payload = make_report().model_dump(mode="json")
    payload["schema_version"] = 2

    with pytest.raises(ValidationError, match="schema_version"):
        EvalReport.model_validate(payload)


def test_load_report_wraps_missing_file(tmp_path) -> None:
    with pytest.raises(ValueError, match="failed to load eval report"):
        load_report(tmp_path / "missing.json")


def test_load_report_wraps_invalid_json(tmp_path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError, match="failed to load eval report"):
        load_report(path)


class _FixedIdChunker:
    """Chunker that emits the same id for every document, on purpose."""

    def __init__(self, chunk_id: str = "chk_shared") -> None:
        self.chunk_id = chunk_id
        self.config = FixedSizeChunker().config

    def chunk(
        self,
        text: str,
        *,
        source: IngestionSource,
        content_hash: str,
    ) -> list[TextChunk]:
        return [
            TextChunk(
                id=self.chunk_id,
                text=text,
                chunk_index=0,
                total_chunks=1,
                char_start=0,
                char_end=len(text),
            )
        ]


class _CountingChunker:
    """Count chunker calls to prove ingestion chunks each document once."""

    def __init__(self) -> None:
        self._inner = FixedSizeChunker()
        self.config = self._inner.config
        self.calls: list[str] = []

    def chunk(
        self,
        text: str,
        *,
        source: IngestionSource,
        content_hash: str,
    ) -> list[TextChunk]:
        self.calls.append(source.source_id)
        return self._inner.chunk(text, source=source, content_hash=content_hash)


class _WrongSourceRetriever:
    """Return an allowed chunk id paired with an unindexed source id."""

    def __init__(self, embedding_model: object, vector_store: object) -> None:
        pass

    async def retrieve(
        self, q: object, ctx: WorkspaceContext
    ) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id="chk_shared",
                source_id="not-an-indexed-doc",
                content="forged pair",
            )
        ]


@pytest.mark.asyncio
async def test_ingestion_chunks_each_document_once() -> None:
    store = _store()
    chunker = _CountingChunker()
    try:
        report = await run_retrieval_eval(
            UnicodeHashEmbeddingModel(), store, chunker=chunker
        )
    finally:
        await store.close()

    assert len(chunker.calls) == 10
    expected = Counter()
    for locale in ("en", "ar"):
        expected.update(
            {
                doc_id: 1
                for doc_id in report.provenance.corpus_stats[locale].chunks_per_doc
            }
        )
    assert Counter(chunker.calls) == expected


def test_recording_chunker_scopes_spans_by_locale_and_document() -> None:
    recorder = _RecordingChunker(_FixedIdChunker())
    recorder.set_locale("en")

    def source(doc_id: str) -> IngestionSource:
        return IngestionSource(
            workspace_id="eval-seed-en",
            agent_id="customer_support",
            source_id=doc_id,
            type=SourceType.TEXT,
            name=f"{doc_id}.txt",
            ref="text",
        )

    recorder.chunk("aaa", source=source("doc-a"), content_hash="h")
    recorder.chunk("bbbb", source=source("doc-b"), content_hash="h")
    recorder.set_locale("ar")
    recorder.chunk("cc", source=source("doc-a"), content_hash="h")

    assert recorder.spans[("en", "doc-a", "chk_shared")] == (0, 3)
    assert recorder.spans[("en", "doc-b", "chk_shared")] == (0, 4)
    assert recorder.spans[("ar", "doc-a", "chk_shared")] == (0, 2)


def test_recording_chunker_requires_a_locale() -> None:
    recorder = _RecordingChunker(_FixedIdChunker())
    source = IngestionSource(
        workspace_id="eval-seed-en",
        agent_id="customer_support",
        source_id="doc-a",
        type=SourceType.TEXT,
        name="doc-a.txt",
        ref="text",
    )

    with pytest.raises(RuntimeError, match="locale"):
        recorder.chunk("aaa", source=source, content_hash="h")


@pytest.mark.asyncio
async def test_leakage_check_requires_matching_source_and_chunk_pair() -> None:
    store = _store()
    try:
        with pytest.raises(RuntimeError, match="cross-namespace leakage"):
            await run_retrieval_eval(
                UnicodeHashEmbeddingModel(),
                store,
                chunker=_FixedIdChunker(),
                retriever_factory=_WrongSourceRetriever,
            )
    finally:
        await store.close()


def test_current_git_sha_runs_from_repo_root(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _Completed:
        returncode = 0
        stdout = f"{'a' * 40}\n"

    def _run(*args: object, **kwargs: object) -> _Completed:
        captured["args"] = args
        captured.update(kwargs)
        return _Completed()

    monkeypatch.setattr(subprocess, "run", _run)

    assert _current_git_sha() == "a" * 40
    assert captured["args"] == (["git", "rev-parse", "HEAD"],)
    assert captured["cwd"] == _REPO_ROOT


@pytest.mark.parametrize(
    ("returncode", "stdout", "expected"),
    [(0, " M evals/retrieval/runner.py\n", True), (0, "", False), (1, "", None)],
)
def test_is_git_dirty_reports_worktree_state(
    monkeypatch, returncode: int, stdout: str, expected: bool | None
) -> None:
    captured: dict[str, object] = {}

    class _Completed:
        def __init__(self) -> None:
            self.returncode = returncode
            self.stdout = stdout

    def _run(*args: object, **kwargs: object) -> _Completed:
        captured["args"] = args
        captured.update(kwargs)
        return _Completed()

    monkeypatch.setattr(subprocess, "run", _run)

    assert _is_git_dirty() is expected
    assert captured["args"] == (["git", "status", "--porcelain"],)
    assert captured["cwd"] == _REPO_ROOT
    assert captured["timeout"] == runner._GIT_TIMEOUT_SECONDS


def test_is_git_dirty_returns_none_when_git_cannot_run(monkeypatch) -> None:
    def _run(*args: object, **kwargs: object) -> object:
        raise OSError("git unavailable")

    monkeypatch.setattr(subprocess, "run", _run)

    assert _is_git_dirty() is None


@pytest.mark.asyncio
async def test_run_retrieval_eval_infers_remote_qdrant_mode(monkeypatch) -> None:
    monkeypatch.setattr(
        runner,
        "load_eval_cases",
        lambda _root: ({"en": {}, "ar": {}}, []),
    )
    monkeypatch.setattr(runner, "_current_git_sha", lambda: "a" * 40)
    monkeypatch.setattr(runner, "_is_git_dirty", lambda: False)
    client = AsyncQdrantClient(url="http://localhost:6333")
    store = QdrantVectorStore(
        QdrantConfig(collection_name="eval_remote_mode", url="http://localhost:6333"),
        client=client,
    )
    try:
        report = await run_retrieval_eval(UnicodeHashEmbeddingModel(), store)
    finally:
        await store.close()

    assert report.provenance.vector_store_mode == "qdrant"


def test_report_accepts_legacy_payload_without_git_dirty() -> None:
    payload = make_report().model_dump(mode="json")
    payload.pop("git_dirty")

    report = EvalReport.model_validate(payload)

    assert report.git_dirty is None


def test_report_accepts_legacy_provenance_without_chunker_fields() -> None:
    payload = make_report().model_dump(mode="json")
    payload["provenance"].pop("include_heading_context")
    payload["provenance"].pop("chunker_identity")

    report = EvalReport.model_validate(payload)

    assert report.provenance.include_heading_context is None
    assert report.provenance.chunker_identity is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunker", "chunker_name", "include_ctx", "identity"),
    [
        (
            HeadingAwareChunker(),
            "heading-v1",
            True,
            "heading-v1:size=1000:overlap=100:ctx=1",
        ),
        (
            HeadingAwareChunker(include_heading_context=False),
            "heading-v1",
            False,
            "heading-v1:size=1000:overlap=100:ctx=0",
        ),
        (
            FixedSizeChunker(),
            "fixed-v0",
            None,
            "fixed-v0:size=1000:overlap=100",
        ),
    ],
)
async def test_provenance_records_heading_context_and_chunker_identity(
    monkeypatch,
    chunker: object,
    chunker_name: str,
    include_ctx: bool | None,
    identity: str,
) -> None:
    monkeypatch.setattr(
        runner,
        "load_eval_cases",
        lambda _root: ({"en": {}, "ar": {}}, []),
    )
    monkeypatch.setattr(runner, "_current_git_sha", lambda: "a" * 40)
    monkeypatch.setattr(runner, "_is_git_dirty", lambda: False)
    store = _store()
    try:
        report = await run_retrieval_eval(
            UnicodeHashEmbeddingModel(),
            store,
            chunker=chunker,
        )
    finally:
        await store.close()

    provenance = report.provenance
    assert provenance.chunker == chunker_name
    assert provenance.include_heading_context is include_ctx
    assert provenance.chunker_identity == identity


@pytest.mark.asyncio
async def test_provenance_omits_identity_for_custom_chunker(monkeypatch) -> None:
    monkeypatch.setattr(
        runner,
        "load_eval_cases",
        lambda _root: ({"en": {}, "ar": {}}, []),
    )
    monkeypatch.setattr(runner, "_current_git_sha", lambda: "a" * 40)
    monkeypatch.setattr(runner, "_is_git_dirty", lambda: False)
    store = _store()
    try:
        report = await run_retrieval_eval(
            UnicodeHashEmbeddingModel(),
            store,
            chunker=_FixedIdChunker(),
        )
    finally:
        await store.close()

    provenance = report.provenance
    assert provenance.chunker == "_FixedIdChunker"
    assert provenance.include_heading_context is None
    assert provenance.chunker_identity is None


@pytest.mark.asyncio
async def test_run_suite_forwards_overrides_to_live_eval(monkeypatch) -> None:
    from evals.retrieval import cli

    captured: dict[str, object] = {}

    async def _fake_live(*args: object, **kwargs: object):
        captured.update(kwargs)
        return make_report()

    monkeypatch.setattr(cli, "run_live_eval", _fake_live)
    chunker = object()
    retriever_factory = object()

    report = await run_suite(
        "retrieval",
        chunker=chunker,
        retriever_factory=retriever_factory,
    )

    assert report.suite == "retrieval"
    assert captured["chunker"] is chunker
    assert captured["retriever_factory"] is retriever_factory

"""Dual-namespace retrieval eval runner (Task 2.9, Slice 2).

The runner ingests the English corpus into an English-only workspace namespace
and the Arabic corpus into an Arabic-only workspace namespace through the
production ``IngestionPipeline``, queries every ``EvalQueryCase`` through the
active ``RetrievalStrategy``, enforces strict cross-namespace isolation, and
returns a serializable ``EvalReport``.

Nothing here touches live services directly: the embedding model and vector
store are injected by the caller (the live CLI builds the real TEI + Qdrant
pair, while offline tests inject deterministic fakes).
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from evals.retrieval.dataset import load_eval_cases
from evals.retrieval.metrics import aggregate_slices, score_query
from evals.retrieval.schema import (
    CorpusLocale,
    CorpusStats,
    EvalProvenance,
    EvalReport,
    QueryEvalResult,
    RetrievalEvalConfig,
)
from felops.adapters.ingestion.chunker import CHUNKER_VERSION, FixedSizeChunker
from felops.adapters.ingestion.heading_chunker import (
    HEADING_CHUNKER_VERSION,
    HeadingAwareChunker,
)
from felops.domain.ingestion import (
    IngestionSource,
    IngestionStatus,
    SourceType,
    TextChunk,
)
from felops.domain.retrieval_types import Query
from felops.domain.workspace import WorkspaceContext
from felops.ports.embedding import EmbeddingModel
from felops.ports.ingestion import Chunker
from felops.ports.retrieval import RetrievalStrategy
from felops.ports.vector import VectorStore
from felops.services.ingestion.fingerprint import resolve_chunker_identity
from felops.services.ingestion.pipeline import IngestionPipeline
from felops.services.retrieval.dense import DenseRetriever

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LOCALES: tuple[CorpusLocale, ...] = ("en", "ar")
_GIT_TIMEOUT_SECONDS = 2.0


def _current_git_sha() -> str | None:
    """Return the full HEAD SHA, or ``None`` when git is unavailable."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=_GIT_TIMEOUT_SECONDS,
            cwd=_REPO_ROOT,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    sha = completed.stdout.strip()
    return sha or None


def _is_git_dirty() -> bool | None:
    """Return whether the worktree has changes, or ``None`` when git fails."""
    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
            timeout=_GIT_TIMEOUT_SECONDS,
            cwd=_REPO_ROOT,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return bool(completed.stdout.strip())


class _RecordingChunker:
    """Delegate to a chunker and record the spans of every emitted chunk.

    Recording happens during the single production ingestion pass, so the
    runner never chunks a document twice or risks drifting from what was
    actually indexed.
    """

    def __init__(self, inner: Chunker) -> None:
        self._inner = inner
        self._locale: CorpusLocale | None = None
        self.spans: dict[tuple[CorpusLocale, str, str], tuple[int, int]] = {}
        self.counts: dict[tuple[CorpusLocale, str], int] = {}

    def set_locale(self, locale: CorpusLocale) -> None:
        self._locale = locale

    def chunk(
        self,
        text: str,
        *,
        source: IngestionSource,
        content_hash: str,
    ) -> list[TextChunk]:
        locale = self._locale
        if locale is None:
            raise RuntimeError("recording chunker locale must be set before ingestion")
        chunks = self._inner.chunk(
            text, source=source, content_hash=content_hash
        )
        for chunk in chunks:
            self.spans[(locale, source.source_id, chunk.id)] = (
                chunk.char_start,
                chunk.char_end,
            )
        self.counts[(locale, source.source_id)] = len(chunks)
        return chunks


def _resolve_fixtures_root(cfg: RetrievalEvalConfig) -> Path:
    """Resolve a relative fixtures root against the current dir, then repo root."""
    configured = Path(cfg.fixtures_root)
    if configured.is_absolute() or configured.exists():
        return configured
    return _REPO_ROOT / configured


def _source(
    cfg: RetrievalEvalConfig,
    *,
    locale: CorpusLocale,
    doc_id: str,
    name: str,
    text: str,
) -> IngestionSource:
    return IngestionSource(
        workspace_id=f"{cfg.workspace_prefix}-{locale}",
        agent_id=cfg.agent_id,
        source_id=doc_id,
        type=SourceType.TEXT,
        name=name,
        ref=text,
    )


def _chunker_name(chunker: Chunker) -> str:
    if isinstance(chunker, HeadingAwareChunker):
        return HEADING_CHUNKER_VERSION
    if isinstance(chunker, FixedSizeChunker):
        return CHUNKER_VERSION
    version = getattr(chunker, "version", None)
    if isinstance(version, str) and version.strip():
        return version.strip()
    return type(chunker).__name__


def _chunk_config_value(chunker: Chunker, attribute: str) -> int | None:
    config = getattr(chunker, "config", None)
    if config is None or not hasattr(config, attribute):
        return None
    value = getattr(config, attribute)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _include_heading_context_value(chunker: Chunker) -> bool | None:
    value = getattr(chunker, "include_heading_context", None)
    return value if isinstance(value, bool) else None


def _chunker_identity_value(chunker: Chunker) -> str | None:
    if not isinstance(chunker, (HeadingAwareChunker, FixedSizeChunker)):
        identity = getattr(chunker, "index_identity", None)
        if not (isinstance(identity, str) or callable(identity)):
            return None
    return resolve_chunker_identity(chunker)


def _infer_vector_store_mode(vector_store: VectorStore) -> str:
    """Describe Qdrant local/remote modes without importing its client types."""
    store_type_name = type(vector_store).__name__
    if store_type_name != "QdrantVectorStore":
        return store_type_name

    client = getattr(vector_store, "_client", None)
    if client is None:
        return store_type_name
    client_type_name = type(client).__name__
    init_options = getattr(client, "init_options", {})
    if not isinstance(init_options, dict):
        init_options = {}
    inner_client = getattr(client, "_client", None)
    inner_type_name = type(inner_client).__name__
    if (
        init_options.get("location") == ":memory:"
        or inner_type_name in {"QdrantLocal", "AsyncQdrantLocal"}
    ):
        return "qdrant-memory"
    if (
        client_type_name == "AsyncQdrantClient"
        and (
            bool(init_options.get("url"))
            or inner_type_name in {"QdrantRemote", "AsyncQdrantRemote"}
        )
    ):
        return "qdrant"
    return store_type_name


async def run_retrieval_eval(
    embedding_model: EmbeddingModel,
    vector_store: VectorStore,
    *,
    chunker: Chunker | None = None,
    retriever_factory: (
        Callable[[EmbeddingModel, VectorStore], RetrievalStrategy] | None
    ) = None,
    config: RetrievalEvalConfig | None = None,
    vector_store_mode: str | None = None,
) -> EvalReport:
    """Run the full dual-namespace retrieval eval and return its report.

    ``chunker`` defaults to ``HeadingAwareChunker()``. Callers that run the
    live CLI path (``run_live_eval`` / ``python -m evals.retrieval``) resolve
    the chunker from ``Settings.ingestion.chunking`` before calling here.
    """
    cfg = config if config is not None else RetrievalEvalConfig()
    active_chunker: Chunker = chunker if chunker is not None else HeadingAwareChunker()
    active_retriever_factory = (
        retriever_factory if retriever_factory is not None else DenseRetriever
    )

    fixtures_root = _resolve_fixtures_root(cfg)
    corpus, cases = load_eval_cases(fixtures_root)

    recording_chunker = _RecordingChunker(active_chunker)
    pipeline = IngestionPipeline(
        embedding_model, vector_store, chunker=recording_chunker
    )

    spans_by_locale: dict[
        CorpusLocale, dict[str, dict[str, tuple[int, int]]]
    ] = {"en": {}, "ar": {}}
    allowed_pairs: dict[CorpusLocale, set[tuple[str, str]]] = {"en": set(), "ar": set()}
    corpus_stats: dict[CorpusLocale, CorpusStats] = {}

    for locale in _LOCALES:
        chunks_per_doc: dict[str, int] = {}
        recording_chunker.set_locale(locale)
        for doc_id, doc in corpus[locale].items():
            source = _source(
                cfg,
                locale=locale,
                doc_id=doc_id,
                name=Path(doc.path).name,
                text=doc.text,
            )
            result = await pipeline.ingest(source)
            if result.status is not IngestionStatus.READY:
                raise RuntimeError(
                    f"ingestion failed for locale={locale!r} "
                    f"source_id={result.source_id!r}: error={result.error}"
                )
            chunks_per_doc[doc_id] = recording_chunker.counts.get((locale, doc_id), 0)

        for (span_locale, span_doc_id, chunk_id), span in recording_chunker.spans.items():
            if span_locale != locale:
                continue
            spans_by_locale[locale].setdefault(span_doc_id, {})[chunk_id] = span
            allowed_pairs[locale].add((span_doc_id, chunk_id))

        corpus_stats[locale] = CorpusStats(
            doc_count=len(corpus[locale]),
            total_chunks=sum(chunks_per_doc.values()),
            chunks_per_doc=chunks_per_doc,
        )

    retriever = active_retriever_factory(embedding_model, vector_store)
    max_k = max(cfg.ks)
    query_results: list[QueryEvalResult] = []

    for case in cases:
        workspace_id = f"{cfg.workspace_prefix}-{case.corpus}"
        chunks = await retriever.retrieve(
            Query(text=case.query_text, agent_id=cfg.agent_id, k=max_k),
            WorkspaceContext(workspace_id=workspace_id),
        )

        for chunk in chunks:
            if (chunk.source_id, chunk.chunk_id) not in allowed_pairs[case.corpus]:
                raise RuntimeError(
                    "cross-namespace leakage detected for case "
                    f"{case.case_id!r} in workspace {workspace_id!r}: "
                    f"source_id={chunk.source_id!r} chunk_id={chunk.chunk_id!r}"
                )

        doc_text = corpus[case.corpus][case.gold_doc_id].text
        query_results.append(
            score_query(
                case,
                chunks,
                doc_text=doc_text,
                ks=cfg.ks,
                chunk_spans=spans_by_locale[case.corpus].get(case.gold_doc_id, {}),
                overlap_threshold=cfg.section_overlap_threshold,
            )
        )

    provenance = EvalProvenance(
        embedding_model_id=embedding_model.model_id,
        embedding_dim=embedding_model.dim,
        vector_store_mode=(
            vector_store_mode
            if vector_store_mode is not None
            else _infer_vector_store_mode(vector_store)
        ),
        retriever=type(retriever).__name__,
        chunker=_chunker_name(active_chunker),
        chunk_size=_chunk_config_value(active_chunker, "chunk_size"),
        chunk_overlap=_chunk_config_value(active_chunker, "chunk_overlap"),
        include_heading_context=_include_heading_context_value(active_chunker),
        chunker_identity=_chunker_identity_value(active_chunker),
        ks=cfg.ks,
        section_overlap_threshold=cfg.section_overlap_threshold,
        fixtures_root=cfg.fixtures_root,
        corpus_stats=corpus_stats,
    )
    return EvalReport(
        generated_at=datetime.now(UTC).isoformat(),
        git_sha=await asyncio.to_thread(_current_git_sha),
        git_dirty=await asyncio.to_thread(_is_git_dirty),
        provenance=provenance,
        slices=aggregate_slices(query_results, cfg.ks),
        queries=query_results,
    )


def save_report(report: EvalReport, path: Path) -> Path:
    """Write *report* as UTF-8 JSON (non-ASCII preserved) and return *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False)
    path.write_text(payload + "\n", encoding="utf-8")
    return path


def load_report(path: Path) -> EvalReport:
    """Read a saved report from *path*."""
    try:
        text = path.read_text(encoding="utf-8")
        return EvalReport.model_validate_json(text)
    except (OSError, UnicodeDecodeError, ValidationError) as exc:
        raise ValueError(f"failed to load eval report from {path}: {exc}") from exc

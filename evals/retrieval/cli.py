"""Command-line entrypoint for the retrieval eval harness (Task 2.9, Slice 2).

Usage::

    uv run python -m evals.retrieval
    uv run python -m evals.retrieval --save-baseline evals/baselines/retrieval_dense_v0.json
    uv run python -m evals.retrieval --compare evals/baselines/retrieval_dense_v0.json

Live runs need TEI (``EMBEDDING__URL``) and Qdrant (``VECTOR__URL``), normally
started with ``make up``.  Every run writes into a uniquely named ephemeral
``felops_eval_<hex>`` collection that is deleted in ``finally:``; the shared
``felops_knowledge`` collection is never touched.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import sys
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path

import httpx
from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient

from evals.retrieval.compare import (
    ComparisonReport,
    compare,
    format_comparison_table,
    format_report_table,
)
from evals.retrieval.dataset import DatasetValidationError
from evals.retrieval.metrics import ATOMIC_SLICES, ROLLUP_SLICES
from evals.retrieval.runner import load_report, run_retrieval_eval, save_report
from evals.retrieval.schema import EvalReport, RetrievalEvalConfig
from felops.adapters.embedding.tei import TeiEmbeddingModel
from felops.adapters.ingestion.chunker import FixedSizeChunker
from felops.adapters.ingestion.heading_chunker import HeadingAwareChunker
from felops.adapters.vector.qdrant import QdrantConfig, QdrantVectorStore
from felops.app.settings import Settings
from felops.ports.embedding import EmbeddingError, EmbeddingModel
from felops.ports.ingestion import Chunker
from felops.ports.retrieval import RetrievalStrategy
from felops.ports.vector import VectorStore, VectorStoreError

logger = logging.getLogger(__name__)

_HEALTH_COLLECTION = "__felops_eval_health__"
_LIVE_GUIDANCE = (
    "Start the local stack with `make up` and set EMBEDDING__URL "
    "(e.g. http://localhost:8081) and VECTOR__URL (e.g. http://localhost:6333)."
)


class EvalEnvironmentError(RuntimeError):
    """Raised when a required live eval service is missing or unreachable."""


def build_parser() -> argparse.ArgumentParser:
    """Build the retrieval eval CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m evals.retrieval",
        description="Run the dense retrieval evaluation against live TEI + Qdrant.",
    )
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=(1, 3, 5),
        help="Recall cutoffs to score (default: 1 3 5).",
    )
    parser.add_argument(
        "--fixtures-root",
        default="fixtures",
        help="Fixture root directory (default: fixtures).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the JSON report to this path.",
    )
    parser.add_argument(
        "--save-baseline",
        type=Path,
        default=None,
        help="Write the JSON report to this path (live Qdrant only).",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Compare against a previously saved baseline report.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        help="Regression tolerance for --compare (default: 0.0).",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit 1 when --compare detects a regression.",
    )
    parser.add_argument(
        "--in-memory-qdrant",
        action="store_true",
        help="Use an in-memory Qdrant instance instead of VECTOR__URL.",
    )
    parser.add_argument(
        "--chunker",
        choices=("heading", "fixed"),
        default=None,
        help=(
            "Chunker strategy override "
            "(default: settings.ingestion.chunking.strategy)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the report as JSON instead of a table.",
    )
    return parser


def _resolve_eval_chunker(
    settings: Settings,
    strategy: str | None = None,
) -> Chunker:
    """Build the eval chunker from ``Settings.ingestion.chunking``.

    ``strategy`` overrides only the configured strategy; chunk size, overlap,
    and ``include_heading_context`` always come from settings.
    """
    chunking = settings.ingestion.chunking
    config = chunking.to_chunking_config()
    selected = strategy if strategy is not None else chunking.strategy
    if selected == "fixed":
        return FixedSizeChunker(config)
    if selected == "heading":
        return HeadingAwareChunker(
            config,
            include_heading_context=chunking.include_heading_context,
        )
    raise ValueError(f"Unknown eval chunker: {selected!r}")


async def _probe_tei(url: str, *, timeout: float = 5.0) -> None:
    """Fail fast when TEI does not answer ``GET /health`` with a 2xx."""
    health_url = f"{url.rstrip('/')}/health"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(health_url)
    except httpx.HTTPError as exc:
        raise EvalEnvironmentError(
            f"TEI is not reachable at {health_url}: {type(exc).__name__}. "
            f"{_LIVE_GUIDANCE}"
        ) from exc
    if not 200 <= response.status_code < 300:
        raise EvalEnvironmentError(
            f"TEI health check failed at {health_url} "
            f"(status={response.status_code}). {_LIVE_GUIDANCE}"
        )


async def run_live_eval(
    config: RetrievalEvalConfig | None = None,
    *,
    in_memory_qdrant: bool = False,
    settings: Settings | None = None,
    chunker: Chunker | None = None,
    retriever_factory: (
        Callable[[EmbeddingModel, VectorStore], RetrievalStrategy] | None
    ) = None,
) -> EvalReport:
    """Build live TEI + Qdrant adapters, run the eval, and clean up safely.

    When ``chunker`` is omitted, it is resolved from
    ``Settings.ingestion.chunking`` so the eval matches production defaults.
    """
    resolved_settings = settings if settings is not None else Settings()
    active_chunker = (
        chunker
        if chunker is not None
        else _resolve_eval_chunker(resolved_settings)
    )

    embedding_url = resolved_settings.embedding.url
    if not embedding_url:
        raise EvalEnvironmentError(
            "EMBEDDING__URL is not set; cannot reach TEI. " + _LIVE_GUIDANCE
        )
    if not in_memory_qdrant and not resolved_settings.vector.url:
        raise EvalEnvironmentError(
            "VECTOR__URL is not set; cannot reach Qdrant. " + _LIVE_GUIDANCE
        )
    await _probe_tei(embedding_url, timeout=resolved_settings.embedding.timeout)

    qdrant_client: AsyncQdrantClient | None = None
    vector_store: QdrantVectorStore | None = None
    embedding_model: TeiEmbeddingModel | None = None
    collection_name: str | None = None
    collection_owned = False
    vector_store_mode: str

    try:
        if in_memory_qdrant:
            collection_name = f"felops_eval_{uuid.uuid4().hex[:12]}"
            qdrant_client = AsyncQdrantClient(location=":memory:")
            vector_store = QdrantVectorStore(
                QdrantConfig(collection_name=collection_name),
                client=qdrant_client,
            )
            vector_store_mode = "qdrant-memory"
        else:
            qdrant_cfg = resolved_settings.vector.to_qdrant_config()
            qdrant_client = AsyncQdrantClient(
                url=qdrant_cfg.url,
                api_key=qdrant_cfg.api_key,
                timeout=qdrant_cfg.timeout,
            )
            try:
                await qdrant_client.collection_exists(_HEALTH_COLLECTION)
            except Exception as exc:  # pragma: no cover - depends on external service
                raise EvalEnvironmentError(
                    f"Qdrant is not reachable at {qdrant_cfg.url}: "
                    f"{type(exc).__name__}. {_LIVE_GUIDANCE}"
                ) from exc
            for _ in range(5):
                candidate_name = f"felops_eval_{uuid.uuid4().hex[:12]}"
                try:
                    exists = await qdrant_client.collection_exists(candidate_name)
                except Exception as exc:  # pragma: no cover - external service failure
                    raise EvalEnvironmentError(
                        f"Qdrant is not reachable at {qdrant_cfg.url}: "
                        f"{type(exc).__name__}. {_LIVE_GUIDANCE}"
                    ) from exc
                if not exists:
                    collection_name = candidate_name
                    collection_owned = True
                    break
            if not collection_owned:
                raise EvalEnvironmentError(
                    "could not allocate an unused ephemeral Qdrant collection name"
                )
            vector_store = QdrantVectorStore(
                QdrantConfig(
                    collection_name=collection_name,
                    url=qdrant_cfg.url,
                    api_key=qdrant_cfg.api_key,
                    timeout=qdrant_cfg.timeout,
                    distance=qdrant_cfg.distance,
                ),
                client=qdrant_client,
            )
            vector_store_mode = "qdrant"

        embedding_model = TeiEmbeddingModel(resolved_settings.embedding.to_tei_config())
        return await run_retrieval_eval(
            embedding_model,
            vector_store,
            chunker=active_chunker,
            retriever_factory=retriever_factory,
            config=config,
            vector_store_mode=vector_store_mode,
        )
    finally:
        try:
            if (
                qdrant_client is not None
                and collection_name is not None
                and collection_owned
                and not in_memory_qdrant
            ):
                try:
                    if await qdrant_client.collection_exists(collection_name):
                        await qdrant_client.delete_collection(collection_name)
                except Exception as exc:
                    # Cleanup is best-effort; never mask the run outcome.
                    logger.warning(
                        "failed to delete ephemeral Qdrant collection %s: %s",
                        collection_name,
                        exc,
                    )
        finally:
            try:
                if embedding_model is not None:
                    await embedding_model.close()
            finally:
                if vector_store is not None:
                    await vector_store.close()
                elif qdrant_client is not None:
                    await qdrant_client.close()


def _validate_cli(args: argparse.Namespace) -> RetrievalEvalConfig:
    if args.save_baseline is not None and args.in_memory_qdrant:
        raise ValueError(
            "--save-baseline requires live Qdrant and cannot be combined with "
            "--in-memory-qdrant"
        )
    if args.fail_on_regression and args.compare is None:
        raise ValueError("--fail-on-regression requires --compare")
    if isinstance(args.tolerance, bool) or not math.isfinite(args.tolerance):
        raise ValueError("--tolerance must be finite and non-negative")
    if args.tolerance < 0.0:
        raise ValueError("--tolerance must be finite and non-negative")
    return RetrievalEvalConfig(ks=tuple(args.k), fixtures_root=args.fixtures_root)


def _print_output(report: EvalReport, output_json: bool) -> None:
    if output_json:
        print(report.model_dump_json(indent=2))
    else:
        print(format_report_table(report))


def _print_comparison(
    report: EvalReport,
    comparison: ComparisonReport,
    output_json: bool,
) -> None:
    if output_json:
        payload = {
            "report": report.model_dump(mode="json"),
            "comparison": comparison.model_dump(mode="json"),
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(format_report_table(report))
        print()
        print(format_comparison_table(comparison))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the retrieval eval CLI and return a process exit code."""
    args = build_parser().parse_args(argv)

    try:
        config = _validate_cli(args)
    except (ValueError, ValidationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    baseline: EvalReport | None = None
    if args.compare is not None:
        try:
            baseline = load_report(args.compare)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if not set(baseline.provenance.ks) & set(config.ks):
            print(
                "error: baseline and candidate ks values do not overlap",
                file=sys.stderr,
            )
            return 2
        if not set(baseline.slices) & set((*ATOMIC_SLICES, *ROLLUP_SLICES)):
            print(
                "error: baseline and candidate slices do not overlap",
                file=sys.stderr,
            )
            return 2

    try:
        resolved_settings = Settings()
        report = asyncio.run(
            run_live_eval(
                config,
                in_memory_qdrant=args.in_memory_qdrant,
                settings=resolved_settings,
                chunker=_resolve_eval_chunker(
                    resolved_settings,
                    args.chunker,
                ),
            )
        )

        if args.output is not None:
            save_report(report, args.output)
        if args.save_baseline is not None:
            save_report(report, args.save_baseline)

        comparison: ComparisonReport | None = None
        if baseline is not None:
            comparison = compare(
                baseline,
                report,
                tolerance=args.tolerance,
            )

        if comparison is None:
            _print_output(report, args.json)
        else:
            _print_comparison(report, comparison, args.json)

        if (
            comparison is not None
            and args.fail_on_regression
            and comparison.has_regression
        ):
            return 1
        return 0
    except (
        EvalEnvironmentError,
        DatasetValidationError,
        ValueError,
        OSError,
        EmbeddingError,
        VectorStoreError,
        RuntimeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover - exercised through __main__
    raise SystemExit(main())

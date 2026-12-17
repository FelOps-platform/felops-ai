"""Opt-in live retrieval eval against real TEI (BGE-M3) and Qdrant (Task 2.9)."""

from __future__ import annotations

import os

import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from evals.retrieval.cli import run_live_eval
from felops.app.settings import Settings

pytestmark = pytest.mark.skipif(
    not (os.getenv("EMBEDDING__URL") and os.getenv("VECTOR__URL")),
    reason="EMBEDDING__URL and VECTOR__URL are required for live retrieval eval",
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


async def _eval_collections(client: AsyncQdrantClient) -> set[str]:
    collections = await client.get_collections()
    return {
        collection.name
        for collection in collections.collections
        if collection.name.startswith("felops_eval_")
    }


@pytest.mark.asyncio
async def test_live_retrieval_eval_end_to_end() -> None:
    settings = Settings()

    embedding_url = settings.embedding.url
    assert embedding_url is not None
    qdrant_cfg = settings.vector.to_qdrant_config()
    assert qdrant_cfg.url is not None

    async with httpx.AsyncClient(timeout=5.0) as http:
        try:
            response = await http.get(f"{embedding_url.rstrip('/')}/health")
        except httpx.HTTPError as exc:  # pragma: no cover - external service
            pytest.skip(f"TEI is not reachable at {embedding_url}: {exc}")
        if not 200 <= response.status_code < 300:  # pragma: no cover - external service
            pytest.skip(
                f"TEI health check failed at {embedding_url}: "
                f"{response.status_code}"
            )

    probe = AsyncQdrantClient(
        url=qdrant_cfg.url,
        api_key=qdrant_cfg.api_key,
        timeout=qdrant_cfg.timeout,
    )
    try:
        try:
            before = await _eval_collections(probe)
        except Exception as exc:  # pragma: no cover - external service
            pytest.skip(f"Qdrant is not reachable at {qdrant_cfg.url}: {exc}")

        report = await run_live_eval(settings=settings)

        after = await _eval_collections(probe)
    finally:
        await probe.close()

    assert report.provenance.vector_store_mode == "qdrant"
    assert report.provenance.embedding_dim == 1024
    assert report.provenance.chunker == "heading-v1"
    assert len(report.queries) == 104
    assert all(
        hit.heading is not None and hit.heading.strip()
        for query in report.queries
        for hit in query.hits
    )

    for name, expected_count in EXPECTED_SLICE_COUNTS.items():
        assert report.slices[name].query_count == expected_count

    for metrics in report.slices.values():
        for summary in (metrics.doc, metrics.section):
            for value in [*summary.recall_at_k.values(), summary.mrr]:
                assert 0.0 <= value <= 1.0

    assert not (after - before)

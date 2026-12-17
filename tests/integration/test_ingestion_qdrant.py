"""Offline and optional live integration coverage for ingestion into Qdrant."""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from qdrant_client import AsyncQdrantClient, models

from felops.adapters.embedding import TeiEmbeddingModel
from felops.adapters.ingestion.chunker import FixedSizeChunker
from felops.adapters.ingestion.heading_chunker import HeadingAwareChunker
from felops.adapters.vector import QdrantConfig, QdrantVectorStore
from felops.app.settings import Settings
from felops.domain.ingestion import ChunkingConfig, IngestionSource, IngestionStatus, SourceType
from felops.domain.retrieval_types import Filter, HybridQuery, Query
from felops.domain.workspace import NameSpace, WorkspaceContext
from felops.services.ingestion import IngestionPipeline
from felops.services.retrieval.dense import DenseRetriever
from tests.fakes.retrieval import FakeEmbeddingModel

ROOT = Path(__file__).resolve().parents[2]
REQUIRED_PAYLOAD = {
    "workspace_id",
    "agent_id",
    "source_id",
    "content_hash",
    "model_id",
    "chunk_index",
    "total_chunks",
    "char_start",
    "char_end",
    "text",
}


class _FixtureTextFetcher:
    async def fetch(self, ref: str) -> bytes:
        return Path(ref).read_bytes()


def _source(
    locale: str, *, source_id: str | None = None, workspace: str = "demo"
) -> IngestionSource:
    if locale == "en":
        path = ROOT / "fixtures/kb/en/shipping-delivery.txt"
        source_type = SourceType.TEXT
        ref = path.read_text(encoding="utf-8")
    else:
        path = ROOT / "fixtures/kb/ar/shipping-delivery.ar.txt"
        source_type = SourceType.TXT
        ref = str(path)
    return IngestionSource(
        workspace_id=workspace,
        agent_id="support",
        source_id=source_id or f"shipping-{locale}",
        type=source_type,
        name=path.name,
        ref=ref,
    )


def _pipeline(store: QdrantVectorStore) -> IngestionPipeline:
    return IngestionPipeline(
        FakeEmbeddingModel(dim=16),
        store,
        text_fetcher=_FixtureTextFetcher(),
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=240, chunk_overlap=30)),
    )


async def _count(client: AsyncQdrantClient, collection: str) -> int:
    return int((await client.count(collection_name=collection, exact=True)).count)


@pytest.mark.asyncio
async def test_ingestion_of_bilingual_fixtures_searches_and_is_idempotent() -> None:
    client = AsyncQdrantClient(location=":memory:")
    collection = f"ingestion_{uuid.uuid4().hex}"
    store = QdrantVectorStore(QdrantConfig(collection_name=collection), client=client)
    pipeline = _pipeline(store)
    try:
        for locale in ("en", "ar"):
            source = _source(locale)
            result = await pipeline.ingest(source)
            assert result.status is IngestionStatus.READY
            assert result.chunks > 0
            namespace = NameSpace(
                workspace_id=source.workspace_id,
                agent_id=source.agent_id,
                source_id=source.source_id,
            )
            points, _ = await client.scroll(
                collection_name=collection,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="workspace_id",
                            match=models.MatchValue(value=namespace.workspace_id),
                        ),
                        models.FieldCondition(
                            key="agent_id",
                            match=models.MatchValue(value=namespace.agent_id),
                        ),
                        models.FieldCondition(
                            key="source_id",
                            match=models.MatchValue(value=namespace.source_id),
                        ),
                    ]
                ),
                limit=100,
                with_payload=True,
                with_vectors=False,
            )
            assert len(points) == result.chunks
            for point in points:
                payload = point.payload or {}
                assert REQUIRED_PAYLOAD <= payload.keys()
                assert payload["text"].strip()
                assert payload["workspace_id"] == namespace.workspace_id
                assert payload["agent_id"] == namespace.agent_id
                assert payload["source_id"] == namespace.source_id
                assert payload["content_hash"] == result.content_hash
                assert payload["model_id"] == "fake-bge-m3"
                assert isinstance(payload["chunk_index"], int)
                assert isinstance(payload["total_chunks"], int)
                assert isinstance(payload["char_start"], int)
                assert isinstance(payload["char_end"], int)

            # Searching with an indexed chunk's own deterministic embedding must return it.
            chunk_text = str(points[0].payload["text"])
            model = pipeline.embedding_model
            query = HybridQuery(text=chunk_text, vector=await model.embed_query(chunk_text))
            hits = await store.search(namespace, query, k=5)
            assert hits
            assert any(hit.payload["text"] == chunk_text for hit in hits)

            before = await _count(client, collection)
            repeated = await pipeline.ingest(source)
            assert repeated.status is IngestionStatus.READY
            assert await _count(client, collection) == before
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_reingest_same_source_id_replaces_old_chunks_in_qdrant() -> None:
    client = AsyncQdrantClient(location=":memory:")
    collection = f"ingestion_{uuid.uuid4().hex}"
    store = QdrantVectorStore(QdrantConfig(collection_name=collection), client=client)
    pipeline = _pipeline(store)
    initial = IngestionSource(
        workspace_id="demo",
        agent_id="support",
        source_id="updated-policy",
        type=SourceType.TEXT,
        name="policy.txt",
        ref="Old policy content. " * 100,
    )
    changed = initial.model_copy(update={"ref": "New policy content, now shorter."})
    try:
        first = await pipeline.ingest(initial)
        assert first.status is IngestionStatus.READY
        assert await _count(client, collection) == first.chunks

        second = await pipeline.ingest(changed)
        assert second.status is IngestionStatus.READY
        assert second.chunks < first.chunks
        assert await _count(client, collection) == second.chunks

        points, _ = await client.scroll(
            collection_name=collection,
            limit=100,
            with_payload=True,
            with_vectors=False,
        )
        assert len(points) == second.chunks
        assert {point.payload["content_hash"] for point in points if point.payload} == {
            second.content_hash
        }
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_ingestion_delete_is_scoped_to_workspace_agent_and_source() -> None:
    client = AsyncQdrantClient(location=":memory:")
    collection = f"ingestion_{uuid.uuid4().hex}"
    store = QdrantVectorStore(QdrantConfig(collection_name=collection), client=client)
    pipeline = _pipeline(store)
    try:
        sources = [
            _source("en", source_id="target", workspace="workspace-a"),
            _source("en", source_id="other-source", workspace="workspace-a"),
            _source("en", source_id="target", workspace="workspace-b"),
            IngestionSource(
                workspace_id="workspace-a",
                agent_id="other-agent",
                source_id="target",
                type=SourceType.TEXT,
                name="other agent",
                ref=_source("en").ref,
            ),
        ]
        results = [await pipeline.ingest(source) for source in sources]
        assert all(result.status is IngestionStatus.READY for result in results)
        before = await _count(client, collection)
        ns = NameSpace(workspace_id="workspace-a", agent_id="support", source_id="target")

        assert await store.delete(ns, Filter()) == results[0].chunks
        assert await _count(client, collection) == before - results[0].chunks
        for source in sources[1:]:
            other_ns = NameSpace(
                workspace_id=source.workspace_id,
                agent_id=source.agent_id,
                source_id=source.source_id,
            )
            query_text = _source("en").ref[:240]
            query = HybridQuery(
                text=query_text,
                vector=await pipeline.embedding_model.embed_query(query_text),
            )
            assert await store.search(other_ns, query, k=1)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_heading_metadata_round_trips_from_qdrant_into_dense_citations() -> None:
    client = AsyncQdrantClient(location=":memory:")
    collection = f"ingestion_{uuid.uuid4().hex}"
    store = QdrantVectorStore(QdrantConfig(collection_name=collection), client=client)
    pipeline = IngestionPipeline(
        FakeEmbeddingModel(dim=16),
        store,
        text_fetcher=_FixtureTextFetcher(),
        chunker=HeadingAwareChunker(ChunkingConfig(chunk_size=240, chunk_overlap=30)),
    )
    source = _source("en", source_id="heading-roundtrip")
    try:
        result = await pipeline.ingest(source)
        assert result.status is IngestionStatus.READY
        assert result.chunks > 1

        points, _ = await client.scroll(
            collection_name=collection,
            limit=100,
            with_payload=True,
            with_vectors=False,
        )
        payloads = [point.payload or {} for point in points]
        heading_payloads = [payload for payload in payloads if "heading_path" in payload]
        assert heading_payloads
        heading_paths = [tuple(payload["heading_path"]) for payload in heading_payloads]
        assert ("Shipping & Delivery Policy", "Shipping fees") in heading_paths

        sample = heading_payloads[0]
        retriever = DenseRetriever(pipeline.embedding_model, store)
        chunks = await retriever.retrieve(
            Query(
                text=str(sample["text"]),
                agent_id=source.agent_id,
                source_id=source.source_id,
                k=50,
            ),
            WorkspaceContext(workspace_id=source.workspace_id),
        )
        matched = next(chunk for chunk in chunks if chunk.content == sample["text"])
        assert matched.metadata["heading"] == sample["heading"]
        assert matched.metadata["heading_path"] == sample["heading_path"]
        assert matched.metadata["source_name"] == source.name
        assert "text" not in matched.metadata
        assert "source_id" not in matched.metadata
    finally:
        await store.close()


@pytest.mark.skipif(
    not os.getenv("VECTOR__URL"),
    reason="VECTOR__URL is not set; start Qdrant with `make up`",
)
class TestIngestionQdrantLive:
    @pytest_asyncio.fixture
    async def pipeline_and_source(
        self,
    ) -> AsyncIterator[tuple[IngestionPipeline, QdrantVectorStore, IngestionSource]]:
        qdrant_cfg = Settings().vector.to_qdrant_config()
        client = AsyncQdrantClient(
            url=qdrant_cfg.url,
            api_key=qdrant_cfg.api_key,
            timeout=qdrant_cfg.timeout,
        )
        try:
            await client.collection_exists("__felops_health__")
        except Exception as exc:  # pragma: no cover - depends on external service
            await client.close()
            pytest.skip(f"Qdrant is not reachable at {qdrant_cfg.url}: {exc}")
        collection = f"felops_test_{uuid.uuid4().hex}"
        store = QdrantVectorStore(
            QdrantConfig(
                collection_name=collection,
                url=qdrant_cfg.url,
                api_key=qdrant_cfg.api_key,
                timeout=qdrant_cfg.timeout,
                distance=qdrant_cfg.distance,
            ),
            client=client,
        )
        try:
            yield _pipeline(store), store, _source("en", source_id=f"live-{uuid.uuid4().hex}")
        finally:
            try:
                if await client.collection_exists(collection):
                    await client.delete_collection(collection)
            finally:
                await store.close()

    @pytest.mark.asyncio
    async def test_fixture_ingests_and_searches_on_live_qdrant(self, pipeline_and_source) -> None:
        pipeline, store, source = pipeline_and_source
        result = await pipeline.ingest(source)
        assert result.status is IngestionStatus.READY
        ns = NameSpace(
            workspace_id=source.workspace_id,
            agent_id=source.agent_id,
            source_id=source.source_id,
        )
        text = source.ref[:240]
        query = HybridQuery(text=text, vector=await pipeline.embedding_model.embed_query(text))
        assert await store.search(ns, query, k=3)


@pytest.mark.skipif(
    not (os.getenv("EMBEDDING__URL") and os.getenv("VECTOR__URL")),
    reason="EMBEDDING__URL and VECTOR__URL are required for live ingestion",
)
class TestIngestionFullLive:
    @pytest.mark.asyncio
    async def test_real_tei_and_qdrant_ingest_bilingual_fixtures(self) -> None:
        settings = Settings()
        collection = f"felops_test_{uuid.uuid4().hex}"
        client = AsyncQdrantClient(url=os.environ["VECTOR__URL"], timeout=10)
        embedding = TeiEmbeddingModel(settings.embedding.to_tei_config())
        store: QdrantVectorStore | None = None
        try:
            try:
                await client.collection_exists("__felops_health__")
            except Exception as exc:  # pragma: no cover - depends on external service
                pytest.skip(f"Qdrant is not reachable at {os.environ['VECTOR__URL']}: {exc}")

            qdrant_config = settings.vector.to_qdrant_config()
            store = QdrantVectorStore(
                QdrantConfig(
                    collection_name=collection,
                    url=qdrant_config.url,
                    api_key=qdrant_config.api_key,
                    timeout=qdrant_config.timeout,
                    distance=qdrant_config.distance,
                ),
                client=client,
            )
            pipeline = IngestionPipeline(
                embedding,
                store,
                text_fetcher=_FixtureTextFetcher(),
                chunker=FixedSizeChunker(ChunkingConfig(chunk_size=240, chunk_overlap=30)),
            )

            for locale, query_text in (
                ("en", "How can I track my order?"),
                ("ar", "كيف يمكنني تتبع طلبي؟"),
            ):
                source = _source(
                    locale,
                    source_id=f"live-{locale}-{uuid.uuid4().hex}",
                    workspace=f"live-{uuid.uuid4().hex}",
                )
                result = await pipeline.ingest(source)
                assert result.status is IngestionStatus.READY
                assert result.chunks > 0
                namespace = NameSpace(
                    workspace_id=source.workspace_id,
                    agent_id=source.agent_id,
                    source_id=source.source_id,
                )
                query = HybridQuery(
                    text=query_text,
                    vector=await embedding.embed_query(query_text),
                )
                hits = await store.search(namespace, query, k=3)
                assert hits
                assert all(hit.payload["source_id"] == source.source_id for hit in hits)
        finally:
            try:
                if await client.collection_exists(collection):
                    await client.delete_collection(collection)
            finally:
                try:
                    await embedding.close()
                finally:
                    if store is not None:
                        await store.close()
                    else:
                        await client.close()

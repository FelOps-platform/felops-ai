"""Unit tests for `services/retrieval/dense.py` (task 1.4)."""

from __future__ import annotations

from typing import Any

import pytest

from felops.domain.retrieval_types import Filter, Hit, HybridQuery, Query, Vector, VectorItem
from felops.domain.workspace import NameSpace, WorkspaceContext
from felops.ports.embedding import EmbeddingModel
from felops.ports.retrieval import RetrievalStrategy
from felops.ports.vector import VectorStore
from felops.services.retrieval import DenseRetriever

_CTX = WorkspaceContext(workspace_id="ws-1")


class StubEmbedding:
    """Records query embeddings and returns a fixed vector."""

    model_id = "stub"
    dim = 3

    def __init__(self, vector: Vector | None = None, error: Exception | None = None) -> None:
        self.vector = vector or Vector(dense=[0.1, 0.2, 0.3])
        self.error = error
        self.queries: list[str] = []

    async def embed_documents(self, texts: list[str]) -> list[Vector]:
        return [self.vector for _ in texts]

    async def embed_query(self, text: str) -> Vector:
        self.queries.append(text)
        if self.error is not None:
            raise self.error
        return self.vector


class StubStore:
    """Records searches and returns configured hits."""

    def __init__(
        self,
        hits: list[Hit] | None = None,
        error: Exception | None = None,
        hits_by_limit: dict[int, list[Hit]] | None = None,
    ) -> None:
        self.hits = hits or []
        self.error = error
        self.hits_by_limit = hits_by_limit or {}
        self.calls: list[tuple[NameSpace, HybridQuery, int]] = []

    async def upsert(self, ns: NameSpace, items: list[VectorItem]) -> None:  # pragma: no cover
        raise NotImplementedError

    async def search(self, ns: NameSpace, q: HybridQuery, k: int) -> list[Hit]:
        self.calls.append((ns, q, k))
        if self.error is not None:
            raise self.error
        return self.hits_by_limit.get(k, self.hits)

    async def delete(self, ns: NameSpace, flt: Filter) -> int:  # pragma: no cover
        raise NotImplementedError


def _hit(item_id: str = "chunk-1", score: float = 0.9, **payload: Any) -> Hit:
    return Hit(
        id=item_id,
        score=score,
        payload={
            "text": "Standard delivery costs AED 25.",
            "source_id": "shipping-delivery",
            "source_name": "shipping-delivery.txt",
            "chunk_index": 2,
            **payload,
        },
    )


def _retriever(
    hits: list[Hit] | None = None,
    *,
    store_error: Exception | None = None,
    embedding_error: Exception | None = None,
) -> tuple[DenseRetriever, StubEmbedding, StubStore]:
    embedding = StubEmbedding(error=embedding_error)
    store = StubStore(hits=hits, error=store_error)
    return DenseRetriever(embedding, store), embedding, store


def _retriever_with_pages(
    hits_by_limit: dict[int, list[Hit]],
) -> tuple[DenseRetriever, StubEmbedding, StubStore]:
    embedding = StubEmbedding()
    store = StubStore(hits_by_limit=hits_by_limit)
    return DenseRetriever(embedding, store), embedding, store


def test_satisfies_retrieval_strategy_port() -> None:
    retriever, _, _ = _retriever()
    strategy: RetrievalStrategy = retriever
    assert isinstance(strategy, RetrievalStrategy)


@pytest.mark.asyncio
async def test_embeds_the_query_once_and_searches_the_agent_namespace() -> None:
    retriever, embedding, store = _retriever()

    await retriever.retrieve(Query(text="delivery cost", agent_id="ag-1"), _CTX)

    assert embedding.queries == ["delivery cost"]
    assert len(store.calls) == 1
    ns, query, k = store.calls[0]
    assert ns == NameSpace(workspace_id="ws-1", agent_id="ag-1", source_id=None)
    assert query.text == "delivery cost"
    assert query.vector == embedding.vector
    assert k == 8


@pytest.mark.asyncio
async def test_narrows_to_one_source_when_given() -> None:
    retriever, _, store = _retriever()

    await retriever.retrieve(
        Query(text="delivery", agent_id="ag-1", source_id="shipping-delivery", k=3),
        _CTX,
    )

    ns, _, k = store.calls[0]
    assert ns.source_id == "shipping-delivery"
    assert k == 3


@pytest.mark.asyncio
async def test_passes_the_payload_filter_through() -> None:
    retriever, _, store = _retriever()
    flt = Filter(must=[{"key": "language", "match": {"value": "en"}}])

    await retriever.retrieve(Query(text="delivery", agent_id="ag-1", filter=flt), _CTX)

    assert store.calls[0][1].filter == flt


@pytest.mark.asyncio
async def test_maps_hits_to_citations() -> None:
    retriever, _, _ = _retriever(hits=[_hit()])

    chunks = await retriever.retrieve(Query(text="delivery", agent_id="ag-1"), _CTX)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == "chunk-1"
    assert chunk.source_id == "shipping-delivery"
    assert chunk.content == "Standard delivery costs AED 25."
    assert chunk.score == 0.9
    assert chunk.metadata == {
        "source_name": "shipping-delivery.txt",
        "chunk_index": 2,
    }


@pytest.mark.asyncio
async def test_citation_metadata_excludes_internal_and_content_fields() -> None:
    hit = Hit(
        id="chunk-1",
        score=0.9,
        payload={
            "text": "body",
            "source_id": "source-1",
            "agent_id": "agent-1",
            "workspace_id": "workspace-1",
            "source_type": "document",
            "source_name": "guide.txt",
            "chunk_index": 3,
            "total_chunks": 7,
            "char_start": 120,
            "char_end": 150,
            "content_hash": "hash-1",
            "model_id": "model-1",
            "_felops_item_id": "item-1",
        },
    )
    retriever, _, _ = _retriever(hits=[hit])

    chunks = await retriever.retrieve(Query(text="q", agent_id="ag-1"), _CTX)

    assert len(chunks) == 1
    assert chunks[0].metadata == {
        "source_name": "guide.txt",
        "chunk_index": 3,
        "total_chunks": 7,
    }


@pytest.mark.asyncio
async def test_citation_metadata_allows_partial_or_empty_allowlisted_fields() -> None:
    partial = Hit(
        id="partial",
        score=0.9,
        payload={"text": "body", "source_id": "source-1", "chunk_index": 4},
    )
    empty = Hit(
        id="empty",
        score=0.8,
        payload={"text": "body", "source_id": "source-2"},
    )
    retriever, _, _ = _retriever(hits=[partial, empty])

    chunks = await retriever.retrieve(Query(text="q", agent_id="ag-1", k=2), _CTX)

    assert [chunk.metadata for chunk in chunks] == [{"chunk_index": 4}, {}]


@pytest.mark.asyncio
async def test_falls_back_to_the_namespace_source_id() -> None:
    hit = Hit(id="c", score=1.0, payload={"text": "body"})
    retriever, _, _ = _retriever(hits=[hit])

    chunks = await retriever.retrieve(
        Query(text="q", agent_id="ag-1", source_id="src-1"), _CTX
    )

    assert chunks[0].source_id == "src-1"


@pytest.mark.asyncio
async def test_orders_by_score_descending_and_caps_at_k() -> None:
    retriever, _, _ = _retriever(
        hits=[_hit("low", 0.1), _hit("high", 0.9), _hit("mid", 0.5)]
    )

    chunks = await retriever.retrieve(Query(text="q", agent_id="ag-1", k=2), _CTX)

    assert [chunk.chunk_id for chunk in chunks] == ["high", "mid"]


@pytest.mark.asyncio
async def test_skips_hits_without_text_or_source() -> None:
    retriever, _, _ = _retriever(
        hits=[
            _hit("good"),
            Hit(id="no-text", score=0.8, payload={"source_id": "s"}),
            Hit(id="blank-text", score=0.7, payload={"text": "  ", "source_id": "s"}),
            Hit(id="no-source", score=0.6, payload={"text": "body"}),
        ]
    )

    chunks = await retriever.retrieve(Query(text="q", agent_id="ag-1"), _CTX)

    assert [chunk.chunk_id for chunk in chunks] == ["good"]


@pytest.mark.asyncio
async def test_empty_search_returns_empty() -> None:
    retriever, _, _ = _retriever(hits=[])

    assert await retriever.retrieve(Query(text="q", agent_id="ag-1"), _CTX) == []


@pytest.mark.asyncio
async def test_embedding_errors_propagate() -> None:
    retriever, _, store = _retriever(embedding_error=RuntimeError("tei down"))

    with pytest.raises(RuntimeError, match="tei down"):
        await retriever.retrieve(Query(text="q", agent_id="ag-1"), _CTX)
    assert store.calls == []


@pytest.mark.asyncio
async def test_store_errors_propagate() -> None:
    retriever, _, _ = _retriever(store_error=RuntimeError("qdrant down"))

    with pytest.raises(RuntimeError, match="qdrant down"):
        await retriever.retrieve(Query(text="q", agent_id="ag-1"), _CTX)


@pytest.mark.asyncio
async def test_backfills_unciteable_hits_from_expanded_snapshot() -> None:
    missing = Hit(id="missing", score=1.0, payload={"text": "body"})
    blank = Hit(id="blank", score=0.9, payload={"text": "body", "source_id": "  "})
    retriever, _, store = _retriever_with_pages(
        {
            2: [missing, blank],
            4: [missing, blank, _hit("citeable-1", 0.8), _hit("citeable-2", 0.7)],
        }
    )

    chunks = await retriever.retrieve(Query(text="q", agent_id="ag-1", k=2), _CTX)

    assert [chunk.chunk_id for chunk in chunks] == ["citeable-1", "citeable-2"]
    assert [call[2] for call in store.calls] == [2, 4]


@pytest.mark.asyncio
async def test_short_initial_response_signals_exhaustion() -> None:
    retriever, _, store = _retriever(
        hits=[_hit("available", 0.8), Hit(id="unciteable", score=0.7, payload={})]
    )

    chunks = await retriever.retrieve(Query(text="q", agent_id="ag-1", k=3), _CTX)

    assert [chunk.chunk_id for chunk in chunks] == ["available"]
    assert [call[2] for call in store.calls] == [3]


@pytest.mark.asyncio
async def test_all_citeable_initial_page_uses_one_search() -> None:
    retriever, _, store = _retriever(hits=[_hit("one", 0.9), _hit("two", 0.8)])

    chunks = await retriever.retrieve(Query(text="q", agent_id="ag-1", k=2), _CTX)

    assert [chunk.chunk_id for chunk in chunks] == ["one", "two"]
    assert [call[2] for call in store.calls] == [2]


@pytest.mark.asyncio
async def test_expanded_snapshot_deduplicates_overlapping_ids() -> None:
    retriever, _, store = _retriever_with_pages(
        {
            2: [_hit("first", 0.9), Hit(id="unciteable", score=0.8, payload={})],
            4: [
                _hit("first", 0.9),
                Hit(id="unciteable", score=0.8, payload={}),
                _hit("second", 0.7),
                _hit("second", 0.6),
            ],
            8: [
                _hit("first", 0.9),
                Hit(id="unciteable", score=0.8, payload={}),
                _hit("second", 0.7),
                _hit("second", 0.6),
                _hit("third", 0.5),
            ],
        }
    )

    chunks = await retriever.retrieve(Query(text="q", agent_id="ag-1", k=2), _CTX)

    assert [chunk.chunk_id for chunk in chunks] == ["first", "second"]
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert [call[2] for call in store.calls] == [2, 4]


@pytest.mark.asyncio
async def test_stops_when_store_ignores_expanded_limit() -> None:
    fixed_hits = [_hit("only-citeable", 0.9)] + [
        Hit(id=f"unciteable-{index}", score=0.8 - index * 0.1, payload={})
        for index in range(4)
    ]
    retriever, _, store = _retriever(hits=fixed_hits)

    chunks = await retriever.retrieve(Query(text="q", agent_id="ag-1", k=2), _CTX)

    assert [chunk.chunk_id for chunk in chunks] == ["only-citeable"]
    assert [call[2] for call in store.calls] == [2, 4]


def test_stubs_satisfy_their_ports() -> None:
    assert isinstance(StubEmbedding(), EmbeddingModel)
    assert isinstance(StubStore(), VectorStore)

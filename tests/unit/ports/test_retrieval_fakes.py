from __future__ import annotations

import math

import pytest

from felops.domain.retrieval_types import Filter, HybridQuery, VectorItem
from felops.domain.workspace import NameSpace
from felops.ports.embedding import EmbeddingModel
from felops.ports.vector import VectorStore
from tests.fakes.retrieval import FakeEmbeddingModel, FakeVectorStore

NS = NameSpace(workspace_id="ws", agent_id="agent", source_id="source")


def _filter(**fields: object) -> Filter:
    return Filter(must=[{"key": key, "match": {"value": value}} for key, value in fields.items()])


def _item(item_id: str, vector: list[float], **payload: object) -> VectorItem:
    return VectorItem(id=item_id, vector={"dense": vector}, payload=dict(payload))


def test_fakes_satisfy_protocols() -> None:
    assert isinstance(FakeEmbeddingModel(), EmbeddingModel)
    assert isinstance(FakeVectorStore(), VectorStore)


@pytest.mark.asyncio
async def test_embedding_vectors_are_deterministic_normalized_and_text_sensitive() -> None:
    model = FakeEmbeddingModel(dim=8)
    first = await model.embed_query("same text")
    repeat = await model.embed_query("same text")
    different = await model.embed_query("other text")

    assert first == repeat
    assert first != different
    assert math.isclose(math.sqrt(sum(value * value for value in first.dense)), 1.0)
    assert model.embed_query_calls == 3
    documents = await model.embed_documents(["one", "two"])
    assert len(documents) == 2
    assert model.embed_documents_calls == 1


@pytest.mark.asyncio
async def test_embedding_model_instances_are_isolated() -> None:
    first = FakeEmbeddingModel()
    second = FakeEmbeddingModel()

    await first.embed_query("query")

    assert first.embed_query_calls == 1
    assert second.embed_query_calls == 0


@pytest.mark.asyncio
async def test_vector_store_upsert_cosine_search_filter_and_delete() -> None:
    store = FakeVectorStore()
    await store.upsert(
        NS,
        [
            _item("aligned", [1.0, 0.0], category="keep"),
            _item("orthogonal", [0.0, 1.0], category="keep"),
            _item("filtered", [-1.0, 0.0], category="drop"),
        ],
    )
    query = HybridQuery(text="query", vector={"dense": [1.0, 0.0]}, filter=_filter(category="keep"))

    hits = await store.search(NS, query, k=5)
    assert [(hit.id, hit.score) for hit in hits] == [("aligned", 1.0), ("orthogonal", 0.0)]
    assert await store.delete(NS, _filter(category="keep")) == 2
    assert [hit.id for hit in await store.search(NS, query, k=5)] == []
    assert (store.upsert_calls, store.search_calls, store.delete_calls) == (1, 2, 1)


@pytest.mark.asyncio
async def test_vector_store_namespaces_are_isolated() -> None:
    store = FakeVectorStore()
    other = NameSpace(workspace_id="elsewhere", agent_id="agent", source_id="source")
    await store.upsert(NS, [_item("one", [1.0], text="one")])
    assert await store.search(other, HybridQuery(text="q", vector={"dense": [1.0]}), k=2) == []


@pytest.mark.asyncio
async def test_vector_store_agent_and_source_namespaces_are_isolated() -> None:
    store = FakeVectorStore()
    other_agent = NameSpace(workspace_id="ws", agent_id="other-agent", source_id="source")
    other_source = NameSpace(workspace_id="ws", agent_id="agent", source_id="other-source")
    query = HybridQuery(text="q", vector={"dense": [1.0]})
    await store.upsert(NS, [_item("one", [1.0], text="one")])

    assert await store.search(other_agent, query, k=2) == []
    assert await store.search(other_source, query, k=2) == []


@pytest.mark.asyncio
async def test_vector_store_without_source_searches_all_agent_sources() -> None:
    store = FakeVectorStore()
    source_a = NameSpace(workspace_id="ws", agent_id="agent", source_id="a")
    source_b = NameSpace(workspace_id="ws", agent_id="agent", source_id="b")
    other_agent = NameSpace(workspace_id="ws", agent_id="other-agent", source_id="a")
    other_workspace = NameSpace(workspace_id="elsewhere", agent_id="agent", source_id="a")
    await store.upsert(source_a, [_item("a", [1.0], text="a")])
    await store.upsert(source_b, [_item("b", [1.0], text="b")])
    await store.upsert(other_agent, [_item("other-agent", [1.0], text="x")])
    await store.upsert(other_workspace, [_item("other-workspace", [1.0], text="y")])

    agent_ns = NameSpace(workspace_id="ws", agent_id="agent")
    hits = await store.search(agent_ns, HybridQuery(text="q", vector={"dense": [1.0]}), k=10)

    assert {hit.id for hit in hits} == {"a", "b"}


@pytest.mark.asyncio
async def test_fake_vector_store_rejects_source_less_writes() -> None:
    store = FakeVectorStore()
    ns = NameSpace(workspace_id="ws", agent_id="agent", source_id=None)

    with pytest.raises(ValueError, match="source_id"):
        await store.upsert(ns, [_item("one", [1.0])])
    with pytest.raises(ValueError, match="source_id"):
        await store.delete(ns, Filter())
    assert (store.upsert_calls, store.delete_calls) == (0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("workspace_id", "agent_id", "field"),
    [("", "agent", "workspace_id"), ("ws", " ", "agent_id")],
)
async def test_fake_vector_store_rejects_blank_constructed_write_scope(
    workspace_id: str, agent_id: str, field: str
) -> None:
    store = FakeVectorStore()
    ns = NameSpace.model_construct(workspace_id=workspace_id, agent_id=agent_id, source_id="source")

    with pytest.raises(ValueError, match=field):
        await store.upsert(ns, [_item("one", [1.0])])
    with pytest.raises(ValueError, match=field):
        await store.delete(ns, Filter())
    assert (store.upsert_calls, store.delete_calls) == (0, 0)


@pytest.mark.asyncio
async def test_fake_vector_store_source_less_search_succeeds() -> None:
    store = FakeVectorStore()
    ns = NameSpace(workspace_id="ws", agent_id="agent", source_id=None)
    query = HybridQuery(text="q", vector={"dense": [1.0]})

    assert await store.search(ns, query, k=10) == []
    assert store.search_calls == 1

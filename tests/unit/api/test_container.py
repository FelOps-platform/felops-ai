"""Unit tests for app/container.py and api/deps.py dependencies."""

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

import felops.app.container as container_module
from felops.adapters.embedding import TeiEmbeddingModel
from felops.adapters.vector import QdrantVectorStore
from felops.api.deps import get_embedding_model, get_graph, get_vector_store
from felops.api.main import app
from felops.app.container import Container, init_container
from felops.app.settings import IngestionFetchSettings, IngestionSettings, Settings
from felops.services.ingestion import IngestionPipeline
from felops.services.retrieval.dense import DenseRetriever


def _capture_graph_build(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    captured: dict[str, object] = {}
    original_build_graph = container_module.build_graph

    def capture_build_graph(**kwargs: object) -> CompiledStateGraph:
        captured.update(kwargs)
        return original_build_graph(**kwargs)

    monkeypatch.setattr(container_module, "build_graph", capture_build_graph)
    return captured


def test_init_container(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("EMBEDDING_URL", raising=False)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    settings = Settings(_env_file=None)
    container = init_container(settings=settings)
    assert isinstance(container, Container)
    assert container.settings is settings
    assert isinstance(container.checkpointer, InMemorySaver)
    assert isinstance(container.graph, CompiledStateGraph)
    assert container.graph.checkpointer is container.checkpointer
    assert container.embedding is None
    assert container.vector_store is None
    assert container.ingestion is None


def test_init_container_auto_wires_dense_retriever_from_resolved_adapters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EMBEDDING_URL", raising=False)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    embedding = object()
    vector_store = object()
    captured = _capture_graph_build(monkeypatch)

    init_container(
        settings=Settings(_env_file=None),
        embedding=embedding,
        vector_store=vector_store,
    )

    retriever = captured["retriever"]
    assert isinstance(retriever, DenseRetriever)
    assert retriever.embedding_model is embedding
    assert retriever.vector_store is vector_store


@pytest.mark.parametrize(
    ("embedding", "vector_store"),
    [(object(), None), (None, object())],
)
def test_init_container_does_not_auto_wire_retriever_without_both_adapters(
    monkeypatch: pytest.MonkeyPatch,
    embedding: object | None,
    vector_store: object | None,
) -> None:
    monkeypatch.delenv("EMBEDDING_URL", raising=False)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    captured = _capture_graph_build(monkeypatch)

    init_container(
        settings=Settings(_env_file=None),
        embedding=embedding,
        vector_store=vector_store,
    )

    assert captured["retriever"] is None


def test_init_container_explicit_adapters_override_auto_retriever_and_reach_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EMBEDDING_URL", raising=False)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    embedding = object()
    vector_store = object()
    explicit_retriever = object()
    llm = object()
    prompt_store = object()
    captured = _capture_graph_build(monkeypatch)

    init_container(
        settings=Settings(_env_file=None),
        embedding=embedding,
        vector_store=vector_store,
        retriever=explicit_retriever,
        llm=llm,
        prompt_store=prompt_store,
    )

    assert captured["retriever"] is explicit_retriever
    assert captured["llm"] is llm
    assert captured["prompt_store"] is prompt_store


@pytest.mark.parametrize(
    ("embedding_url", "qdrant_url"),
    [("http://tei:80", None), (None, "http://qdrant:6333"), (None, None)],
)
def test_init_container_leaves_ingestion_unconfigured_without_both_urls(
    monkeypatch: pytest.MonkeyPatch,
    embedding_url: str | None,
    qdrant_url: str | None,
) -> None:
    if embedding_url is None:
        monkeypatch.delenv("EMBEDDING_URL", raising=False)
    else:
        monkeypatch.setenv("EMBEDDING_URL", embedding_url)
    if qdrant_url is None:
        monkeypatch.delenv("QDRANT_URL", raising=False)
    else:
        monkeypatch.setenv("QDRANT_URL", qdrant_url)

    assert init_container(settings=Settings(_env_file=None)).ingestion is None


def test_init_container_wires_ingestion_with_configured_fetch_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBEDDING_URL", "http://tei:80")
    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")
    settings = Settings(
        _env_file=None,
        ingestion=IngestionSettings(
            fetch=IngestionFetchSettings(
                timeout_seconds=8.5,
                max_bytes=4096,
                allowed_hosts=["docs.example", "cdn.example"],
                allow_private_hosts=["docs.example"],
                allowed_content_types=["application/pdf", "text/markdown"],
                require_https=False,
            )
        ),
    )

    container = init_container(settings=settings)

    assert isinstance(container.ingestion, IngestionPipeline)
    fetcher = container.ingestion.text_fetcher
    assert fetcher is not None
    assert fetcher.timeout_seconds == 8.5
    assert fetcher.max_bytes == 4096
    assert fetcher.allowed_hosts == {"docs.example", "cdn.example"}
    assert fetcher.allow_private_hosts == {"docs.example"}
    assert fetcher.allowed_content_types == {"application/pdf", "text/markdown"}
    assert fetcher.require_https is False


def test_init_container_wires_tei_when_embedding_url_set(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EMBEDDING_URL", "http://tei:80")
    container = init_container()
    assert isinstance(container.embedding, TeiEmbeddingModel)
    assert container.embedding.model_id == "BAAI/bge-m3"
    assert container.embedding.dim == 1024


def test_init_container_wires_qdrant_when_qdrant_url_set(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")
    container = init_container()
    assert isinstance(container.vector_store, QdrantVectorStore)


def test_get_graph_dependency(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("EMBEDDING_URL", raising=False)
    with TestClient(app):
        req = Request({"type": "http", "app": app})
        g = get_graph(req)
        assert isinstance(g, CompiledStateGraph)


def test_get_embedding_model_dependency(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EMBEDDING_URL", "http://tei:80")
    with TestClient(app):
        req = Request({"type": "http", "app": app})
        emb = get_embedding_model(req)
        assert isinstance(emb, TeiEmbeddingModel)


def test_get_vector_store_dependency(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")
    with TestClient(app):
        req = Request({"type": "http", "app": app})
        vs = get_vector_store(req)
        assert isinstance(vs, QdrantVectorStore)


def test_lifespan_shutdown_closes_embedding_and_vector_store(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("EMBEDDING_URL", "http://tei:80")
    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")

    closed: list[str] = []
    orig_emb_close = TeiEmbeddingModel.close
    orig_vs_close = QdrantVectorStore.close

    async def _emb_close(self: TeiEmbeddingModel) -> None:
        closed.append("embedding")
        await orig_emb_close(self)

    async def _vs_close(self: QdrantVectorStore) -> None:
        closed.append("vector_store")
        await orig_vs_close(self)

    monkeypatch.setattr(TeiEmbeddingModel, "close", _emb_close)
    monkeypatch.setattr(QdrantVectorStore, "close", _vs_close)

    with TestClient(app):
        assert app.state.embedding is not None
        assert app.state.vector_store is not None

    assert closed == ["embedding", "vector_store"]
    assert app.state.container is None
    assert app.state.graph is None
    assert app.state.embedding is None
    assert app.state.vector_store is None


def test_get_graph_uninitialized_raises():
    empty_app = FastAPI()
    req = Request({"type": "http", "app": empty_app})
    with pytest.raises(RuntimeError, match="Graph has not been initialized"):
        get_graph(req)


def test_get_embedding_model_uninitialized_raises():
    empty_app = FastAPI()
    req = Request({"type": "http", "app": empty_app})
    with pytest.raises(RuntimeError, match="EmbeddingModel has not been initialized"):
        get_embedding_model(req)


def test_get_vector_store_uninitialized_raises():
    empty_app = FastAPI()
    req = Request({"type": "http", "app": empty_app})
    with pytest.raises(RuntimeError, match="VectorStore has not been initialized"):
        get_vector_store(req)

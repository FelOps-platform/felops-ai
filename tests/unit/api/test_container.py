"""Unit tests for app/container.py and api/deps.py dependencies."""

import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

import felops.app.container as container_module
from felops.adapters.connector import (
    BackendCatalogClient,
    BackendConnector,
    BackendWebhookSender,
)
from felops.adapters.embedding import TeiEmbeddingModel
from felops.adapters.ingestion import (
    FixedSizeChunker,
    HeadingAwareChunker,
    LightweightDocxParser,
    LightweightPdfParser,
    LocalFileImageStore,
)
from felops.adapters.postgres import PostgresConfig, PostgresPool
from felops.adapters.prompts.file_store import FilePromptStore
from felops.adapters.vector import QdrantVectorStore
from felops.api.deps import (
    get_connector,
    get_embedding_model,
    get_event_bus,
    get_graph,
    get_message_service,
    get_postgres,
    get_vector_store,
)
from felops.api.main import app
from felops.app.container import (
    Container,
    _resolve_chunker,
    _resolve_vision_client,
    init_container,
    startup_container,
)
from felops.app.settings import (
    IngestionChunkingSettings,
    IngestionDocxSettings,
    IngestionFetchSettings,
    IngestionImageStoreSettings,
    IngestionPdfSettings,
    IngestionSettings,
    IngestionUrlSettings,
    IngestionVisionSettings,
    Settings,
)
from felops.domain.ingestion import (
    ChunkingConfig,
    IngestionErrorCode,
    IngestionSource,
    IngestionStatus,
    ParsedDocument,
    SourceType,
)
from felops.orchestrator.graph import make_thread_config
from felops.ports.ingestion import Chunker
from felops.ports.prompts import PromptScope
from felops.services.event_bus import EventBus
from felops.services.executor import Executor
from felops.services.ingestion import IngestionPipeline
from felops.services.message_service import MessageService
from felops.services.planner import Planner
from felops.services.policy import PolicyEngine
from felops.services.retrieval.dense import DenseRetriever
from felops.services.router import LLMIntentRouter
from felops.services.tool_registry import ToolRegistry

_ENV_PREFIXES = (
    "EMBEDDING__",
    "VECTOR__",
    "INGESTION__",
    "LLM__",
    "PROMPTS__",
    "AUTH__",
    "BACKEND__",
    "TOOLS__",
    "DATABASE__",
    "ROUTER__",
)


@pytest.fixture(autouse=True)
def _isolate_developer_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FELOPS_CONFIG_PATH", raising=False)
    for key in list(os.environ):
        if key.startswith(_ENV_PREFIXES):
            monkeypatch.delenv(key, raising=False)


def _capture_graph_build(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    captured: dict[str, object] = {}
    original_build_graph = container_module.build_graph

    def capture_build_graph(**kwargs: object) -> CompiledStateGraph:
        captured.update(kwargs)
        return original_build_graph(**kwargs)

    monkeypatch.setattr(container_module, "build_graph", capture_build_graph)
    return captured


def _unconfigured_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.delenv("LLM__API_KEY", raising=False)
    monkeypatch.delenv("LLM__PROVIDER", raising=False)
    monkeypatch.delenv("LLM__MODEL", raising=False)
    return Settings(_env_file=None)


def test_init_container(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("EMBEDDING__URL", raising=False)
    monkeypatch.delenv("VECTOR__URL", raising=False)
    settings = _unconfigured_settings(monkeypatch)
    container = init_container(settings=settings)
    assert isinstance(container, Container)
    assert container.settings is settings
    assert isinstance(container.checkpointer, InMemorySaver)
    assert isinstance(container.graph, CompiledStateGraph)
    assert container.graph.checkpointer is container.checkpointer
    assert isinstance(container.message_service, MessageService)
    assert isinstance(container.event_bus, EventBus)
    assert container.message_service.event_bus is container.event_bus
    assert container.embedding is None
    assert container.vector_store is None
    assert container.ingestion is None


def test_init_container_uses_injected_event_bus(monkeypatch: pytest.MonkeyPatch) -> None:
    event_bus = EventBus()
    container = init_container(
        settings=_unconfigured_settings(monkeypatch),
        event_bus=event_bus,
    )

    assert container.event_bus is event_bus
    assert container.message_service.event_bus is event_bus


def test_init_container_without_api_key_keeps_llm_none_and_wires_file_prompts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _unconfigured_settings(monkeypatch)
    captured = _capture_graph_build(monkeypatch)

    container = init_container(settings=settings)

    assert captured["llm"] is None
    assert isinstance(captured["prompt_store"], FilePromptStore)
    assert isinstance(container.graph, CompiledStateGraph)


def test_init_container_file_prompt_store_resolves_shipped_persona_and_wizard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts_root = Path(__file__).resolve().parents[3] / "prompts"
    monkeypatch.setenv("PROMPTS__ROOT", str(prompts_root))
    settings = _unconfigured_settings(monkeypatch)
    captured = _capture_graph_build(monkeypatch)

    container = init_container(settings=settings)

    store = captured["prompt_store"]
    assert isinstance(store, FilePromptStore)
    assert settings.prompts.resolve_root() == prompts_root.resolve()
    persona = store.resolve("persona", "customer_support")
    wizard = store.resolve("wizard_block", "customer_support")
    assert persona.scope is PromptScope.SUB_AGENT
    assert "customer support sub-agent" in persona.template.lower()
    assert wizard.scope is PromptScope.PLATFORM
    assert "[[agent_name]]" in wizard.template
    assert isinstance(container.graph, CompiledStateGraph)


@pytest.mark.asyncio
async def test_init_container_missing_prompt_root_keeps_graph_operational(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PROMPTS__ROOT", str(tmp_path / "missing-prompts"))
    settings = _unconfigured_settings(monkeypatch)
    captured = _capture_graph_build(monkeypatch)

    container = init_container(settings=settings)

    assert captured["prompt_store"] is None
    assert isinstance(container.graph, CompiledStateGraph)
    result = await container.graph.ainvoke(
        {
            "workspace_id": "ws-fallback",
            "agent_id": "agent-fallback",
            "messages": [HumanMessage(content="Hello")],
        },
        config=make_thread_config("ws-fallback", "missing-prompts-thread"),
    )
    assert result["messages"][-1].content == "Hello! How can I help you today?"


def test_init_container_auto_wires_litellm_and_file_prompts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM__API_KEY", "test-api-key")
    monkeypatch.setenv("LLM__PROVIDER", "openai")
    monkeypatch.setenv("LLM__MODEL", "gpt-4o-mini")
    settings = Settings(_env_file=None)
    captured = _capture_graph_build(monkeypatch)

    init_container(settings=settings)

    from felops.adapters.llm.litellm import LiteLLMProvider

    llm = captured["llm"]
    assert isinstance(llm, LiteLLMProvider)
    assert llm.provider == "openai"
    assert llm.capabilities.json_mode is True
    assert llm.capabilities.tools is True
    assert llm.capabilities.max_ctx == 131_072
    assert llm._default_model == "gpt-4o-mini"
    assert llm._api_key == "test-api-key"
    assert llm._timeout == 30.0
    assert isinstance(captured["prompt_store"], FilePromptStore)


def test_init_container_auto_wires_dense_retriever_from_resolved_adapters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EMBEDDING__URL", raising=False)
    monkeypatch.delenv("VECTOR__URL", raising=False)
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
    monkeypatch.delenv("EMBEDDING__URL", raising=False)
    monkeypatch.delenv("VECTOR__URL", raising=False)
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
    monkeypatch.delenv("EMBEDDING__URL", raising=False)
    monkeypatch.delenv("VECTOR__URL", raising=False)
    embedding = object()
    vector_store = object()
    explicit_retriever = object()
    llm = object()
    prompt_store = object()
    monkeypatch.setenv("LLM__API_KEY", "test-api-key")
    monkeypatch.setenv("LLM__PROVIDER", "openai")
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
        monkeypatch.delenv("EMBEDDING__URL", raising=False)
    else:
        monkeypatch.setenv("EMBEDDING__URL", embedding_url)
    if qdrant_url is None:
        monkeypatch.delenv("VECTOR__URL", raising=False)
    else:
        monkeypatch.setenv("VECTOR__URL", qdrant_url)

    assert init_container(settings=_unconfigured_settings(monkeypatch)).ingestion is None


def test_init_container_wires_ingestion_with_configured_fetch_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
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
    assert fetcher.max_pdf_bytes == 20_971_520
    assert fetcher.max_docx_bytes == 20_971_520
    assert fetcher.max_url_bytes == 5_242_880
    assert fetcher.url_allowed_hosts is None
    assert fetcher.url_allow_private_hosts == set()
    assert fetcher.url_require_https is None
    assert fetcher.url_max_redirects == 5
    assert fetcher.url_user_agent == "FelOpsBot/1.0"
    pdf_parser = container.ingestion.parsers[SourceType.PDF]
    assert isinstance(pdf_parser, LightweightPdfParser)
    from felops.adapters.ingestion.docx_parser import LightweightDocxParser
    from felops.adapters.ingestion.url_parser import TrafilaturaUrlParser

    docx_parser = container.ingestion.parsers[SourceType.DOCX]
    assert isinstance(docx_parser, LightweightDocxParser)
    url_parser = container.ingestion.parsers[SourceType.URL]
    assert isinstance(url_parser, TrafilaturaUrlParser)
    assert docx_parser._vision_client is None
    assert docx_parser._image_store is pdf_parser._image_store
    assert pdf_parser._vision_client is None
    assert isinstance(pdf_parser._image_store, LocalFileImageStore)
    assert container.ingestion._image_store is pdf_parser._image_store
    assert container.ingestion.max_binary_bytes == 20_971_520


def test_init_container_wires_pdf_parser_with_vision_when_configured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from felops.adapters.ingestion.vision import LiteLLMVisionClient

    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    settings = Settings(
        _env_file=None,
        ingestion=IngestionSettings(
            fetch=IngestionFetchSettings(max_pdf_bytes=12_345_678, max_docx_bytes=12_345_678),
            vision=IngestionVisionSettings(
                provider="gemini",
                model="gemini-2.5-flash-lite",
                api_key="vision-secret",
                max_concurrency=4,
            ),
            image_store=IngestionImageStoreSettings(root=str(tmp_path / "imgs")),
        ),
    )

    container = init_container(settings=settings)
    assert container.ingestion is not None
    assert container.ingestion.source_fetcher.max_pdf_bytes == 12_345_678
    assert container.ingestion.source_fetcher.max_docx_bytes == 12_345_678
    assert container.ingestion.max_binary_bytes == 12_345_678
    pdf_parser = container.ingestion.parsers[SourceType.PDF]
    assert isinstance(pdf_parser, LightweightPdfParser)
    assert isinstance(pdf_parser._vision_client, LiteLLMVisionClient)
    assert pdf_parser._vision_client.model == "gemini-2.5-flash-lite"
    assert isinstance(pdf_parser._image_store, LocalFileImageStore)
    assert pdf_parser._image_store.root == (tmp_path / "imgs").resolve()
    docx_parser = container.ingestion.parsers[SourceType.DOCX]
    assert isinstance(docx_parser, LightweightDocxParser)
    assert isinstance(docx_parser._vision_client, LiteLLMVisionClient)
    assert docx_parser._vision_client is pdf_parser._vision_client
    assert docx_parser._vision_client.model == "gemini-2.5-flash-lite"
    assert isinstance(docx_parser._image_store, LocalFileImageStore)
    assert docx_parser._image_store.root == (tmp_path / "imgs").resolve()


def test_init_container_wires_tei_when_embedding_url_set(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    container = init_container(settings=_unconfigured_settings(monkeypatch))
    assert isinstance(container.embedding, TeiEmbeddingModel)
    assert container.embedding.model_id == "BAAI/bge-m3"
    assert container.embedding.dim == 1024


def test_init_container_wires_qdrant_when_qdrant_url_set(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    container = init_container(settings=_unconfigured_settings(monkeypatch))
    assert isinstance(container.vector_store, QdrantVectorStore)


def test_get_graph_dependency(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("EMBEDDING__URL", raising=False)
    monkeypatch.delenv("LLM__API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with TestClient(app):
        req = Request({"type": "http", "app": app})
        g = get_graph(req)
        assert isinstance(g, CompiledStateGraph)


def test_get_embedding_model_dependency(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    with TestClient(app):
        req = Request({"type": "http", "app": app})
        emb = get_embedding_model(req)
        assert isinstance(emb, TeiEmbeddingModel)


def test_get_vector_store_dependency(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    with TestClient(app):
        req = Request({"type": "http", "app": app})
        vs = get_vector_store(req)
        assert isinstance(vs, QdrantVectorStore)


def test_lifespan_shutdown_closes_embedding_and_vector_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    monkeypatch.delenv("LLM__API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)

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


def test_get_message_service_dependency():
    with TestClient(app):
        req = Request({"type": "http", "app": app})
        assert isinstance(get_message_service(req), MessageService)


def test_get_message_service_uninitialized_container_raises():
    req = Request({"type": "http", "app": FastAPI()})
    with pytest.raises(RuntimeError, match="Container has not been initialized"):
        get_message_service(req)


def test_get_message_service_missing_service_raises():
    partial_app = FastAPI()
    partial_app.state.container = SimpleNamespace(message_service=None)
    req = Request({"type": "http", "app": partial_app})
    with pytest.raises(RuntimeError, match="MessageService has not been initialized"):
        get_message_service(req)


def test_get_event_bus_dependency():
    event_bus = EventBus()
    partial_app = FastAPI()
    partial_app.state.container = SimpleNamespace(event_bus=event_bus)
    req = Request({"type": "http", "app": partial_app})

    assert get_event_bus(req) is event_bus


def test_get_event_bus_missing_from_container_raises():
    partial_app = FastAPI()
    partial_app.state.container = SimpleNamespace(event_bus=None)
    req = Request({"type": "http", "app": partial_app})

    with pytest.raises(RuntimeError, match="EventBus has not been initialized"):
        get_event_bus(req)


def test_init_container_wires_backend_connector_and_closes_on_shutdown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")
    monkeypatch.delenv("EMBEDDING__URL", raising=False)
    monkeypatch.delenv("VECTOR__URL", raising=False)
    monkeypatch.delenv("LLM__API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)

    closed: list[str] = []
    orig_close = BackendConnector.close

    async def _conn_close(self: BackendConnector) -> None:
        closed.append("connector")
        await orig_close(self)

    monkeypatch.setattr(BackendConnector, "close", _conn_close)

    with TestClient(app):
        req = Request({"type": "http", "app": app})
        connector = get_connector(req)
        assert isinstance(connector, BackendConnector)
        assert app.state.connector is connector

    assert closed == ["connector"]
    assert app.state.connector is None


def test_init_container_rejects_backend_url_without_ai_token(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    with pytest.raises(ValueError, match="AUTH__AI_IDENTITY_TOKEN"):
        init_container(settings=_unconfigured_settings(monkeypatch))


def test_get_connector_uninitialized_raises():
    empty_app = FastAPI()
    req = Request({"type": "http", "app": empty_app})
    with pytest.raises(RuntimeError, match="Connector has not been initialized"):
        get_connector(req)


def test_init_container_wires_tool_registry_from_repo_defaults(
    monkeypatch: pytest.MonkeyPatch,
):
    from felops.services.tool_registry import ToolRegistry

    repo_root = Path(__file__).resolve().parents[3]
    monkeypatch.chdir(repo_root)
    container = init_container(settings=_unconfigured_settings(monkeypatch))
    assert isinstance(container.tool_registry, ToolRegistry)
    # No BACKEND__URL means tools cannot run, so MessageService must not
    # advertise them even though config:validate can still use the registry.
    assert container.message_service._tool_registry is None
    assert container.tool_registry.get("lookup_order") is not None


def test_init_container_returns_none_tool_registry_when_subagents_dir_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    settings = Settings(
        _env_file=None,
        tools={
            "subagents_dir": str(tmp_path / "missing"),
            "catalog_path": str(tmp_path / "none.json"),
        },
    )
    container = init_container(settings=settings)
    assert container.tool_registry is None


def test_get_tool_registry_dependency() -> None:
    from fastapi import HTTPException

    from felops.api.deps import get_tool_registry

    with pytest.raises(RuntimeError, match="Container has not been initialized"):
        get_tool_registry(Request({"type": "http", "app": FastAPI()}))

    missing_app = FastAPI()
    missing_app.state.container = SimpleNamespace(tool_registry=None)
    with pytest.raises(HTTPException) as exc_info:
        get_tool_registry(Request({"type": "http", "app": missing_app}))
    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "tool_registry_not_configured"

    sentinel = object()
    ready_app = FastAPI()
    ready_app.state.container = SimpleNamespace(tool_registry=sentinel)
    assert get_tool_registry(Request({"type": "http", "app": ready_app})) is sentinel


def test_resolve_vision_client_returns_none_when_unset_and_fails_fast_on_placeholder() -> None:
    unset = Settings(_env_file=None)
    assert _resolve_vision_client(unset, None) is None

    placeholder = Settings(
        _env_file=None,
        ingestion=IngestionSettings(
            vision=IngestionVisionSettings(
                provider="gemini",
                model="gemini-2.5-flash-lite",
                api_key="changeme",
            )
        ),
    )
    with pytest.raises(ValueError, match="INGESTION__VISION__API_KEY"):
        _resolve_vision_client(placeholder, None)
    with pytest.raises(ValueError, match="INGESTION__VISION__API_KEY"):
        init_container(settings=placeholder)


def test_init_container_forwards_vision_image_store_and_max_extracted_chars(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    explicit_vision = object()
    explicit_image_store = LocalFileImageStore(tmp_path / "explicit-imgs")
    settings = Settings(
        _env_file=None,
        ingestion=IngestionSettings(
            pdf=IngestionPdfSettings(max_extracted_chars=123_456),
            docx=IngestionDocxSettings(max_extracted_chars=123_456),
            url=IngestionUrlSettings(max_extracted_chars=123_456),
        ),
    )

    container = init_container(
        settings=settings,
        vision_client=explicit_vision,  # type: ignore[arg-type]
        image_store=explicit_image_store,
    )
    assert container.ingestion is not None
    assert container.ingestion.max_extracted_chars == 123_456
    assert container.ingestion.max_extracted_chars_by_type == {
        SourceType.PDF: 123_456,
        SourceType.DOCX: 123_456,
        SourceType.URL: 123_456,
    }
    pdf_parser = container.ingestion.parsers[SourceType.PDF]
    assert isinstance(pdf_parser, LightweightPdfParser)
    assert pdf_parser._vision_client is explicit_vision
    assert pdf_parser._image_store is explicit_image_store
    docx_parser = container.ingestion.parsers[SourceType.DOCX]
    assert isinstance(docx_parser, LightweightDocxParser)
    assert docx_parser._vision_client is explicit_vision
    assert docx_parser._image_store is explicit_image_store
    assert docx_parser._config.max_extracted_chars == 123_456
    from felops.adapters.ingestion.url_parser import TrafilaturaUrlParser

    url_parser = container.ingestion.parsers[SourceType.URL]
    assert isinstance(url_parser, TrafilaturaUrlParser)
    assert url_parser._config.max_extracted_chars == 123_456


def test_init_container_keeps_asymmetric_pdf_docx_and_url_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    settings = Settings(
        _env_file=None,
        ingestion=IngestionSettings(
            fetch=IngestionFetchSettings(
                max_pdf_bytes=1_000_000,
                max_docx_bytes=5_000_000,
                max_url_bytes=2_000_000,
                url_allowed_hosts=["docs.example"],
                url_allow_private_hosts=["docs.example"],
                url_require_https=False,
                url_max_redirects=2,
                url_user_agent="CustomAgent/1.0",
            ),
            pdf=IngestionPdfSettings(max_extracted_chars=500_000),
            docx=IngestionDocxSettings(max_extracted_chars=1_500_000),
            url=IngestionUrlSettings(max_extracted_chars=800_000),
        ),
    )

    container = init_container(settings=settings)
    assert container.ingestion is not None
    assert container.ingestion.max_binary_bytes == 5_000_000
    assert container.ingestion.max_binary_bytes_by_type == {
        SourceType.PDF: 1_000_000,
        SourceType.DOCX: 5_000_000,
        SourceType.URL: 2_000_000,
    }
    assert container.ingestion.max_extracted_chars == 1_500_000
    assert container.ingestion.max_extracted_chars_by_type == {
        SourceType.PDF: 500_000,
        SourceType.DOCX: 1_500_000,
        SourceType.URL: 800_000,
    }
    fetcher = container.ingestion.source_fetcher
    assert fetcher.max_pdf_bytes == 1_000_000
    assert fetcher.max_docx_bytes == 5_000_000
    assert fetcher.max_url_bytes == 2_000_000
    assert fetcher.url_allowed_hosts == {"docs.example"}
    assert fetcher.url_allow_private_hosts == {"docs.example"}
    assert fetcher.url_require_https is False
    assert fetcher.url_max_redirects == 2
    assert fetcher.url_user_agent == "CustomAgent/1.0"
    assert container.ingestion.parsers[SourceType.PDF]._config.max_extracted_chars == 500_000
    assert container.ingestion.parsers[SourceType.DOCX]._config.max_extracted_chars == 1_500_000
    assert container.ingestion.parsers[SourceType.URL]._config.max_extracted_chars == 800_000


@pytest.mark.asyncio
async def test_ingestion_pipeline_enforces_per_type_limits_and_validates_positive_bounds() -> None:
    from tests.fakes.retrieval import FakeEmbeddingModel, FakeVectorStore

    class _StubFetcher:
        def __init__(self, payloads: dict[SourceType, bytes]) -> None:
            self.payloads = payloads

        async def fetch(self, ref: str, *, source_type: SourceType = SourceType.TXT) -> bytes:
            return self.payloads[source_type]

    class _StubParser:
        def __init__(self, texts: dict[SourceType, str]) -> None:
            self.texts = texts

        async def parse(self, raw: bytes, *, source: IngestionSource) -> ParsedDocument:
            return ParsedDocument(text=self.texts[source.type])

    chunker = FixedSizeChunker(ChunkingConfig(chunk_size=100, chunk_overlap=0))
    with pytest.raises(ValueError, match="max_binary_bytes_by_type"):
        IngestionPipeline(
            FakeEmbeddingModel(),
            FakeVectorStore(),
            chunker=chunker,
            max_binary_bytes_by_type={SourceType.DOCX: 0},
        )
    with pytest.raises(ValueError, match="max_extracted_chars_by_type"):
        IngestionPipeline(
            FakeEmbeddingModel(),
            FakeVectorStore(),
            chunker=chunker,
            max_extracted_chars_by_type={SourceType.PDF: 0},
        )

    pipeline = IngestionPipeline(
        FakeEmbeddingModel(),
        FakeVectorStore(),
        chunker=chunker,
        source_fetcher=_StubFetcher(
            {
                SourceType.PDF: b"x" * 20,
                SourceType.DOCX: b"y" * 20,
            }
        ),
        parsers={
            SourceType.PDF: _StubParser({SourceType.PDF: "ok"}),
            SourceType.DOCX: _StubParser({SourceType.DOCX: "ok"}),
        },
        max_binary_bytes=100,
        max_binary_bytes_by_type={SourceType.PDF: 10, SourceType.DOCX: 50},
        max_extracted_chars=100,
        max_extracted_chars_by_type={SourceType.PDF: 5, SourceType.DOCX: 50},
    )

    pdf_too_big = await pipeline.ingest(
        IngestionSource(
            workspace_id="ws-1",
            agent_id="1",
            source_id="1",
            type=SourceType.PDF,
            name="a.pdf",
            ref="https://example.com/a.pdf",
        )
    )
    assert pdf_too_big.status is IngestionStatus.FAILED
    assert pdf_too_big.error is IngestionErrorCode.VALIDATION_ERROR

    docx_within_binary = await pipeline.ingest(
        IngestionSource(
            workspace_id="ws-1",
            agent_id="1",
            source_id="2",
            type=SourceType.DOCX,
            name="a.docx",
            ref="https://example.com/a.docx",
        )
    )
    assert docx_within_binary.status is IngestionStatus.READY

    char_pipeline = IngestionPipeline(
        FakeEmbeddingModel(),
        FakeVectorStore(),
        chunker=chunker,
        source_fetcher=_StubFetcher(
            {
                SourceType.PDF: b"x" * 5,
                SourceType.DOCX: b"y" * 5,
            }
        ),
        parsers={
            SourceType.PDF: _StubParser({SourceType.PDF: "1234567890"}),
            SourceType.DOCX: _StubParser({SourceType.DOCX: "1234567890"}),
        },
        max_binary_bytes=100,
        max_binary_bytes_by_type={SourceType.PDF: 50, SourceType.DOCX: 50},
        max_extracted_chars=100,
        max_extracted_chars_by_type={SourceType.PDF: 5, SourceType.DOCX: 50},
    )

    pdf_too_long = await char_pipeline.ingest(
        IngestionSource(
            workspace_id="ws-1",
            agent_id="1",
            source_id="3",
            type=SourceType.PDF,
            name="b.pdf",
            ref="https://example.com/b.pdf",
        )
    )
    assert pdf_too_long.status is IngestionStatus.FAILED
    assert pdf_too_long.error is IngestionErrorCode.VALIDATION_ERROR

    docx_within_chars = await char_pipeline.ingest(
        IngestionSource(
            workspace_id="ws-1",
            agent_id="1",
            source_id="4",
            type=SourceType.DOCX,
            name="b.docx",
            ref="https://example.com/b.docx",
        )
    )
    assert docx_within_chars.status is IngestionStatus.READY


@pytest.mark.parametrize(
    ("setup_fn", "error_pattern"),
    [
        (
            lambda: Settings(_env_file=None, backend={"url": "http://mock-backend:8080"}),
            "AUTH__AI_IDENTITY_TOKEN",
        ),
        (
            lambda: Settings(
                _env_file=None,
                ingestion=IngestionSettings(
                    vision=IngestionVisionSettings(
                        provider="gemini",
                        model="gemini-2.5-flash-lite",
                        api_key="changeme",
                    )
                ),
            ),
            "INGESTION__VISION__API_KEY",
        ),
        (
            lambda: Settings(
                _env_file=None,
                ingestion=IngestionSettings(
                    fetch=IngestionFetchSettings(
                        allowed_hosts=["docs.example"],
                        allow_private_hosts=["evil.internal"],
                    )
                ),
            ),
            "allow_private_hosts",
        ),
        (
            lambda: Settings(
                _env_file=None,
                ingestion=IngestionSettings(
                    fetch=IngestionFetchSettings(
                        url_allowed_hosts=["docs.example"],
                        url_allow_private_hosts=["evil.internal"],
                    )
                ),
            ),
            "url_allow_private_hosts",
        ),
    ],
)
def test_init_container_validates_all_configs_before_instantiating_clients(
    monkeypatch: pytest.MonkeyPatch,
    setup_fn: object,
    error_pattern: str,
) -> None:
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    instantiated: list[str] = []

    def _fail_tei(*args: object, **kwargs: object) -> object:
        instantiated.append("tei")
        raise AssertionError("TeiEmbeddingModel should not be instantiated")

    def _fail_qdrant(*args: object, **kwargs: object) -> object:
        instantiated.append("qdrant")
        raise AssertionError("QdrantVectorStore should not be instantiated")

    def _fail_connector(*args: object, **kwargs: object) -> object:
        instantiated.append("connector")
        raise AssertionError("BackendConnector should not be instantiated")

    def _fail_catalog_client(*args: object, **kwargs: object) -> object:
        instantiated.append("catalog_source")
        raise AssertionError("BackendCatalogClient should not be instantiated")

    monkeypatch.setattr(container_module, "TeiEmbeddingModel", _fail_tei)
    monkeypatch.setattr(container_module, "QdrantVectorStore", _fail_qdrant)
    monkeypatch.setattr(container_module, "BackendConnector", _fail_connector)
    monkeypatch.setattr(container_module, "BackendCatalogClient", _fail_catalog_client)

    settings = setup_fn()  # type: ignore[operator]
    with pytest.raises(ValueError, match=error_pattern):
        init_container(settings=settings)
    assert instantiated == []


def test_init_container_rejects_malformed_catalog_before_instantiating_clients(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bad_catalog = tmp_path / "bad_catalog.json"
    bad_catalog.write_text('{"tools": [{"tool_id": "only_one_field"}]}', encoding="utf-8")
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")
    monkeypatch.setenv("TOOLS__CATALOG_PATH", str(bad_catalog))

    instantiated: list[str] = []
    monkeypatch.setattr(
        container_module, "TeiEmbeddingModel", lambda *a, **kw: instantiated.append("tei")
    )
    monkeypatch.setattr(
        container_module, "QdrantVectorStore", lambda *a, **kw: instantiated.append("qdrant")
    )
    monkeypatch.setattr(
        container_module, "BackendConnector", lambda *a, **kw: instantiated.append("connector")
    )
    monkeypatch.setattr(
        container_module,
        "BackendCatalogClient",
        lambda *a, **kw: instantiated.append("catalog_source"),
    )

    with pytest.raises(ValueError, match="missing required field"):
        init_container(settings=Settings(_env_file=None))
    assert instantiated == []


def test_importing_container_does_not_load_pdf_vendor_libraries() -> None:
    script = (
        "import sys\n"
        "import felops.app.settings\n"
        "import felops.app.container\n"
        "import felops.adapters.ingestion\n"
        "settings = felops.app.settings.Settings(_env_file=None)\n"
        "cfg = settings.ingestion.docx.to_docx_parser_config()\n"
        "url_cfg = settings.ingestion.url.to_url_parser_config()\n"
        "from felops.adapters.ingestion import DocxParserConfig, UrlParserConfig\n"
        "assert cfg.__class__ is DocxParserConfig\n"
        "assert url_cfg.__class__ is UrlParserConfig\n"
        "vendors = (\n"
        "    'pdfplumber',\n"
        "    'pypdfium2',\n"
        "    'pdfminer',\n"
        "    'docx',\n"
        "    'lxml',\n"
        "    'trafilatura',\n"
        "    'courlan',\n"
        "    'htmldate',\n"
        ")\n"
        "loaded = [m for m in vendors if m in sys.modules]\n"
        "assert not loaded, f'unexpected vendor imports: {loaded}'\n"
        "assert DocxParserConfig.__name__ == 'DocxParserConfig'\n"
        "assert UrlParserConfig.__name__ == 'UrlParserConfig'\n"
        "from felops.adapters.ingestion import (\n"
        "    LightweightDocxParser,\n"
        "    LightweightPdfParser,\n"
        "    PdfParserConfig,\n"
        "    TrafilaturaUrlParser,\n"
        ")\n"
        "assert LightweightDocxParser.__name__ == 'LightweightDocxParser'\n"
        "assert LightweightPdfParser.__name__ == 'LightweightPdfParser'\n"
        "assert PdfParserConfig.__name__ == 'PdfParserConfig'\n"
        "assert TrafilaturaUrlParser.__name__ == 'TrafilaturaUrlParser'\n"
        "assert 'LightweightPdfParser' in dir(felops.adapters.ingestion)\n"
        "assert 'LightweightDocxParser' in dir(felops.adapters.ingestion)\n"
        "assert 'TrafilaturaUrlParser' in dir(felops.adapters.ingestion)\n"
        "try:\n"
        "    getattr(felops.adapters.ingestion, 'NoSuchExport')\n"
        "except AttributeError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('expected AttributeError for unknown attribute')\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


def test_init_container_wires_tool_pipeline_when_backend_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")
    monkeypatch.setenv("TOOLS__CATALOG_PATH", str(root / "fixtures/catalog/catalog.json"))
    monkeypatch.setenv("TOOLS__SUBAGENTS_DIR", str(root / "config/subagents"))
    monkeypatch.setenv("TOOLS__MAX_STEPS", "3")
    captured = _capture_graph_build(monkeypatch)

    container = init_container(settings=_unconfigured_settings(monkeypatch))

    assert isinstance(container.tool_registry, ToolRegistry)
    assert isinstance(container.policy_evaluator, PolicyEngine)
    assert isinstance(container.executor, Executor)
    assert container.message_service._tool_registry is container.tool_registry
    assert captured["tool_registry"] is container.tool_registry
    assert captured["policy_evaluator"] is container.policy_evaluator
    assert captured["tool_executor"] is container.executor
    assert captured["max_tool_steps"] == 3


def test_init_container_auto_wires_planner_when_backend_and_llm_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")
    monkeypatch.setenv("TOOLS__CATALOG_PATH", str(root / "fixtures/catalog/catalog.json"))
    monkeypatch.setenv("TOOLS__SUBAGENTS_DIR", str(root / "config/subagents"))
    monkeypatch.setenv("LLM__API_KEY", "test-api-key")
    monkeypatch.setenv("LLM__PROVIDER", "openai")
    captured = _capture_graph_build(monkeypatch)

    container = init_container(settings=Settings(_env_file=None))

    assert isinstance(container.planner, Planner)
    assert container.planner._max_steps == 2  # noqa: SLF001
    assert container.planner._timeout_seconds == 15.0  # noqa: SLF001
    assert captured["planner"] is container.planner
    assert captured["max_plan_steps"] == 2
    assert captured["max_plan_duration_seconds"] == 45.0


def test_init_container_leaves_planner_none_without_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")
    monkeypatch.setenv("TOOLS__CATALOG_PATH", str(root / "fixtures/catalog/catalog.json"))
    monkeypatch.setenv("TOOLS__SUBAGENTS_DIR", str(root / "config/subagents"))
    captured = _capture_graph_build(monkeypatch)

    container = init_container(settings=_unconfigured_settings(monkeypatch))

    assert container.planner is None
    assert captured["planner"] is None
    assert captured["max_plan_steps"] == 2
    assert captured["max_plan_duration_seconds"] == 45.0


def test_init_container_leaves_planner_none_without_backend_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("TOOLS__CATALOG_PATH", str(root / "fixtures/catalog/catalog.json"))
    monkeypatch.setenv("TOOLS__SUBAGENTS_DIR", str(root / "config/subagents"))
    monkeypatch.setenv("LLM__API_KEY", "test-api-key")
    monkeypatch.setenv("LLM__PROVIDER", "openai")
    captured = _capture_graph_build(monkeypatch)

    container = init_container(settings=Settings(_env_file=None))

    assert container.planner is None
    assert captured["planner"] is None
    assert captured["tool_registry"] is None


def test_init_container_auto_wires_intent_router_when_llm_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM__API_KEY", "test-api-key")
    monkeypatch.setenv("LLM__PROVIDER", "openai")
    monkeypatch.setenv("ROUTER__MODEL", "tiny-router-model")
    monkeypatch.setenv("ROUTER__MAX_HISTORY_MESSAGES", "4")
    captured = _capture_graph_build(monkeypatch)

    container = init_container(settings=Settings(_env_file=None))

    assert isinstance(container.intent_router, LLMIntentRouter)
    assert captured["intent_router"] is container.intent_router
    assert captured["router_max_history_messages"] == 4
    assert container.intent_router._model == "tiny-router-model"
    assert container.intent_router._max_history_messages == 4


def test_init_container_leaves_intent_router_none_without_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_graph_build(monkeypatch)

    container = init_container(settings=Settings(_env_file=None))

    assert container.intent_router is None
    assert captured["intent_router"] is None
    assert captured["router_max_history_messages"] == 6


def test_init_container_disables_intent_router_when_router_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM__API_KEY", "test-api-key")
    monkeypatch.setenv("LLM__PROVIDER", "openai")
    monkeypatch.setenv("ROUTER__ENABLED", "false")
    captured = _capture_graph_build(monkeypatch)

    container = init_container(settings=Settings(_env_file=None))

    assert container.intent_router is None
    assert captured["intent_router"] is None
    assert captured["llm"] is not None


def test_init_container_respects_explicit_intent_router_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ROUTER__ENABLED", "false")
    captured = _capture_graph_build(monkeypatch)
    explicit_router = object()

    container = init_container(
        settings=Settings(_env_file=None),
        intent_router=explicit_router,  # type: ignore[arg-type]
    )

    assert container.intent_router is explicit_router
    assert captured["intent_router"] is explicit_router


def test_init_container_forwards_explicit_planner_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_graph_build(monkeypatch)
    planner = object()
    reg = object()
    pol = object()
    exe = object()

    container = init_container(
        settings=_unconfigured_settings(monkeypatch),
        tool_registry=reg,  # type: ignore[arg-type]
        policy_evaluator=pol,  # type: ignore[arg-type]
        tool_executor=exe,  # type: ignore[arg-type]
        planner=planner,  # type: ignore[arg-type]
    )

    assert container.planner is planner
    assert captured["planner"] is planner


def test_init_container_keeps_tools_unwired_on_graph_without_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("TOOLS__CATALOG_PATH", str(root / "fixtures/catalog/catalog.json"))
    monkeypatch.setenv("TOOLS__SUBAGENTS_DIR", str(root / "config/subagents"))
    captured = _capture_graph_build(monkeypatch)

    container = init_container(settings=_unconfigured_settings(monkeypatch))

    assert isinstance(container.tool_registry, ToolRegistry)
    assert container.executor is None
    assert container.message_service._tool_registry is None
    assert captured["tool_registry"] is None
    assert captured["policy_evaluator"] is None
    assert captured["tool_executor"] is None


def test_config_validate_works_without_tools_wired(monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "test-backend-token")
    monkeypatch.setenv("TOOLS__CATALOG_PATH", str(root / "fixtures/catalog/catalog.json"))
    monkeypatch.setenv("TOOLS__SUBAGENTS_DIR", str(root / "config/subagents"))

    with TestClient(app) as client:
        container = app.state.container
        assert container.tool_registry is not None
        assert container.executor is None
        assert container.message_service._tool_registry is None

        resp = client.post(
            "/workspaces/ws-1/agents/agent-1/config:validate",
            headers={"Authorization": "Bearer test-backend-token"},
            json={
                "agent_config": {
                    "name": "Customer Experience",
                    "description": "Handles order questions.",
                    "instructions": {
                        "role": "Help customers resolve order questions.",
                        "language_constraints": "Reply in English or Arabic.",
                        "response_format": "Concise and friendly.",
                    },
                    "tools": [
                        {"tool_id": "lookup_order", "requires_approval": False},
                        {"tool_id": "refund_order", "requires_approval": True},
                    ],
                }
            },
        )

    assert resp.status_code == 200
    assert resp.json()["effective_tools"] == {
        "customer_support": ["lookup_order", "refund_order"]
    }


def test_init_container_degrades_gracefully_when_seed_catalog_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")
    monkeypatch.setenv("TOOLS__CATALOG_PATH", str(tmp_path / "missing-catalog.json"))
    captured = _capture_graph_build(monkeypatch)

    with caplog.at_level("WARNING", logger="felops.app.container"):
        container = init_container(settings=_unconfigured_settings(monkeypatch))

    assert container.tool_registry is None
    assert container.policy_evaluator is None
    assert container.executor is None
    assert captured["tool_registry"] is None
    assert "Tool registry disabled: missing seed files" in caplog.text


def test_init_container_forwards_explicit_tool_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_graph_build(monkeypatch)
    reg = object()
    pol = object()
    exe = object()

    container = init_container(
        settings=_unconfigured_settings(monkeypatch),
        tool_registry=reg,  # type: ignore[arg-type]
        policy_evaluator=pol,  # type: ignore[arg-type]
        tool_executor=exe,  # type: ignore[arg-type]
    )

    assert container.tool_registry is reg
    assert container.message_service._tool_registry is reg
    assert container.policy_evaluator is pol
    assert container.executor is exe
    assert captured["tool_registry"] is reg
    assert captured["policy_evaluator"] is pol
    assert captured["tool_executor"] is exe


def test_init_container_wires_catalog_source_when_backend_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")

    container = init_container(settings=_unconfigured_settings(monkeypatch))

    assert isinstance(container.catalog_source, BackendCatalogClient)


def test_init_container_leaves_catalog_source_none_without_backend_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = init_container(settings=_unconfigured_settings(monkeypatch))

    assert container.catalog_source is None


def test_init_container_preserves_explicit_catalog_source_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")
    explicit_source = object()

    container = init_container(
        settings=_unconfigured_settings(monkeypatch),
        catalog_source=explicit_source,  # type: ignore[arg-type]
    )

    assert container.catalog_source is explicit_source


def test_init_container_wires_event_sender_when_backend_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")

    container = init_container(settings=_unconfigured_settings(monkeypatch))

    assert isinstance(container.event_sender, BackendWebhookSender)
    assert container.message_service._event_sender is container.event_sender
    assert container.knowledge_sources is not None
    assert container.knowledge_sources._sender is container.event_sender
    assert container.event_sender._max_attempts == 3
    assert container.event_sender._retry_interval == 0.25
    assert container.event_sender._attempt_timeout == 3.0


def test_init_container_leaves_event_sender_none_without_backend_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = init_container(settings=_unconfigured_settings(monkeypatch))

    assert container.event_sender is None
    assert container.message_service._event_sender is None


def test_init_container_preserves_explicit_event_sender_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")
    explicit_sender = object()

    container = init_container(
        settings=_unconfigured_settings(monkeypatch),
        event_sender=explicit_sender,  # type: ignore[arg-type]
    )

    assert container.event_sender is explicit_sender
    assert container.message_service._event_sender is explicit_sender


def test_lifespan_syncs_catalog_on_startup_and_closes_catalog_source_on_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from felops.domain.tools import CatalogSnapshot

    repo_root = Path(__file__).resolve().parents[3]
    monkeypatch.chdir(repo_root)
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")

    seed_data = json.loads(
        (repo_root / "fixtures" / "catalog" / "catalog.json").read_text(encoding="utf-8")
    )
    for tool in seed_data["tools"]:
        if tool["tool_id"] == "refund_order":
            tool["deprecated"] = True
    fetched_snapshot = CatalogSnapshot.model_validate(seed_data)

    closed: list[str] = []
    orig_close = BackendCatalogClient.close

    async def _fake_fetch(self: BackendCatalogClient) -> CatalogSnapshot:
        return fetched_snapshot

    async def _fake_close(self: BackendCatalogClient) -> None:
        closed.append("catalog_source")
        await orig_close(self)

    monkeypatch.setattr(BackendCatalogClient, "fetch_catalog", _fake_fetch)
    monkeypatch.setattr(BackendCatalogClient, "close", _fake_close)

    with TestClient(app):
        assert app.state.catalog_source_kind == "backend"
        reg = app.state.container.tool_registry
        assert reg is not None
        refund_spec = reg.get("refund_order")
        assert refund_spec is not None
        assert refund_spec.deprecated is True

    assert closed == ["catalog_source"]


def test_lifespan_fails_soft_to_seed_catalog_when_startup_fetch_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from felops.ports.tools import CatalogFetchError

    repo_root = Path(__file__).resolve().parents[3]
    monkeypatch.chdir(repo_root)
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")

    async def _failing_fetch(self: BackendCatalogClient) -> object:
        raise CatalogFetchError("backend unreachable", retryable=True)

    monkeypatch.setattr(BackendCatalogClient, "fetch_catalog", _failing_fetch)

    with TestClient(app):
        assert app.state.catalog_source_kind == "seed"
        reg = app.state.container.tool_registry
        assert reg is not None
        lookup_spec = reg.get("lookup_order")
        refund_spec = reg.get("refund_order")
        assert lookup_spec is not None
        assert refund_spec is not None
        assert refund_spec.deprecated is False


def test_lifespan_startup_sync_against_in_process_mock_backend_and_closes_httpx_client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import json

    import httpx
    from mocks.mock_backend.app import MockBackendConfig
    from mocks.mock_backend.app import create_app as create_mock_backend

    import felops.adapters.connector.catalog as catalog_client_module

    repo_root = Path(__file__).resolve().parents[3]
    seed_data = json.loads(
        (repo_root / "fixtures" / "catalog" / "catalog.json").read_text(encoding="utf-8")
    )
    for tool in seed_data["tools"]:
        if tool["tool_id"] == "refund_order":
            tool["deprecated"] = True
    seed_path = tmp_path / "seed_catalog.json"
    seed_path.write_text(json.dumps(seed_data), encoding="utf-8")

    mock_app = create_mock_backend(
        MockBackendConfig(
            catalog_path=repo_root / "fixtures" / "catalog" / "catalog.json",
            ai_identity_token="dev_ai_token",
        )
    )

    orig_async_client = httpx.AsyncClient
    created_clients: list[httpx.AsyncClient] = []

    def _asgi_async_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        if kwargs.get("base_url") == "http://mock-backend.test":
            kwargs.setdefault("transport", httpx.ASGITransport(app=mock_app))
            client = orig_async_client(*args, **kwargs)
            created_clients.append(client)
            return client
        return orig_async_client(*args, **kwargs)

    monkeypatch.setattr(catalog_client_module.httpx, "AsyncClient", _asgi_async_client)
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend.test")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "test-backend-token")
    monkeypatch.setenv("TOOLS__CATALOG_PATH", str(seed_path))
    monkeypatch.setenv("TOOLS__SUBAGENTS_DIR", str(repo_root / "config" / "subagents"))

    with TestClient(app) as client:
        assert len(created_clients) == 1
        assert created_clients[0].is_closed is False

        resp = client.post(
            "/workspaces/ws-1/agents/agent-1/config:validate",
            headers={"Authorization": "Bearer test-backend-token"},
            json={
                "agent_config": {
                    "name": "Customer Experience",
                    "description": "Handles order questions.",
                    "instructions": {
                        "role": "Help customers resolve order questions.",
                        "language_constraints": "Reply in English or Arabic.",
                        "response_format": "Concise and friendly.",
                    },
                    "tools": [
                        {"tool_id": "lookup_order", "requires_approval": False},
                        {"tool_id": "refund_order", "requires_approval": True},
                    ],
                }
            },
        )
        assert resp.status_code == 200
        # Seed had refund_order deprecated, while mock backend serves it active.
        assert resp.json()["effective_tools"] == {
            "customer_support": ["lookup_order", "refund_order"]
        }

    assert created_clients[0].is_closed is True


def test_init_container_validates_database_config_before_instantiating_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    instantiated: list[str] = []

    monkeypatch.setattr(
        container_module, "TeiEmbeddingModel", lambda *a, **kw: instantiated.append("tei")
    )
    monkeypatch.setattr(
        container_module, "QdrantVectorStore", lambda *a, **kw: instantiated.append("qdrant")
    )
    monkeypatch.setattr(
        container_module, "BackendConnector", lambda *a, **kw: instantiated.append("connector")
    )
    monkeypatch.setattr(
        container_module,
        "BackendCatalogClient",
        lambda *a, **kw: instantiated.append("catalog_source"),
    )

    placeholder_settings = Settings(_env_file=None, database={"url": "placeholder"})
    with pytest.raises(ValueError, match="DATABASE__URL"):
        init_container(settings=placeholder_settings)
    assert instantiated == []

    # Valid Postgres URL in auto mode called synchronously outside an event loop
    # also fails before instantiating external clients.
    sync_pg_settings = Settings(
        _env_file=None,
        database={"url": "postgresql://felops:pw@127.0.0.1:5432/felops"},
    )
    with pytest.raises(RuntimeError, match="running asyncio event loop"):
        init_container(settings=sync_pg_settings)
    assert instantiated == []


@pytest.mark.asyncio
async def test_init_container_postgres_backend_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    # auto without URL -> InMemorySaver and postgres=None
    auto_no_url = init_container(settings=_unconfigured_settings(monkeypatch))
    assert auto_no_url.postgres is None
    assert isinstance(auto_no_url.checkpointer, InMemorySaver)

    # auto with URL -> unopened PostgresPool + AsyncPostgresSaver
    auto_with_url = init_container(
        settings=Settings(
            _env_file=None,
            database={
                "url": "postgresql://felops:pw@127.0.0.1:1/felops",
                "checkpointer_backend": "auto",
            },
        )
    )
    assert isinstance(auto_with_url.postgres, PostgresPool)
    assert auto_with_url.postgres.is_open is False
    assert isinstance(auto_with_url.checkpointer, AsyncPostgresSaver)

    # postgres backend with URL -> PostgresPool + AsyncPostgresSaver
    pg_explicit = init_container(
        settings=Settings(
            _env_file=None,
            database={
                "url": "postgresql://felops:pw@127.0.0.1:1/felops",
                "checkpointer_backend": "postgres",
            },
        )
    )
    assert isinstance(pg_explicit.postgres, PostgresPool)
    assert isinstance(pg_explicit.checkpointer, AsyncPostgresSaver)

    # memory backend with URL -> zero-Postgres by default (postgres=None, InMemorySaver)
    mem_with_url = init_container(
        settings=Settings(
            _env_file=None,
            database={
                "url": "postgresql://felops:pw@127.0.0.1:1/felops",
                "checkpointer_backend": "memory",
            },
        )
    )
    assert mem_with_url.postgres is None
    assert isinstance(mem_with_url.checkpointer, InMemorySaver)

    # memory backend with placeholder URL also succeeds without Postgres
    mem_with_placeholder = init_container(
        settings=Settings(
            _env_file=None,
            database={
                "url": "placeholder",
                "checkpointer_backend": "memory",
            },
        )
    )
    assert mem_with_placeholder.postgres is None
    assert isinstance(mem_with_placeholder.checkpointer, InMemorySaver)

    # Explicit checkpointer and postgres overrides are preserved (even in memory mode)
    explicit_cp = InMemorySaver()
    explicit_pool = PostgresPool(
        PostgresConfig(dsn="postgresql://felops:pw@127.0.0.1:1/felops")
    )
    mem_explicit_pool = init_container(
        settings=Settings(
            _env_file=None,
            database={"checkpointer_backend": "memory"},
        ),
        postgres=explicit_pool,
    )
    assert mem_explicit_pool.postgres is explicit_pool
    assert isinstance(mem_explicit_pool.checkpointer, InMemorySaver)

    overridden = init_container(
        settings=Settings(
            _env_file=None,
            database={
                "url": "postgresql://felops:pw@127.0.0.1:1/other",
                "checkpointer_backend": "postgres",
            },
        ),
        postgres=explicit_pool,
        checkpointer=explicit_cp,
    )
    assert overridden.postgres is explicit_pool
    assert overridden.checkpointer is explicit_cp


@pytest.mark.asyncio
async def test_startup_container_respects_flags_and_noop_without_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import felops.adapters.postgres.checkpointer as pg_checkpointer_module
    import felops.adapters.postgres.migrations as pg_migrations_module

    calls: list[str] = []

    no_pg = init_container(settings=_unconfigured_settings(monkeypatch))
    await startup_container(no_pg)

    async def _fake_run_migrations(pool: PostgresPool) -> list[int]:
        calls.append("migrate")
        return [1]

    async def _fake_setup_cp(cp: object) -> None:
        calls.append("setup_cp")

    monkeypatch.setattr(pg_migrations_module, "run_migrations", _fake_run_migrations)
    monkeypatch.setattr(pg_checkpointer_module, "setup_postgres_checkpointer", _fake_setup_cp)

    pool = PostgresPool(PostgresConfig(dsn="postgresql://felops:pw@127.0.0.1:1/felops"))
    monkeypatch.setattr(pool, "open", lambda: _async_record(calls, "open"))

    c_all = init_container(
        settings=Settings(
            _env_file=None,
            database={"url": "postgresql://felops:pw@127.0.0.1:1/felops"},
        ),
        postgres=pool,
    )
    await startup_container(c_all)
    assert calls == ["open", "migrate", "setup_cp"]

    calls.clear()
    c_flags_off = init_container(
        settings=Settings(
            _env_file=None,
            database={
                "url": "postgresql://felops:pw@127.0.0.1:1/felops",
                "run_migrations_on_startup": False,
                "setup_checkpointer_on_startup": False,
            },
        ),
        postgres=pool,
    )
    await startup_container(c_flags_off)
    assert calls == ["open"]

    calls.clear()
    c_memory = init_container(
        settings=Settings(
            _env_file=None,
            database={
                "url": "postgresql://felops:pw@127.0.0.1:1/felops",
                "checkpointer_backend": "memory",
            },
        ),
        postgres=pool,
    )
    await startup_container(c_memory)
    assert calls == ["open", "migrate"]


async def _async_record(events: list[str], label: str) -> None:
    events.append(label)


def test_lifespan_startup_order_and_lifo_teardown_closes_postgres_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import felops.adapters.postgres.checkpointer as pg_checkpointer_module
    import felops.adapters.postgres.migrations as pg_migrations_module
    import felops.api.main as main_module

    events: list[str] = []
    monkeypatch.setenv("DATABASE__URL", "postgresql://felops:pw@127.0.0.1:1/felops")
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")

    async def _fake_open(self: PostgresPool) -> None:
        events.append("postgres.open")
        self._is_open = True

    async def _fake_close(self: PostgresPool) -> None:
        events.append("postgres.close")
        self._is_open = False

    async def _fake_run_migrations(pool: PostgresPool) -> list[int]:
        events.append("run_migrations")
        return [1]

    async def _fake_setup_cp(cp: object) -> None:
        events.append("checkpointer.setup")

    async def _fake_sync_catalog(source: object, registry: object) -> bool:
        events.append("sync_catalog_on_startup")
        return False

    orig_msg_shutdown = MessageService.shutdown
    orig_bus_close = EventBus.close
    orig_emb_close = TeiEmbeddingModel.close

    async def _tracked_msg_shutdown(self: MessageService) -> None:
        events.append("message_service.shutdown")
        await orig_msg_shutdown(self)

    async def _tracked_bus_close(self: EventBus) -> None:
        events.append("event_bus.close")
        await orig_bus_close(self)

    async def _tracked_emb_close(self: TeiEmbeddingModel) -> None:
        events.append("embedding.close")
        await orig_emb_close(self)

    orig_webhook_close = BackendWebhookSender.close

    async def _tracked_webhook_close(self: BackendWebhookSender) -> None:
        events.append("event_sender.close")
        await orig_webhook_close(self)

    monkeypatch.setattr(PostgresPool, "open", _fake_open)
    monkeypatch.setattr(PostgresPool, "close", _fake_close)
    monkeypatch.setattr(pg_migrations_module, "run_migrations", _fake_run_migrations)
    monkeypatch.setattr(pg_checkpointer_module, "setup_postgres_checkpointer", _fake_setup_cp)
    monkeypatch.setattr(main_module, "sync_catalog_on_startup", _fake_sync_catalog)
    monkeypatch.setattr(MessageService, "shutdown", _tracked_msg_shutdown)
    monkeypatch.setattr(EventBus, "close", _tracked_bus_close)
    monkeypatch.setattr(TeiEmbeddingModel, "close", _tracked_emb_close)
    monkeypatch.setattr(BackendWebhookSender, "close", _tracked_webhook_close)

    with TestClient(app):
        assert isinstance(app.state.postgres, PostgresPool)
        req = Request({"type": "http", "app": app})
        assert get_postgres(req) is app.state.postgres
        assert events == [
            "postgres.open",
            "run_migrations",
            "checkpointer.setup",
            "sync_catalog_on_startup",
        ]

    assert app.state.postgres is None
    assert events.index("message_service.shutdown") < events.index("event_bus.close")
    assert events.index("event_bus.close") < events.index("embedding.close")
    assert events.index("embedding.close") < events.index("event_sender.close")
    assert events.index("event_sender.close") < events.index("postgres.close")
    assert events[-1] == "postgres.close"


def test_lifespan_closes_postgres_and_clears_state_if_startup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import felops.adapters.postgres.migrations as pg_migrations_module

    events: list[str] = []
    monkeypatch.setenv("DATABASE__URL", "postgresql://felops:pw@127.0.0.1:1/felops")

    async def _fake_open(self: PostgresPool) -> None:
        events.append("postgres.open")

    async def _fake_close(self: PostgresPool) -> None:
        events.append("postgres.close")

    async def _failing_migrations(pool: PostgresPool) -> list[int]:
        events.append("run_migrations_fail")
        raise RuntimeError("migration failed")

    monkeypatch.setattr(PostgresPool, "open", _fake_open)
    monkeypatch.setattr(PostgresPool, "close", _fake_close)
    monkeypatch.setattr(pg_migrations_module, "run_migrations", _failing_migrations)

    with pytest.raises(RuntimeError, match="migration failed"):
        with TestClient(app):
            pass

    assert events == ["postgres.open", "run_migrations_fail", "postgres.close"]
    assert app.state.postgres is None


def test_lifespan_memory_backend_ignores_database_url_without_opening_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE__URL", "postgresql://felops:pw@127.0.0.1:1/felops")
    monkeypatch.setenv("DATABASE__CHECKPOINTER_BACKEND", "memory")

    async def _forbid_open(self: PostgresPool) -> None:
        raise AssertionError("PostgresPool.open should not be called in memory mode")

    monkeypatch.setattr(PostgresPool, "open", _forbid_open)

    with TestClient(app):
        assert app.state.postgres is None
        assert isinstance(app.state.container.checkpointer, InMemorySaver)


def test_importing_app_and_api_modules_does_not_load_postgres_vendors() -> None:
    script = (
        "import sys\n"
        "import felops.app.settings\n"
        "import felops.app.container\n"
        "import felops.api.deps\n"
        "import felops.api.main\n"
        "forbidden = ('psycopg', 'psycopg_pool', 'langgraph_checkpoint_postgres', "
        "'langgraph.checkpoint.postgres')\n"
        "loaded = [name for name in sys.modules if name.startswith(forbidden)]\n"
        "assert not loaded, f'Unexpected Postgres vendor modules loaded: {loaded}'\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


def test_get_postgres_uninitialized_raises() -> None:
    empty_app = FastAPI()
    req = Request({"type": "http", "app": empty_app})
    with pytest.raises(RuntimeError, match="PostgresPool has not been initialized"):
        get_postgres(req)


def test_init_container_wires_in_memory_ledger_into_executor_when_postgres_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from felops.services.ledger import InMemoryLedger

    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")
    monkeypatch.setenv("TOOLS__CATALOG_PATH", str(root / "fixtures/catalog/catalog.json"))
    monkeypatch.setenv("TOOLS__SUBAGENTS_DIR", str(root / "config/subagents"))
    captured = _capture_graph_build(monkeypatch)

    container = init_container(settings=_unconfigured_settings(monkeypatch))

    assert container.postgres is None
    assert isinstance(container.ledger, InMemoryLedger)
    assert isinstance(container.executor, Executor)
    assert container.executor._ledger is container.ledger
    assert captured["tool_executor"] is container.executor


def test_init_container_wires_postgres_ledger_sharing_injected_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from felops.adapters.postgres import PostgresLedger

    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")
    monkeypatch.setenv("TOOLS__CATALOG_PATH", str(root / "fixtures/catalog/catalog.json"))
    monkeypatch.setenv("TOOLS__SUBAGENTS_DIR", str(root / "config/subagents"))
    fake_pool = SimpleNamespace()
    captured = _capture_graph_build(monkeypatch)

    container = init_container(
        settings=_unconfigured_settings(monkeypatch),
        checkpointer=InMemorySaver(),
        postgres=fake_pool,  # type: ignore[arg-type]
    )

    assert container.postgres is fake_pool
    assert isinstance(container.ledger, PostgresLedger)
    assert container.ledger._pool is fake_pool
    assert isinstance(container.executor, Executor)
    assert container.executor._ledger is container.ledger
    assert captured["tool_executor"] is container.executor


def test_init_container_uses_explicit_ledger_and_wires_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from felops.services.ledger import InMemoryLedger

    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("BACKEND__URL", "http://mock-backend:8080")
    monkeypatch.setenv("AUTH__AI_IDENTITY_TOKEN", "dev_ai_token")
    monkeypatch.setenv("TOOLS__CATALOG_PATH", str(root / "fixtures/catalog/catalog.json"))
    monkeypatch.setenv("TOOLS__SUBAGENTS_DIR", str(root / "config/subagents"))
    custom_ledger = InMemoryLedger()
    captured = _capture_graph_build(monkeypatch)

    container = init_container(
        settings=_unconfigured_settings(monkeypatch),
        ledger=custom_ledger,
    )

    assert container.ledger is custom_ledger
    assert isinstance(container.executor, Executor)
    assert container.executor._ledger is custom_ledger
    assert captured["tool_executor"] is container.executor


def test_resolve_chunker_selects_configured_strategy_and_respects_injection() -> None:
    heading_settings = Settings(
        _env_file=None,
        ingestion=IngestionSettings(
            chunking=IngestionChunkingSettings(
                strategy="heading",
                chunk_size=800,
                chunk_overlap=80,
                include_heading_context=False,
            )
        ),
    )
    heading = _resolve_chunker(heading_settings)
    assert isinstance(heading, HeadingAwareChunker)
    assert heading.config == ChunkingConfig(chunk_size=800, chunk_overlap=80)
    assert heading.include_heading_context is False
    assert heading.index_identity == "heading-v1:size=800:overlap=80:ctx=0"

    fixed_settings = Settings(
        _env_file=None,
        ingestion=IngestionSettings(
            chunking=IngestionChunkingSettings(
                strategy="fixed",
                chunk_size=500,
                chunk_overlap=50,
            )
        ),
    )
    fixed = _resolve_chunker(fixed_settings)
    assert isinstance(fixed, FixedSizeChunker)
    assert fixed.config == ChunkingConfig(chunk_size=500, chunk_overlap=50)
    assert fixed.index_identity == "fixed-v0:size=500:overlap=50"

    injected: Chunker = FixedSizeChunker(ChunkingConfig(chunk_size=200, chunk_overlap=0))
    assert _resolve_chunker(heading_settings, injected) is injected


def test_init_container_wires_configured_heading_chunker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    monkeypatch.setenv("INGESTION__CHUNKING__STRATEGY", "heading")
    monkeypatch.setenv("INGESTION__CHUNKING__CHUNK_SIZE", "750")
    monkeypatch.setenv("INGESTION__CHUNKING__CHUNK_OVERLAP", "75")
    monkeypatch.setenv("INGESTION__CHUNKING__INCLUDE_HEADING_CONTEXT", "false")

    container = init_container(settings=Settings(_env_file=None))

    assert container.ingestion is not None
    chunker = container.ingestion.chunker
    assert isinstance(chunker, HeadingAwareChunker)
    assert chunker.config == ChunkingConfig(chunk_size=750, chunk_overlap=75)
    assert chunker.include_heading_context is False


def test_init_container_switches_to_fixed_chunker_via_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    monkeypatch.setenv("INGESTION__CHUNKING__STRATEGY", "fixed")
    monkeypatch.setenv("INGESTION__CHUNKING__CHUNK_SIZE", "400")
    monkeypatch.setenv("INGESTION__CHUNKING__CHUNK_OVERLAP", "40")

    container = init_container(settings=Settings(_env_file=None))

    assert container.ingestion is not None
    chunker = container.ingestion.chunker
    assert isinstance(chunker, FixedSizeChunker)
    assert chunker.config == ChunkingConfig(chunk_size=400, chunk_overlap=40)


def test_init_container_uses_injected_chunker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    injected = HeadingAwareChunker(ChunkingConfig(chunk_size=300, chunk_overlap=30))

    container = init_container(
        settings=Settings(_env_file=None),
        chunker=injected,
    )

    assert container.ingestion is not None
    assert container.ingestion.chunker is injected


def test_init_container_wires_backend_webhook_timeout_into_event_sender(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = init_container(
        settings=Settings(
            _env_file=None,
            backend={"url": "http://mock-backend:8080", "webhook_timeout": 10.0},
            auth={"ai_identity_token": "dev_ai_token"},
        )
    )

    assert isinstance(container.event_sender, BackendWebhookSender)
    assert container.event_sender._attempt_timeout == 10.0


def test_configure_logging_sets_info_and_adds_handler_only_when_unconfigured() -> None:
    import felops.api.main as main_module

    felops_logger = logging.getLogger("felops")
    root_logger = logging.getLogger()
    orig_level = felops_logger.level
    orig_felops_handlers = list(felops_logger.handlers)
    orig_root_handlers = list(root_logger.handlers)
    try:
        felops_logger.setLevel(logging.NOTSET)
        felops_logger.handlers.clear()
        root_logger.handlers.clear()

        main_module._configure_logging()

        assert felops_logger.level == logging.INFO
        assert len(felops_logger.handlers) == 1
        assert isinstance(felops_logger.handlers[0], logging.StreamHandler)

        # Calling again or when root already has handlers does not attach duplicate handlers.
        main_module._configure_logging()
        assert len(felops_logger.handlers) == 1

        felops_logger.handlers.clear()
        root_logger.addHandler(logging.NullHandler())
        main_module._configure_logging()
        assert felops_logger.handlers == []
    finally:
        felops_logger.setLevel(orig_level)
        felops_logger.handlers[:] = orig_felops_handlers
        root_logger.handlers[:] = orig_root_handlers

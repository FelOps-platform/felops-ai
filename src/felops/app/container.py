"""Application dependency container (process-lifetime singletons)."""

from __future__ import annotations

from dataclasses import dataclass

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from felops.adapters.connector import BackendConnector
from felops.adapters.embedding import TeiEmbeddingModel
from felops.adapters.ingestion.chunker import FixedSizeChunker
from felops.adapters.ingestion.fetcher import HttpSourceFetcher
from felops.adapters.prompts.file_store import FilePromptStore
from felops.adapters.vector import QdrantVectorStore
from felops.app.settings import Settings
from felops.domain.ingestion import SourceType
from felops.orchestrator.graph import build_graph
from felops.ports.connector import Connector
from felops.ports.embedding import EmbeddingModel
from felops.ports.ingestion import ImageStore, VisionClient
from felops.ports.llm import LLMProvider
from felops.ports.prompts import PromptStore
from felops.ports.retrieval import RetrievalStrategy
from felops.ports.vector import VectorStore
from felops.services.event_bus import EventBus
from felops.services.ingestion.pipeline import IngestionPipeline
from felops.services.knowledge_sources import InMemorySourceStore, KnowledgeSourceService
from felops.services.message_service import MessageService
from felops.services.retrieval.dense import DenseRetriever


@dataclass
class Container:
    settings: Settings
    checkpointer: BaseCheckpointSaver
    graph: CompiledStateGraph
    message_service: MessageService
    event_bus: EventBus
    embedding: EmbeddingModel | None = None
    vector_store: VectorStore | None = None
    connector: Connector | None = None
    ingestion: IngestionPipeline | None = None
    knowledge_sources: KnowledgeSourceService | None = None


def _resolve_connector(
    settings: Settings,
    connector: Connector | None,
) -> Connector | None:
    if connector is not None or settings.backend.url is None:
        return connector
    config = settings.backend.to_backend_connector_config(
        ai_identity_token=settings.auth.ai_identity_token,
    )
    return BackendConnector(config)


def _resolve_vision_client(
    settings: Settings,
    vision_client: VisionClient | None,
) -> VisionClient | None:
    if vision_client is not None:
        return vision_client
    try:
        vision_config = settings.ingestion.vision.to_vision_config()
    except ValueError:
        return None
    # Keep LiteLLM and its vendor dependencies off the API import path when
    # no usable vision API key/provider/model configuration is available.
    from felops.adapters.ingestion.vision import LiteLLMVisionClient

    return LiteLLMVisionClient(**vision_config)


def init_container(
    settings: Settings | None = None,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    embedding: EmbeddingModel | None = None,
    vector_store: VectorStore | None = None,
    connector: Connector | None = None,
    llm: LLMProvider | None = None,
    prompt_store: PromptStore | None = None,
    retriever: RetrievalStrategy | None = None,
    event_bus: EventBus | None = None,
    vision_client: VisionClient | None = None,
    image_store: ImageStore | None = None,
) -> Container:
    """Build the process-level container once.

    Checkpointer construction is owned by build_graph().  When
    ``settings.embedding.url`` is configured and no ``embedding`` adapter is
    supplied, a ``TeiEmbeddingModel`` is wired from
    ``settings.embedding.to_tei_config()``.
    """
    resolved_settings = settings if settings is not None else Settings()
    resolved_event_bus = event_bus if event_bus is not None else EventBus()

    resolved_prompt_store = prompt_store
    if resolved_prompt_store is None:
        prompts_root = resolved_settings.prompts.resolve_root()
        if prompts_root.is_dir():
            resolved_prompt_store = FilePromptStore(prompts_root)

    resolved_llm = llm
    if resolved_llm is None:
        try:
            llm_config = resolved_settings.llm.to_litellm_config()
        except ValueError:
            llm_config = None
        if llm_config is not None:
            # Keep LiteLLM and its vendor dependencies off the API import path
            # when no usable API key/provider configuration is available.
            from felops.adapters.llm.litellm import LiteLLMProvider

            resolved_llm = LiteLLMProvider(**llm_config)

    resolved_embedding = embedding
    if resolved_embedding is None and resolved_settings.embedding.url is not None:
        resolved_embedding = TeiEmbeddingModel(resolved_settings.embedding.to_tei_config())

    resolved_vector_store = vector_store
    if resolved_vector_store is None and resolved_settings.vector.url is not None:
        resolved_vector_store = QdrantVectorStore(resolved_settings.vector.to_qdrant_config())

    resolved_connector = _resolve_connector(resolved_settings, connector)

    resolved_retriever = retriever
    if (
        resolved_retriever is None
        and resolved_embedding is not None
        and resolved_vector_store is not None
    ):
        resolved_retriever = DenseRetriever(resolved_embedding, resolved_vector_store)

    graph = build_graph(
        checkpointer=checkpointer,
        llm=resolved_llm,
        prompt_store=resolved_prompt_store,
        retriever=resolved_retriever,
    )
    if graph.checkpointer is None:
        raise RuntimeError("Graph was built without a checkpointer.")

    ingestion = None
    if resolved_embedding is not None and resolved_vector_store is not None:
        # Defer importing pdfplumber/pypdfium2 until ingestion is enabled.
        from felops.adapters.ingestion.image_store import LocalFileImageStore
        from felops.adapters.ingestion.pdf_parser import LightweightPdfParser

        fetch_settings = resolved_settings.ingestion.fetch
        fetcher = HttpSourceFetcher(
            timeout_seconds=fetch_settings.timeout_seconds,
            max_bytes=fetch_settings.max_bytes,
            max_pdf_bytes=fetch_settings.max_pdf_bytes,
            allowed_hosts=frozenset(fetch_settings.allowed_hosts) or None,
            allow_private_hosts=frozenset(fetch_settings.allow_private_hosts),
            allowed_content_types=frozenset(fetch_settings.allowed_content_types),
            require_https=fetch_settings.require_https,
        )
        resolved_image_store = (
            image_store
            if image_store is not None
            else LocalFileImageStore(resolved_settings.ingestion.image_store.resolve_root())
        )
        resolved_vision_client = _resolve_vision_client(resolved_settings, vision_client)
        pdf_parser = LightweightPdfParser(
            vision_client=resolved_vision_client,
            image_store=resolved_image_store,
            config=resolved_settings.ingestion.pdf.to_pdf_parser_config(),
        )
        ingestion = IngestionPipeline(
            resolved_embedding,
            resolved_vector_store,
            text_fetcher=fetcher,
            source_fetcher=fetcher,
            parsers={SourceType.PDF: pdf_parser},
            chunker=FixedSizeChunker(),
            max_bytes=fetch_settings.max_bytes,
            max_extracted_chars=resolved_settings.ingestion.pdf.max_extracted_chars,
        )

    knowledge_sources = None
    if ingestion is not None:
        knowledge_sources = KnowledgeSourceService(store=InMemorySourceStore(), pipeline=ingestion)

    return Container(
        settings=resolved_settings,
        checkpointer=graph.checkpointer,
        graph=graph,
        message_service=MessageService(graph, event_bus=resolved_event_bus),
        event_bus=resolved_event_bus,
        embedding=resolved_embedding,
        vector_store=resolved_vector_store,
        connector=resolved_connector,
        ingestion=ingestion,
        knowledge_sources=knowledge_sources,
    )

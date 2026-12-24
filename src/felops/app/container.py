"""Application dependency container (process-lifetime singletons)."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from felops.adapters.connector import (
    BackendCatalogClient,
    BackendConnector,
    BackendWebhookSender,
)
from felops.adapters.embedding import TeiEmbeddingModel
from felops.adapters.ingestion.chunker import FixedSizeChunker
from felops.adapters.ingestion.fetcher import HttpSourceFetcher
from felops.adapters.ingestion.heading_chunker import HeadingAwareChunker
from felops.adapters.prompts.file_store import FilePromptStore
from felops.adapters.vector import QdrantVectorStore
from felops.app.settings import Settings, VisionConfig
from felops.domain.ingestion import SourceType
from felops.orchestrator.graph import build_graph
from felops.ports.connector import Connector
from felops.ports.conversations import ConversationManagerPort, ConversationRepository
from felops.ports.embedding import EmbeddingModel
from felops.ports.events import EventSender
from felops.ports.ingestion import Chunker, ImageStore, VisionClient
from felops.ports.jobs import JobRepository
from felops.ports.knowledge_sources import KnowledgeSourceRepository
from felops.ports.ledger import IdempotencyLedger
from felops.ports.llm import LLMProvider
from felops.ports.planner import PlannerPort
from felops.ports.policy import PolicyEvaluator
from felops.ports.prompts import PromptStore
from felops.ports.retrieval import RetrievalStrategy
from felops.ports.router import IntentRouterPort
from felops.ports.tools import CatalogSource, ToolExecutor, ToolRegistryPort
from felops.ports.vector import VectorStore
from felops.services.conversation_manager import (
    ConversationManager,
    InMemoryConversationRepository,
)
from felops.services.event_bus import EventBus
from felops.services.executor import Executor, ExecutorOptions
from felops.services.ingestion.pipeline import IngestionPipeline
from felops.services.jobs import InMemoryJobRepository
from felops.services.knowledge_sources import (
    InMemoryKnowledgeSourceRepository,
    KnowledgeSourceService,
)
from felops.services.ledger import InMemoryLedger
from felops.services.message_service import MessageService
from felops.services.planner import Planner
from felops.services.policy import PolicyEngine
from felops.services.retrieval.dense import DenseRetriever
from felops.services.router import LLMIntentRouter
from felops.services.tool_registry import ToolRegistry

if TYPE_CHECKING:
    from felops.adapters.postgres.config import PostgresConfig
    from felops.adapters.postgres.pool import PostgresPool

logger = logging.getLogger(__name__)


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
    catalog_source: CatalogSource | None = None
    event_sender: EventSender | None = None
    ingestion: IngestionPipeline | None = None
    knowledge_sources: KnowledgeSourceService | None = None
    tool_registry: ToolRegistryPort | None = None
    policy_evaluator: PolicyEvaluator | None = None
    planner: PlannerPort | None = None
    intent_router: IntentRouterPort | None = None
    executor: ToolExecutor | None = None
    postgres: PostgresPool | None = None
    jobs: JobRepository | None = None
    ledger: IdempotencyLedger | None = None
    conversation_repository: ConversationRepository | None = None
    conversation_manager: ConversationManagerPort | None = None


def _resolve_chunker(
    settings: Settings,
    chunker: Chunker | None = None,
) -> Chunker:
    """Select the configured chunker adapter unless one was injected."""
    if chunker is not None:
        return chunker
    chunking = settings.ingestion.chunking
    config = chunking.to_chunking_config()
    if chunking.strategy == "fixed":
        return FixedSizeChunker(config)
    return HeadingAwareChunker(
        config,
        include_heading_context=chunking.include_heading_context,
    )


def _resolve_tool_registry(
    settings: Settings,
    tool_registry: ToolRegistryPort | None,
) -> ToolRegistryPort | None:
    """Load the seed catalog and manifests; a missing seed degrades to no tools."""
    if tool_registry is not None:
        return tool_registry
    catalog_path = settings.tools.resolve_catalog_path()
    subagents_dir = settings.tools.resolve_subagents_dir()
    if not catalog_path.is_file() or not subagents_dir.is_dir():
        logger.warning(
            "Tool registry disabled: missing seed files (catalog=%s, subagents=%s)",
            catalog_path.name,
            subagents_dir.name,
        )
        return None
    return ToolRegistry.from_files(catalog_path, subagents_dir)


def _resolve_vision_config(
    settings: Settings,
    vision_client: VisionClient | None,
) -> VisionConfig | None:
    if vision_client is not None or not settings.ingestion.vision.is_configured:
        return None
    return settings.ingestion.vision.to_vision_config()


def _resolve_vision_client(
    settings: Settings,
    vision_client: VisionClient | None,
    vision_config: VisionConfig | None = None,
) -> VisionClient | None:
    if vision_client is not None:
        return vision_client
    resolved_config = (
        vision_config
        if vision_config is not None
        else _resolve_vision_config(settings, vision_client)
    )
    if resolved_config is None:
        return None
    # Keep LiteLLM and its vendor dependencies off the API import path when
    # no usable vision API key/provider/model configuration is available.
    from felops.adapters.ingestion.vision import LiteLLMVisionClient

    return LiteLLMVisionClient(**resolved_config.to_client_kwargs())


def init_container(
    settings: Settings | None = None,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    postgres: PostgresPool | None = None,
    embedding: EmbeddingModel | None = None,
    vector_store: VectorStore | None = None,
    connector: Connector | None = None,
    catalog_source: CatalogSource | None = None,
    llm: LLMProvider | None = None,
    prompt_store: PromptStore | None = None,
    retriever: RetrievalStrategy | None = None,
    event_bus: EventBus | None = None,
    vision_client: VisionClient | None = None,
    image_store: ImageStore | None = None,
    tool_registry: ToolRegistryPort | None = None,
    policy_evaluator: PolicyEvaluator | None = None,
    planner: PlannerPort | None = None,
    intent_router: IntentRouterPort | None = None,
    tool_executor: ToolExecutor | None = None,
    chunker: Chunker | None = None,
    jobs: JobRepository | None = None,
    event_sender: EventSender | None = None,
    ledger: IdempotencyLedger | None = None,
    conversation_repository: ConversationRepository | None = None,
    conversation_manager: ConversationManagerPort | None = None,
) -> Container:
    """Build the process-level container once.

    Checkpointer construction falls back to ``InMemorySaver`` inside
    ``build_graph()`` unless Postgres checkpointing is active. When
    ``settings.embedding.url`` is configured and no ``embedding`` adapter is
    supplied, a ``TeiEmbeddingModel`` is wired from
    ``settings.embedding.to_tei_config()``.
    """
    resolved_settings = settings if settings is not None else Settings()
    resolved_event_bus = event_bus if event_bus is not None else EventBus()

    # Validate all external adapter configs before instantiating clients so
    # startup failures never leave unclosed httpx/Qdrant clients behind.
    db_settings = resolved_settings.database
    postgres_config: PostgresConfig | None = None
    if (
        postgres is None
        and db_settings.checkpointer_backend != "memory"
        and (db_settings.checkpointer_backend == "postgres" or db_settings.url is not None)
    ):
        postgres_config = db_settings.to_postgres_config()
    wants_postgres_checkpointer = (
        checkpointer is None
        and db_settings.checkpointer_backend in ("auto", "postgres")
        and (postgres is not None or postgres_config is not None)
    )
    if wants_postgres_checkpointer:
        try:
            asyncio.get_running_loop()
        except RuntimeError as exc:
            raise RuntimeError(
                "Postgres checkpointer requires a running asyncio event loop; "
                "call init_container() inside an async context or FastAPI lifespan"
            ) from exc

    prompts_root = resolved_settings.prompts.resolve_root()
    llm_config: dict[str, Any] | None = None
    if llm is None:
        try:
            llm_config = resolved_settings.llm.to_litellm_config()
        except ValueError:
            llm_config = None

    tei_config = (
        resolved_settings.embedding.to_tei_config()
        if embedding is None and resolved_settings.embedding.url is not None
        else None
    )
    qdrant_config = (
        resolved_settings.vector.to_qdrant_config()
        if vector_store is None and resolved_settings.vector.url is not None
        else None
    )
    connector_config = (
        resolved_settings.backend.to_backend_connector_config(
            ai_identity_token=resolved_settings.auth.ai_identity_token,
        )
        if (connector is None or catalog_source is None or event_sender is None)
        and resolved_settings.backend.url is not None
        else None
    )
    vision_config = _resolve_vision_config(resolved_settings, vision_client)
    resolved_tool_registry = _resolve_tool_registry(resolved_settings, tool_registry)

    ingestion_enabled = (embedding is not None or tei_config is not None) and (
        vector_store is not None or qdrant_config is not None
    )
    fetcher: HttpSourceFetcher | None = None
    pdf_parser_config = None
    docx_parser_config = None
    url_parser_config = None
    image_store_root = None
    if ingestion_enabled:
        fetch_settings = resolved_settings.ingestion.fetch
        fetcher = HttpSourceFetcher(
            timeout_seconds=fetch_settings.timeout_seconds,
            max_bytes=fetch_settings.max_bytes,
            max_pdf_bytes=fetch_settings.max_pdf_bytes,
            max_docx_bytes=fetch_settings.max_docx_bytes,
            max_url_bytes=fetch_settings.max_url_bytes,
            allowed_hosts=frozenset(fetch_settings.allowed_hosts) or None,
            allow_private_hosts=frozenset(fetch_settings.allow_private_hosts),
            url_allowed_hosts=frozenset(fetch_settings.url_allowed_hosts) or None,
            url_allow_private_hosts=frozenset(fetch_settings.url_allow_private_hosts),
            allowed_content_types=frozenset(fetch_settings.allowed_content_types),
            require_https=fetch_settings.require_https,
            url_require_https=fetch_settings.url_require_https,
            url_max_redirects=fetch_settings.url_max_redirects,
            url_user_agent=fetch_settings.url_user_agent,
        )
        pdf_parser_config = resolved_settings.ingestion.pdf.to_pdf_parser_config()
        docx_parser_config = resolved_settings.ingestion.docx.to_docx_parser_config()
        url_parser_config = resolved_settings.ingestion.url.to_url_parser_config()
        if image_store is None:
            image_store_root = resolved_settings.ingestion.image_store.resolve_root()

    resolved_prompt_store = prompt_store
    if resolved_prompt_store is None and prompts_root.is_dir():
        resolved_prompt_store = FilePromptStore(prompts_root)

    resolved_llm = llm
    if resolved_llm is None and llm_config is not None:
        # Keep LiteLLM and its vendor dependencies off the API import path
        # when no usable API key/provider configuration is available.
        from felops.adapters.llm.litellm import LiteLLMProvider

        resolved_llm = LiteLLMProvider(**llm_config)

    resolved_postgres: PostgresPool | None
    if postgres is not None:
        resolved_postgres = postgres
    elif postgres_config is not None:
        from felops.adapters.postgres.pool import PostgresPool

        resolved_postgres = PostgresPool(postgres_config)
    else:
        resolved_postgres = None

    resolved_checkpointer: BaseCheckpointSaver | None
    if checkpointer is not None:
        resolved_checkpointer = checkpointer
    elif wants_postgres_checkpointer:
        from felops.adapters.postgres.checkpointer import build_postgres_checkpointer

        assert resolved_postgres is not None
        resolved_checkpointer = build_postgres_checkpointer(resolved_postgres)
    else:
        resolved_checkpointer = None

    resolved_embedding = (
        embedding
        if embedding is not None
        else (TeiEmbeddingModel(tei_config) if tei_config else None)
    )
    resolved_vector_store = (
        vector_store
        if vector_store is not None
        else (QdrantVectorStore(qdrant_config) if qdrant_config else None)
    )
    resolved_connector = (
        connector
        if connector is not None
        else (BackendConnector(connector_config) if connector_config else None)
    )
    resolved_catalog_source = (
        catalog_source
        if catalog_source is not None
        else (BackendCatalogClient(connector_config) if connector_config else None)
    )
    resolved_event_sender = (
        event_sender
        if event_sender is not None
        else (
            BackendWebhookSender(
                connector_config,
                timeout=resolved_settings.backend.webhook_timeout,
                max_attempts=resolved_settings.backend.webhook_max_attempts,
                retry_interval=resolved_settings.backend.webhook_retry_interval,
            )
            if connector_config
            else None
        )
    )

    resolved_policy = policy_evaluator
    if resolved_policy is None and resolved_tool_registry is not None:
        resolved_policy = PolicyEngine(resolved_tool_registry)
    resolved_ledger: IdempotencyLedger
    if ledger is not None:
        resolved_ledger = ledger
    elif resolved_postgres is not None:
        from felops.adapters.postgres.ledger import PostgresLedger

        resolved_ledger = PostgresLedger(resolved_postgres)
    else:
        resolved_ledger = InMemoryLedger()
    resolved_executor = tool_executor
    if (
        resolved_executor is None
        and resolved_tool_registry is not None
        and resolved_connector is not None
    ):
        resolved_executor = Executor(
            resolved_tool_registry,
            resolved_connector,
            options=ExecutorOptions(ledger=resolved_ledger),
        )
    # Offer tools to the model only when something can actually run them, so a
    # RAG-only deployment (no BACKEND__URL) never proposes unexecutable calls.
    tools_wired = resolved_executor is not None and resolved_policy is not None

    resolved_retriever = retriever
    if (
        resolved_retriever is None
        and resolved_embedding is not None
        and resolved_vector_store is not None
    ):
        resolved_retriever = DenseRetriever(resolved_embedding, resolved_vector_store)

    resolved_planner: PlannerPort | None
    if planner is not None:
        resolved_planner = planner
    elif resolved_llm is not None and resolved_tool_registry is not None and tools_wired:
        resolved_planner = Planner(
            resolved_llm,
            resolved_tool_registry,
            resolved_prompt_store,
            max_steps=resolved_settings.planner.max_steps,
            timeout_seconds=resolved_settings.planner.plan_timeout_seconds,
        )
    else:
        resolved_planner = None

    resolved_intent_router: IntentRouterPort | None
    if intent_router is not None:
        resolved_intent_router = intent_router
    elif resolved_llm is not None and resolved_settings.router.enabled:
        router_settings = resolved_settings.router
        resolved_intent_router = LLMIntentRouter(
            resolved_llm,
            resolved_prompt_store,
            model=router_settings.model,
            timeout_seconds=router_settings.timeout_seconds,
            max_tokens=router_settings.max_tokens,
            max_history_messages=router_settings.max_history_messages,
            max_message_chars=router_settings.max_message_chars,
            max_history_message_chars=router_settings.max_history_message_chars,
            retry_on_transient=router_settings.retry_on_transient,
        )
    else:
        resolved_intent_router = None

    resolved_conv_repo: ConversationRepository | None
    resolved_conversation_manager: ConversationManagerPort
    if conversation_manager is not None:
        resolved_conv_repo = conversation_repository
        resolved_conversation_manager = conversation_manager
    else:
        if conversation_repository is not None:
            resolved_conv_repo = conversation_repository
        elif resolved_postgres is not None:
            from felops.adapters.postgres.conversations import (
                PostgresConversationRepository,
            )

            resolved_conv_repo = PostgresConversationRepository(resolved_postgres)
        else:
            resolved_conv_repo = InMemoryConversationRepository()
        resolved_conversation_manager = ConversationManager(resolved_conv_repo)

    graph = build_graph(
        checkpointer=resolved_checkpointer,
        llm=resolved_llm,
        prompt_store=resolved_prompt_store,
        retriever=resolved_retriever,
        tool_registry=resolved_tool_registry if tools_wired else None,
        policy_evaluator=resolved_policy if tools_wired else None,
        tool_executor=resolved_executor if tools_wired else None,
        planner=resolved_planner if tools_wired else None,
        max_tool_steps=resolved_settings.tools.max_steps,
        max_plan_steps=resolved_settings.planner.max_steps,
        max_plan_duration_seconds=resolved_settings.planner.max_duration_seconds,
        approval_ttl_seconds=resolved_settings.tools.approval_ttl_seconds,
        conversation_manager=resolved_conversation_manager,
        intent_router=resolved_intent_router,
        router_max_history_messages=resolved_settings.router.max_history_messages,
    )
    if graph.checkpointer is None:
        raise RuntimeError("Graph was built without a checkpointer.")

    resolved_image_store: ImageStore | None = image_store
    if ingestion_enabled and resolved_image_store is None:
        from felops.adapters.ingestion.image_store import LocalFileImageStore

        resolved_image_store = LocalFileImageStore(image_store_root)

    ingestion = None
    if ingestion_enabled:
        assert resolved_embedding is not None
        assert resolved_vector_store is not None
        assert fetcher is not None
        assert pdf_parser_config is not None
        assert docx_parser_config is not None
        assert url_parser_config is not None
        assert resolved_image_store is not None
        resolved_chunker = _resolve_chunker(resolved_settings, chunker)
        # Defer importing pdfplumber/pypdfium2/python-docx/trafilatura until ingestion is enabled.
        from felops.adapters.ingestion.docx_parser import LightweightDocxParser
        from felops.adapters.ingestion.pdf_parser import LightweightPdfParser
        from felops.adapters.ingestion.url_parser import TrafilaturaUrlParser

        fetch_settings = resolved_settings.ingestion.fetch
        resolved_vision_client = _resolve_vision_client(
            resolved_settings,
            vision_client,
            vision_config=vision_config,
        )
        pdf_parser = LightweightPdfParser(
            vision_client=resolved_vision_client,
            image_store=resolved_image_store,
            config=pdf_parser_config,
        )
        docx_parser = LightweightDocxParser(
            vision_client=resolved_vision_client,
            image_store=resolved_image_store,
            config=docx_parser_config,
        )
        url_parser = TrafilaturaUrlParser(config=url_parser_config)
        ingestion = IngestionPipeline(
            resolved_embedding,
            resolved_vector_store,
            text_fetcher=fetcher,
            source_fetcher=fetcher,
            parsers={
                SourceType.PDF: pdf_parser,
                SourceType.DOCX: docx_parser,
                SourceType.URL: url_parser,
            },
            image_store=resolved_image_store,
            chunker=resolved_chunker,
            max_bytes=fetch_settings.max_bytes,
            max_binary_bytes=max(
                fetch_settings.max_pdf_bytes,
                fetch_settings.max_docx_bytes,
                fetch_settings.max_url_bytes,
            ),
            max_binary_bytes_by_type={
                SourceType.PDF: fetch_settings.max_pdf_bytes,
                SourceType.DOCX: fetch_settings.max_docx_bytes,
                SourceType.URL: fetch_settings.max_url_bytes,
            },
            max_extracted_chars=max(
                resolved_settings.ingestion.pdf.max_extracted_chars,
                resolved_settings.ingestion.docx.max_extracted_chars,
                resolved_settings.ingestion.url.max_extracted_chars,
            ),
            max_extracted_chars_by_type={
                SourceType.PDF: resolved_settings.ingestion.pdf.max_extracted_chars,
                SourceType.DOCX: resolved_settings.ingestion.docx.max_extracted_chars,
                SourceType.URL: resolved_settings.ingestion.url.max_extracted_chars,
            },
        )

    resolved_jobs: JobRepository
    if jobs is not None:
        resolved_jobs = jobs
    elif resolved_postgres is not None:
        from felops.adapters.postgres.jobs import PostgresJobRepository

        resolved_jobs = PostgresJobRepository(resolved_postgres)
    else:
        resolved_jobs = InMemoryJobRepository()

    knowledge_sources = None
    if ingestion is not None:
        assert resolved_vector_store is not None
        source_repository: KnowledgeSourceRepository
        if resolved_postgres is not None:
            from felops.adapters.postgres.knowledge_sources import (
                PostgresKnowledgeSourceRepository,
            )

            source_repository = PostgresKnowledgeSourceRepository(resolved_postgres)
        else:
            source_repository = InMemoryKnowledgeSourceRepository()
        knowledge_sources = KnowledgeSourceService(
            repository=source_repository,
            pipeline=ingestion,
            jobs=resolved_jobs,
            vector_store=resolved_vector_store,
            image_store=resolved_image_store,
            sender=resolved_event_sender,
        )

    return Container(
        settings=resolved_settings,
        checkpointer=graph.checkpointer,
        graph=graph,
        message_service=MessageService(
            graph,
            event_bus=resolved_event_bus,
            # Keep the registry on the container for config:validate, but hide it
            # from MessageService when the graph cannot execute tools so
            # checkpointed effective_tools stay empty in RAG-only mode.
            tool_registry=resolved_tool_registry if tools_wired else None,
            jobs=resolved_jobs,
            event_sender=resolved_event_sender,
            conversation_manager=resolved_conversation_manager,
        ),
        event_bus=resolved_event_bus,
        embedding=resolved_embedding,
        vector_store=resolved_vector_store,
        connector=resolved_connector,
        catalog_source=resolved_catalog_source,
        event_sender=resolved_event_sender,
        ingestion=ingestion,
        knowledge_sources=knowledge_sources,
        tool_registry=resolved_tool_registry,
        policy_evaluator=resolved_policy,
        planner=resolved_planner,
        intent_router=resolved_intent_router,
        executor=resolved_executor,
        postgres=resolved_postgres,
        jobs=resolved_jobs,
        ledger=resolved_ledger,
        conversation_repository=resolved_conv_repo,
        conversation_manager=resolved_conversation_manager,
    )


async def startup_container(container: Container) -> None:
    """Open the shared Postgres pool and run startup migrations and checkpointer DDL."""
    if container.postgres is None:
        return
    await container.postgres.open()
    db_settings = container.settings.database
    if db_settings.run_migrations_on_startup:
        from felops.adapters.postgres.migrations import run_migrations

        await run_migrations(container.postgres)
    if db_settings.setup_checkpointer_on_startup:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        if isinstance(container.checkpointer, AsyncPostgresSaver):
            from felops.adapters.postgres.checkpointer import setup_postgres_checkpointer

            await setup_postgres_checkpointer(container.checkpointer)

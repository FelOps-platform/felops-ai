import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI

from felops.api.knowledge_sources import purge_router as knowledge_sources_purge_router
from felops.api.knowledge_sources import router as knowledge_sources_router
from felops.api.routes.agents import router as agents_router
from felops.api.routes.approvals import router as approvals_router
from felops.api.routes.catalog import router as catalog_router
from felops.api.routes.conversations import router as conversations_router
from felops.api.routes.events import router as events_router
from felops.api.routes.jobs import router as jobs_router
from felops.api.routes.messages import router as messages_router
from felops.app.container import init_container, startup_container
from felops.services.catalog_sync import sync_catalog_on_startup


def _configure_logging() -> None:
    felops_logger = logging.getLogger("felops")
    if felops_logger.level == logging.NOTSET:
        felops_logger.setLevel(logging.INFO)
    if not felops_logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s: [%(name)s] %(message)s"))
        felops_logger.addHandler(handler)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    _configure_logging()
    container = init_container()
    app.state.container = container
    app.state.graph = container.graph
    app.state.embedding = container.embedding
    app.state.vector_store = container.vector_store
    app.state.connector = container.connector
    app.state.knowledge_sources = container.knowledge_sources
    app.state.postgres = container.postgres

    try:
        async with AsyncExitStack() as stack:
            # AsyncExitStack runs callbacks LIFO: message_service shuts down first
            # (cancels in-flight jobs), then the EventBus closes its SSE streams,
            # then knowledge_sources, embedding, vector_store, connector,
            # catalog_source and event_sender close, and postgres closes strictly last.
            postgres_close = getattr(container.postgres, "close", None)
            if callable(postgres_close):
                stack.push_async_callback(postgres_close)
            for adapter in reversed(
                (
                    container.knowledge_sources,
                    container.embedding,
                    container.vector_store,
                    container.connector,
                    container.catalog_source,
                    container.event_sender,
                )
            ):
                close_fn = getattr(adapter, "close", None)
                if callable(close_fn):
                    stack.push_async_callback(close_fn)
            stack.push_async_callback(container.event_bus.close)
            stack.push_async_callback(container.message_service.shutdown)
            await startup_container(container)
            synced = await sync_catalog_on_startup(
                container.catalog_source, container.tool_registry
            )
            app.state.catalog_source_kind = "backend" if synced else "seed"
            yield
    finally:
        app.state.container = None
        app.state.graph = None
        app.state.embedding = None
        app.state.vector_store = None
        app.state.connector = None
        app.state.knowledge_sources = None
        app.state.postgres = None
        app.state.catalog_source_kind = None


app = FastAPI(title="Felops AI", lifespan=lifespan)
app.include_router(knowledge_sources_router)
app.include_router(knowledge_sources_purge_router)
app.include_router(agents_router)
app.include_router(catalog_router)
app.include_router(messages_router)
app.include_router(conversations_router)
app.include_router(approvals_router)
app.include_router(jobs_router)
app.include_router(events_router)


@app.get("/health")
async def health():
    return {"status": "ok"}

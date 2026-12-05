from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI

from felops.api.knowledge_sources import router as knowledge_sources_router
from felops.api.routes.events import router as events_router
from felops.api.routes.messages import router as messages_router
from felops.app.container import init_container


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    container = init_container()
    app.state.container = container
    app.state.graph = container.graph
    app.state.embedding = container.embedding
    app.state.vector_store = container.vector_store
    app.state.knowledge_sources = container.knowledge_sources

    try:
        async with AsyncExitStack() as stack:
            # AsyncExitStack runs callbacks LIFO: jobs are cancelled before the
            # EventBus closes its SSE streams and adapters close their resources.
            for adapter in reversed(
                (container.knowledge_sources, container.embedding, container.vector_store)
            ):
                close_fn = getattr(adapter, "close", None)
                if callable(close_fn):
                    stack.push_async_callback(close_fn)
            stack.push_async_callback(container.event_bus.close)
            stack.push_async_callback(container.message_service.shutdown)
            yield
    finally:
        app.state.container = None
        app.state.graph = None
        app.state.embedding = None
        app.state.vector_store = None
        app.state.knowledge_sources = None


app = FastAPI(title="Felops AI", lifespan=lifespan)
app.include_router(knowledge_sources_router)
app.include_router(messages_router)
app.include_router(events_router)


@app.get("/health")
async def health():
    return {"status": "ok"}

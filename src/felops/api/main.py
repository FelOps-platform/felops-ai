from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI

from felops.app.container import init_container


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    container = init_container()
    app.state.container = container
    app.state.graph = container.graph
    app.state.embedding = container.embedding
    app.state.vector_store = container.vector_store

    try:
        async with AsyncExitStack() as stack:
            # AsyncExitStack runs callbacks LIFO, so reverse to close embedding before vector_store.
            for adapter in reversed((container.embedding, container.vector_store)):
                close_fn = getattr(adapter, "close", None)
                if callable(close_fn):
                    stack.push_async_callback(close_fn)
            yield
    finally:
        app.state.container = None
        app.state.graph = None
        app.state.embedding = None
        app.state.vector_store = None


app = FastAPI(title="Felops AI", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}

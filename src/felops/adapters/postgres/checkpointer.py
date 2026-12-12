"""LangGraph Postgres checkpointer factory and strict msgpack serializer."""

from __future__ import annotations

import asyncio
import logging

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from felops.adapters.postgres.pool import PostgresPool
from felops.domain.state import STATE_TYPES

logger = logging.getLogger(__name__)


def make_checkpoint_serializer() -> JsonPlusSerializer:
    """Build the strict msgpack serializer allowlisted for ``AgentState`` types."""
    return JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)


def build_postgres_checkpointer(pool: PostgresPool) -> AsyncPostgresSaver:
    """Create an ``AsyncPostgresSaver`` backed by the shared ``PostgresPool``.

    Must be called while an asyncio event loop is running because
    ``AsyncPostgresSaver.__init__`` binds to ``asyncio.get_running_loop()``.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError as exc:
        raise RuntimeError(
            "build_postgres_checkpointer() requires a running asyncio event loop "
            "(for example inside FastAPI lifespan or an async setup hook)"
        ) from exc

    return AsyncPostgresSaver(
        conn=pool.raw_pool,
        serde=make_checkpoint_serializer(),
    )


async def setup_postgres_checkpointer(checkpointer: AsyncPostgresSaver) -> None:
    """Run LangGraph's idempotent checkpoint schema setup."""
    await checkpointer.setup()
    logger.info("Initialized LangGraph AsyncPostgresSaver schema")

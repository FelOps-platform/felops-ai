"""LangGraph Postgres checkpointer factory and strict msgpack serializer."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from felops.adapters.postgres.pool import PostgresPool
from felops.domain.state import STATE_TYPES

logger = logging.getLogger(__name__)

CHECKPOINTER_SETUP_ADVISORY_LOCK_KEY = 5063537668166864202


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


async def _setup_on_connection(
    conn: Any,
    checkpointer: AsyncPostgresSaver,
    *,
    use_existing_checkpointer: bool,
) -> None:
    if not getattr(conn, "autocommit", True):
        raise RuntimeError("setup_postgres_checkpointer requires an autocommit connection")
    await conn.execute(
        "SELECT pg_advisory_lock(%s)",
        (CHECKPOINTER_SETUP_ADVISORY_LOCK_KEY,),
    )
    active_exc: BaseException | None = None
    timeout_disabled = False
    try:
        await conn.execute("SET statement_timeout = 0")
        timeout_disabled = True
        target = (
            checkpointer
            if use_existing_checkpointer
            else AsyncPostgresSaver(conn=conn, serde=checkpointer.serde)
        )
        await target.setup()
    except BaseException as exc:
        active_exc = exc
        raise
    finally:
        try:
            if timeout_disabled:
                await conn.execute("RESET statement_timeout")
            await conn.execute(
                "SELECT pg_advisory_unlock(%s)",
                (CHECKPOINTER_SETUP_ADVISORY_LOCK_KEY,),
            )
        except BaseException as cleanup_exc:
            close_fn = getattr(conn, "close", None)
            if callable(close_fn):
                try:
                    await close_fn()
                except BaseException:
                    pass
            if isinstance(cleanup_exc, Exception):
                logger.warning(
                    "Failed to clean up Postgres checkpointer setup session (%s); "
                    "closed connection to release session lock",
                    type(cleanup_exc).__name__,
                )
            elif active_exc is None:
                raise


async def setup_postgres_checkpointer(checkpointer: AsyncPostgresSaver) -> None:
    """Run LangGraph's idempotent checkpoint schema setup under an advisory lock."""
    conn_source = checkpointer.conn
    connection_cm = getattr(conn_source, "connection", None)
    if callable(connection_cm):
        async with connection_cm() as conn:
            await _setup_on_connection(conn, checkpointer, use_existing_checkpointer=False)
    else:
        await _setup_on_connection(conn_source, checkpointer, use_existing_checkpointer=True)
    logger.info("Initialized LangGraph AsyncPostgresSaver schema")

"""Shared async PostgreSQL connection pool wrapper."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

from psycopg import AsyncConnection
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from felops.adapters.postgres.config import PostgresConfig

logger = logging.getLogger(__name__)

_STATEMENT_TIMEOUT_OPT_RE = re.compile(r"(?:^|[\s-]|-c)statement_timeout\s*=", re.IGNORECASE)


def _build_pool_options(dsn: str, statement_timeout_ms: int) -> str:
    """Preserve DSN ``options=`` params and append default ``statement_timeout`` if absent."""
    existing_options = ""
    try:
        raw_options = conninfo_to_dict(dsn).get("options")
    except Exception:
        raw_options = None
    if isinstance(raw_options, str):
        existing_options = raw_options.strip()
    if existing_options:
        if _STATEMENT_TIMEOUT_OPT_RE.search(existing_options):
            return existing_options
        return f"{existing_options} -c statement_timeout={statement_timeout_ms}"
    return f"-c statement_timeout={statement_timeout_ms}"


class PostgresPool:
    """Lifecycle-managed wrapper around ``psycopg_pool.AsyncConnectionPool``.

    Constructing ``PostgresPool`` sets ``open=False`` so no sockets are opened
    until ``await pool.open()`` is called inside a running asyncio event loop.
    """

    def __init__(self, config: PostgresConfig) -> None:
        self._config = config
        self._is_open = False
        self._lifecycle_lock = asyncio.Lock()
        # AsyncPostgresSaver.setup() runs CREATE INDEX CONCURRENTLY (requires
        # autocommit=True) and indexes rows by column name (dict_row).
        # prepare_threshold=None disables automatic prepared statements for PgBouncer compatibility.
        self._pool: AsyncConnectionPool[AsyncConnection[DictRow]] = AsyncConnectionPool(
            conninfo=config.dsn,
            min_size=config.min_size,
            max_size=config.max_size,
            timeout=config.pool_timeout,
            max_idle=config.max_idle,
            max_lifetime=config.max_lifetime,
            open=False,
            kwargs={
                "autocommit": True,
                "prepare_threshold": None,
                "row_factory": dict_row,
                "connect_timeout": max(1, math.ceil(config.connect_timeout)),
                "options": _build_pool_options(config.dsn, config.statement_timeout_ms),
            },
        )

    def __repr__(self) -> str:
        return (
            f"PostgresPool(dsn={self.redacted_dsn!r}, "
            f"min_size={self._config.min_size}, "
            f"max_size={self._config.max_size}, "
            f"is_open={self.is_open})"
        )

    @property
    def config(self) -> PostgresConfig:
        """Return the validated pool configuration."""
        return self._config

    @property
    def raw_pool(self) -> AsyncConnectionPool[AsyncConnection[DictRow]]:
        """Return the underlying ``AsyncConnectionPool``."""
        return self._pool

    @property
    def redacted_dsn(self) -> str:
        """Return the target DSN with any password masked."""
        return self._config.redacted_dsn

    @property
    def is_open(self) -> bool:
        """Return True when the pool has been opened and not yet closed."""
        return self._is_open and not bool(getattr(self._pool, "closed", False))

    async def open(self) -> None:
        """Open the pool and wait for ``min_size`` connections (idempotent)."""
        async with self._lifecycle_lock:
            if self.is_open:
                return
            try:
                await self._pool.open(wait=True, timeout=self._config.pool_timeout)
            except BaseException as exc:
                self._is_open = False
                try:
                    await self._pool.close()
                except BaseException:
                    pass
                if isinstance(exc, Exception):
                    sqlstate = getattr(exc, "sqlstate", None)
                    is_valid_sqlstate = (
                        isinstance(sqlstate, str)
                        and len(sqlstate) == 5
                        and sqlstate.isascii()
                        and sqlstate.isalnum()
                    )
                    detail = (
                        f"{type(exc).__name__} (sqlstate={sqlstate})"
                        if is_valid_sqlstate
                        else type(exc).__name__
                    )
                    logger.error(
                        "Failed to open Postgres pool for %s (%s)",
                        self.redacted_dsn,
                        detail,
                    )
                    raise ConnectionError(
                        f"Failed to open Postgres pool for {self.redacted_dsn}: {detail}"
                    ) from None
                raise
            self._is_open = True
            logger.info(
                "Opened Postgres pool for %s (min_size=%d, max_size=%d)",
                self.redacted_dsn,
                self._config.min_size,
                self._config.max_size,
            )

    async def close(self) -> None:
        """Close the pool and release its background workers (idempotent)."""
        async with self._lifecycle_lock:
            if not self._is_open and bool(getattr(self._pool, "closed", True)):
                return
            self._is_open = False
            await self._pool.close()
            logger.info("Closed Postgres pool for %s", self.redacted_dsn)

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[AsyncConnection[Any]]:
        """Borrow an autocommit connection from the open pool."""
        if not self.is_open:
            raise RuntimeError(
                f"PostgresPool for {self.redacted_dsn} is not open; call await pool.open() first"
            )
        async with self._pool.connection(timeout=self._config.pool_timeout) as conn:
            yield conn

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[AsyncConnection[Any]]:
        """Borrow a connection wrapped in an explicit transaction block."""
        async with self.connection() as conn:
            async with conn.transaction():
                yield conn

    async def health_check(self) -> bool:
        """Execute ``SELECT 1`` to verify pool connectivity."""
        if not self.is_open:
            return False
        try:
            async with self.connection() as conn:
                cur = await conn.execute("SELECT 1 AS ok")
                row = await cur.fetchone()
            if row is None:
                return False
            if isinstance(row, Mapping):
                return row.get("ok") == 1
            return row[0] == 1
        except Exception as exc:
            logger.warning(
                "Postgres health check failed for %s (%s)",
                self.redacted_dsn,
                type(exc).__name__,
            )
            return False

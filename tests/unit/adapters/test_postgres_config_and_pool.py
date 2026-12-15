"""Unit tests for PostgresConfig validation, DSN redaction, and PostgresPool."""

from __future__ import annotations

import asyncio
import logging
import math
from contextlib import asynccontextmanager
from typing import Any

import pytest
from psycopg.rows import dict_row

from felops.adapters.postgres import PostgresConfig, PostgresPool, redact_dsn
from felops.adapters.postgres import pool as pool_module
from felops.adapters.postgres.pool import _build_pool_options


def test_postgres_config_validates_dsn_and_bounds_without_leaking_password() -> None:
    cfg = PostgresConfig(
        dsn="  postgres://felops:SUPER_SECRET_PW@db.internal:5432/felops  ",
        min_size=2,
        max_size=8,
        connect_timeout=5.0,
        pool_timeout=6.0,
        statement_timeout_ms=12_000,
        max_idle=60.0,
        max_lifetime=600.0,
    )
    assert cfg.dsn == "postgres://felops:SUPER_SECRET_PW@db.internal:5432/felops"
    assert cfg.redacted_dsn == "postgres://felops:***@db.internal:5432/felops"
    assert "SUPER_SECRET_PW" not in repr(cfg)
    assert redact_dsn("postgres://felops:SUPER_SECRET_PW@db.internal/felops") == (
        "postgres://felops:***@db.internal/felops"
    )
    assert (
        redact_dsn("postgresql://felops@db.internal:5432/felops?sslpassword=SUPER_SECRET_PW")
        == "postgresql://felops@db.internal:5432/felops?sslpassword=***"
    )

    for bad_dsn in (
        "",
        "   ",
        "postgresql://user:SUPER_SECRET_PW@host/db extra",
        "mysql://user:SUPER_SECRET_PW@host/db",
        "postgresql://user:SUPER_SECRET_PW@/db",
        "postgresql://user:SUPER_SECRET_PW@host:0/db",
        "postgresql://user:SUPER_SECRET_PW@host:bad/db",
    ):
        with pytest.raises(ValueError) as exc_info:
            PostgresConfig(dsn=bad_dsn)
        assert "SUPER_SECRET_PW" not in str(exc_info.value)

    with pytest.raises(ValueError, match="max_size must be >= min_size"):
        PostgresConfig(dsn="postgresql://u:p@h/db", min_size=5, max_size=2)
    with pytest.raises(ValueError, match="min_size"):
        PostgresConfig(dsn="postgresql://u:p@h/db", min_size=0)
    with pytest.raises(ValueError, match="min_size"):
        PostgresConfig(dsn="postgresql://u:p@h/db", min_size=True)
    with pytest.raises(ValueError, match="statement_timeout_ms"):
        PostgresConfig(dsn="postgresql://u:p@h/db", statement_timeout_ms=0)
    for bad_float in (0.0, -1.0, math.nan, math.inf, True):
        with pytest.raises(ValueError):
            PostgresConfig(dsn="postgresql://u:p@h/db", connect_timeout=bad_float)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            PostgresConfig(dsn="postgresql://u:p@h/db", pool_timeout=bad_float)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            PostgresConfig(dsn="postgresql://u:p@h/db", max_idle=bad_float)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            PostgresConfig(dsn="postgresql://u:p@h/db", max_lifetime=bad_float)  # type: ignore[arg-type]


def test_postgres_pool_lazy_init_config_and_safe_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_init: dict[str, Any] = {}

    class _FakeRawPool:
        def __init__(self, **kwargs: Any) -> None:
            captured_init.update(kwargs)
            self.closed = True

    monkeypatch.setattr(pool_module, "AsyncConnectionPool", _FakeRawPool)

    cfg = PostgresConfig(
        dsn="postgresql://felops:SUPER_SECRET_PW@127.0.0.1:1/felops",
        min_size=2,
        max_size=6,
        connect_timeout=4.2,
        pool_timeout=7.5,
        statement_timeout_ms=15_000,
        max_idle=120.0,
        max_lifetime=900.0,
    )
    pool = PostgresPool(cfg)

    assert pool.config is cfg
    assert pool.is_open is False
    assert pool.redacted_dsn == "postgresql://felops:***@127.0.0.1:1/felops"
    assert "SUPER_SECRET_PW" not in repr(pool)
    assert "postgresql://felops:***@127.0.0.1:1/felops" in repr(pool)
    assert captured_init == {
        "conninfo": "postgresql://felops:SUPER_SECRET_PW@127.0.0.1:1/felops",
        "min_size": 2,
        "max_size": 6,
        "timeout": 7.5,
        "max_idle": 120.0,
        "max_lifetime": 900.0,
        "open": False,
        "kwargs": {
            "autocommit": True,
            "prepare_threshold": None,
            "row_factory": dict_row,
            "connect_timeout": 5,
            "options": "-c statement_timeout=15000",
        },
    }


@pytest.mark.asyncio
async def test_postgres_pool_lifecycle_idempotency_and_failure_redaction(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = PostgresConfig(dsn="postgresql://felops:SUPER_SECRET_PW@127.0.0.1:1/felops")
    pool = PostgresPool(cfg)

    # Unopened pool rejects connection() and reports unhealthy without sockets.
    with pytest.raises(RuntimeError, match="not open") as exc_info:
        async with pool.connection():
            pass
    assert "SUPER_SECRET_PW" not in str(exc_info.value)
    assert await pool.health_check() is False

    # Closing an unopened pool is a safe no-op.
    await pool.close()
    await pool.close()

    # Failed open() cleans up, never exposes password, and leaves pool closed.
    async def _failing_open(*, wait: bool = False, timeout: float = 30.0) -> None:
        raise RuntimeError("connect failed for postgresql://felops:SUPER_SECRET_PW@127.0.0.1:1")

    close_calls = 0

    async def _tracked_close(*, timeout: float = 5.0) -> None:
        nonlocal close_calls
        close_calls += 1

    monkeypatch.setattr(pool.raw_pool, "open", _failing_open)
    monkeypatch.setattr(pool.raw_pool, "close", _tracked_close)

    with caplog.at_level(logging.ERROR, logger="felops.adapters.postgres.pool"):
        with pytest.raises(ConnectionError, match="Failed to open Postgres pool") as open_err:
            await pool.open()
    assert "SUPER_SECRET_PW" not in str(open_err.value)
    assert "postgresql://felops:***@127.0.0.1:1/felops" in str(open_err.value)
    assert "SUPER_SECRET_PW" not in caplog.text
    assert pool.is_open is False
    assert close_calls == 1

    # Postgres errors with a SQLSTATE include the safe 5-char code without leaking credentials.
    class _SqlStateError(RuntimeError):
        sqlstate = "28P01"

    async def _failing_open_sqlstate(*, wait: bool = False, timeout: float = 30.0) -> None:
        raise _SqlStateError("password auth failed for SUPER_SECRET_PW")

    monkeypatch.setattr(pool.raw_pool, "open", _failing_open_sqlstate)
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="felops.adapters.postgres.pool"):
        with pytest.raises(ConnectionError, match=r"sqlstate=28P01") as sqlstate_err:
            await pool.open()
    assert "SUPER_SECRET_PW" not in str(sqlstate_err.value)
    assert "SUPER_SECRET_PW" not in caplog.text
    assert "sqlstate=28P01" in caplog.text


@pytest.mark.asyncio
async def test_postgres_pool_open_close_connection_transaction_and_health_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeCursor:
        def __init__(self, row: Any) -> None:
            self._row = row

        async def fetchone(self) -> Any:
            return self._row

    class _FakeConnection:
        def __init__(self, row: Any = None, exc: Exception | None = None) -> None:
            self.row = row
            self.exc = exc
            self.tx_entered = 0
            self.tx_exited = 0
            self.executed: list[str] = []

        @asynccontextmanager
        async def transaction(self):
            self.tx_entered += 1
            try:
                yield self
            finally:
                self.tx_exited += 1

        async def execute(self, sql: str):
            self.executed.append(sql)
            if self.exc is not None:
                raise self.exc
            return _FakeCursor(self.row)

    class _FakeRawPool:
        def __init__(self) -> None:
            self.closed = True
            self.open_calls = 0
            self.close_calls = 0
            self.next_conn = _FakeConnection(row={"ok": 1})

        async def open(self, *, wait: bool = False, timeout: float = 30.0) -> None:
            assert wait is True
            self.open_calls += 1
            self.closed = False

        async def close(self, *, timeout: float = 5.0) -> None:
            self.close_calls += 1
            self.closed = True

        @asynccontextmanager
        async def connection(self, *, timeout: float | None = None):
            assert timeout == 10.0
            yield self.next_conn

    monkeypatch.setattr(pool_module, "AsyncConnectionPool", lambda **kw: _FakeRawPool())
    pool = PostgresPool(PostgresConfig(dsn="postgresql://felops:pw@db:5432/felops"))

    await pool.open()
    await pool.open()  # idempotent
    assert pool.is_open is True
    assert pool.raw_pool.open_calls == 1

    async with pool.transaction() as conn:
        assert conn is pool.raw_pool.next_conn
    assert conn.tx_entered == 1
    assert conn.tx_exited == 1

    assert await pool.health_check() is True
    pool.raw_pool.next_conn = _FakeConnection(row=(1,))
    assert await pool.health_check() is True
    pool.raw_pool.next_conn = _FakeConnection(row=None)
    assert await pool.health_check() is False
    pool.raw_pool.next_conn = _FakeConnection(exc=RuntimeError("boom"))
    assert await pool.health_check() is False

    await pool.close()
    await pool.close()  # idempotent
    assert pool.is_open is False
    assert pool.raw_pool.close_calls == 1


@pytest.mark.parametrize(
    ("dsn", "timeout_ms", "expected_options"),
    [
        (
            "postgresql://felops:pw@db:5432/felops",
            15_000,
            "-c statement_timeout=15000",
        ),
        (
            "postgresql://felops:pw@db:5432/felops?options=-c%20search_path%3Dcustom",
            15_000,
            "-c search_path=custom -c statement_timeout=15000",
        ),
        (
            "postgresql://felops:pw@db:5432/felops?options=-c%20statement_timeout%3D5000",
            15_000,
            "-c statement_timeout=5000",
        ),
        (
            "postgresql://felops:pw@db:5432/felops?options=--statement_timeout%3D5000",
            15_000,
            "--statement_timeout=5000",
        ),
        (
            "postgresql://felops:pw@db:5432/felops?options=endpoint%3Dep-123",
            15_000,
            "endpoint=ep-123 -c statement_timeout=15000",
        ),
    ],
)
def test_postgres_pool_preserves_dsn_options(
    dsn: str,
    timeout_ms: int,
    expected_options: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _build_pool_options(dsn, timeout_ms) == expected_options

    captured_init: dict[str, Any] = {}

    class _FakeRawPool:
        def __init__(self, **kwargs: Any) -> None:
            captured_init.update(kwargs)
            self.closed = True

    monkeypatch.setattr(pool_module, "AsyncConnectionPool", _FakeRawPool)
    PostgresPool(PostgresConfig(dsn=dsn, statement_timeout_ms=timeout_ms))
    assert captured_init["kwargs"]["options"] == expected_options


@pytest.mark.asyncio
async def test_postgres_pool_concurrent_open_serialized_and_cancel_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    proceed = asyncio.Event()

    class _ConcurrentFakeRawPool:
        def __init__(self) -> None:
            self.closed = True
            self.open_calls = 0
            self.close_calls = 0
            self.in_open = False

        async def open(self, *, wait: bool = False, timeout: float = 30.0) -> None:
            if self.in_open:
                raise AssertionError("concurrent raw pool.open() is forbidden")
            self.in_open = True
            self.open_calls += 1
            started.set()
            try:
                await proceed.wait()
                self.closed = False
            finally:
                self.in_open = False

        async def close(self, *, timeout: float = 5.0) -> None:
            self.close_calls += 1
            self.closed = True

    monkeypatch.setattr(pool_module, "AsyncConnectionPool", lambda **kw: _ConcurrentFakeRawPool())
    pool = PostgresPool(PostgresConfig(dsn="postgresql://felops:pw@db:5432/felops"))

    t1 = asyncio.create_task(pool.open())
    await started.wait()
    t2 = asyncio.create_task(pool.open())
    await asyncio.sleep(0)
    proceed.set()
    await asyncio.gather(t1, t2)

    assert pool.is_open is True
    assert pool.raw_pool.open_calls == 1
    assert pool.raw_pool.close_calls == 0

    # Cancelling open() cleans up underlying raw pool and re-raises CancelledError untouched.
    cancel_pool = PostgresPool(PostgresConfig(dsn="postgresql://felops:pw@db:5432/felops"))
    cancel_started = asyncio.Event()
    never = asyncio.Event()

    async def _blocking_open(*, wait: bool = False, timeout: float = 30.0) -> None:
        cancel_started.set()
        await never.wait()

    monkeypatch.setattr(cancel_pool.raw_pool, "open", _blocking_open)
    task = asyncio.create_task(cancel_pool.open())
    await cancel_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancel_pool.is_open is False
    assert cancel_pool.raw_pool.close_calls == 1

"""Offline unit tests for PostgresLedger SQL wiring, validation, and errors (Task 3.6)."""

from __future__ import annotations

import asyncio
import math
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from felops.adapters.postgres.ledger import PostgresLedger
from felops.adapters.postgres.migrations import discover_migrations
from felops.domain.tools import ToolError, ToolResult
from felops.ports.ledger import CorruptLedgerEntryError, IdempotencyLedger


class _FakeCursor:
    def __init__(self, conn: _FakeConn, row_factory: Any = None) -> None:
        self._conn = conn
        self.row_factory = row_factory
        self.row: dict[str, Any] | None = None
        self.rowcount = 0

    async def __aenter__(self) -> _FakeCursor:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, query: str, params: dict[str, Any] | None = None) -> None:
        self._conn.calls.append((query, params, self._conn.row_factories[-1]))
        if self._conn.hang_execute:
            await asyncio.Event().wait()
        self.rowcount, self.row = self._conn.dispatch(query, params or {})

    async def fetchone(self) -> dict[str, Any] | None:
        if self._conn.hang_fetchone:
            await asyncio.Event().wait()
        return self.row


class _FakeConn:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any] | None, Any]] = []
        self.row_factories: list[Any] = []
        self.hang_execute = False
        self.hang_fetchone = False

    def cursor(self, row_factory: Any = None) -> _FakeCursor:
        self.row_factories.append(row_factory)
        return _FakeCursor(self, row_factory)

    def dispatch(self, query: str, params: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        return self._handler(query, params)


class _FakePool:
    def __init__(self, handler: Any = None) -> None:
        self.conn = _FakeConn(handler or (lambda _query, _params: (0, None)))
        self.connection_calls = 0
        self.hang_acquire = False

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[_FakeConn]:
        self.connection_calls += 1
        if self.hang_acquire:
            await asyncio.Event().wait()
        yield self.conn


def _result() -> ToolResult:
    return ToolResult(
        status="succeeded",
        data={"refund_id": "RFD-3081", "order_number": "#1042", "status": "completed"},
        error=None,
    )


def test_postgres_ledger_satisfies_idempotency_ledger_protocol() -> None:
    ledger = PostgresLedger(_FakePool())  # type: ignore[arg-type]
    assert isinstance(ledger, IdempotencyLedger)


@pytest.mark.parametrize(
    "bad_timeout",
    [0, 0.0, -1, -0.5, math.nan, math.inf, -math.inf, True, False],
)
def test_constructor_rejects_invalid_timeout(bad_timeout: Any) -> None:
    with pytest.raises(ValueError, match="finite positive"):
        PostgresLedger(_FakePool(), timeout=bad_timeout)  # type: ignore[arg-type]


def test_constructor_accepts_positive_finite_timeout() -> None:
    ledger = PostgresLedger(_FakePool(), timeout=0.25)  # type: ignore[arg-type]
    assert ledger._timeout == 0.25


@pytest.mark.asyncio
async def test_get_returns_none_when_no_row() -> None:
    pool = _FakePool(lambda _query, _params: (0, None))
    ledger = PostgresLedger(pool)  # type: ignore[arg-type]

    assert await ledger.get("ws-1", "idem-1") is None

    query, params, row_factory = pool.conn.calls[0]
    assert row_factory is dict_row
    assert "SELECT result" in query
    assert "FROM idempotency_ledger" in query
    assert params == {"ws": "ws-1", "key": "idem-1"}


@pytest.mark.asyncio
@pytest.mark.parametrize("as_json_string", [False, True])
async def test_get_deserializes_dict_and_json_string_payloads(as_json_string: bool) -> None:
    result = _result()
    raw: Any = result.model_dump_json() if as_json_string else result.model_dump(mode="json")
    pool = _FakePool(lambda _query, _params: (1, {"result": raw}))
    ledger = PostgresLedger(pool)  # type: ignore[arg-type]

    loaded = await ledger.get("  ws-1  ", "\tidem-1\n")

    assert loaded == result
    query, params, row_factory = pool.conn.calls[0]
    assert row_factory is dict_row
    assert params == {"ws": "ws-1", "key": "idem-1"}


@pytest.mark.asyncio
async def test_get_deserializes_failed_result_payload() -> None:
    failed = ToolResult(
        status="failed",
        data=None,
        error=ToolError(
            code="connector_not_connected",
            message="Shopify disconnected",
            retryable=False,
        ),
    )
    pool = _FakePool(lambda _query, _params: (1, {"result": failed.model_dump(mode="json")}))
    ledger = PostgresLedger(pool)  # type: ignore[arg-type]

    assert await ledger.get("ws-1", "idem-fail") == failed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_payload",
    [
        "{not-json SECRET_PAYLOAD_123",
        {
            "status": "succeeded",
            "data": {"secret": "SECRET_PAYLOAD_123"},
            "error": {"code": "provider_error", "message": "boom", "retryable": False},
        },
        {
            "status": "failed",
            "data": {"secret": "SECRET_PAYLOAD_123"},
            "error": {"code": "provider_error", "message": "boom", "retryable": False},
        },
        {"status": "bogus", "secret": "SECRET_PAYLOAD_123"},
        ["SECRET_PAYLOAD_123"],
    ],
)
async def test_get_raises_corrupt_ledger_entry_without_leaking_payload(
    raw_payload: Any,
) -> None:
    pool = _FakePool(lambda _query, _params: (1, {"result": raw_payload}))
    ledger = PostgresLedger(pool)  # type: ignore[arg-type]

    with pytest.raises(CorruptLedgerEntryError) as exc_info:
        await ledger.get("ws-1", "idem-corrupt")

    assert str(exc_info.value) == "corrupt_ledger_entry"
    assert "SECRET_PAYLOAD_123" not in str(exc_info.value)
    assert "SECRET_PAYLOAD_123" not in repr(exc_info.value)
    assert all("SECRET_PAYLOAD_123" not in str(arg) for arg in exc_info.value.args)


@pytest.mark.asyncio
@pytest.mark.parametrize(("rowcount", "expected"), [(1, True), (0, False)])
async def test_put_sends_jsonb_with_on_conflict_do_nothing_and_maps_rowcount(
    rowcount: int, expected: bool
) -> None:
    result = _result()

    def handler(query: str, params: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        assert "INSERT INTO idempotency_ledger" in query
        assert "ON CONFLICT (workspace_id, idem_key) DO NOTHING" in query
        assert isinstance(params["result"], Jsonb)
        assert params["result"].obj == result.model_dump(mode="json")
        return rowcount, None

    pool = _FakePool(handler)
    ledger = PostgresLedger(pool)  # type: ignore[arg-type]

    inserted = await ledger.put("  ws-1 ", "\t idem-1 ", result)

    assert inserted is expected
    query, params, row_factory = pool.conn.calls[0]
    assert row_factory is None
    assert "INSERT INTO idempotency_ledger" in query
    assert params is not None
    assert params["ws"] == "ws-1"
    assert params["key"] == "idem-1"
    assert isinstance(params["result"], Jsonb)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("workspace_id", "idem_key"),
    [
        ("", "idem-1"),
        ("   ", "idem-1"),
        ("\t\n", "idem-1"),
        ("ws-1", ""),
        ("ws-1", "   "),
        ("ws-1", "\t\n"),
    ],
)
async def test_blank_keys_raise_before_touching_pool(
    workspace_id: str, idem_key: str
) -> None:
    pool = _FakePool()
    ledger = PostgresLedger(pool)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-blank"):
        await ledger.get(workspace_id, idem_key)
    with pytest.raises(ValueError, match="non-blank"):
        await ledger.put(workspace_id, idem_key, _result())

    assert pool.connection_calls == 0
    assert pool.conn.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation",
    ["get_acquire", "get_query", "get_fetch", "put_acquire", "put_query"],
)
async def test_hung_pool_or_query_times_out(operation: str) -> None:
    row = {"result": _result().model_dump(mode="json")}
    pool = _FakePool(lambda _query, _params: (1, row))
    if operation.endswith("acquire"):
        pool.hang_acquire = True
    elif operation.endswith("query"):
        pool.conn.hang_execute = True
    else:
        pool.conn.hang_fetchone = True
    ledger = PostgresLedger(pool, timeout=0.05)  # type: ignore[arg-type]

    loop = asyncio.get_running_loop()
    started = loop.time()
    with pytest.raises(TimeoutError):
        if operation.startswith("get"):
            await ledger.get("ws-1", "idem-1")
        else:
            await ledger.put("ws-1", "idem-1", _result())
    elapsed = loop.time() - started
    assert elapsed < 1.0


def test_migration_0003_idempotency_ledger_contract() -> None:
    migrations = discover_migrations()
    ledger_migration = next((m for m in migrations if m.version == 3), None)

    assert ledger_migration is not None
    assert ledger_migration.name == "idempotency_ledger"
    sql = ledger_migration.sql
    assert "CREATE TABLE IF NOT EXISTS idempotency_ledger" in sql
    assert "PRIMARY KEY (workspace_id, idem_key)" in sql
    assert "CHECK (btrim(workspace_id) <> '')" in sql
    assert "CHECK (btrim(idem_key) <> '')" in sql
    assert "idempotency_ledger_created_at_idx" in sql
    assert "ON idempotency_ledger (created_at)" in sql


def test_postgres_ledger_lazy_export_resolves() -> None:
    from felops.adapters.postgres import PostgresLedger as exported

    assert exported is PostgresLedger

    script = (
        "import sys\n"
        "import felops.adapters.postgres as pg\n"
        "assert 'psycopg' not in sys.modules\n"
        "assert 'PostgresLedger' in dir(pg)\n"
        "from felops.adapters.postgres import PostgresLedger\n"
        "assert PostgresLedger.__name__ == 'PostgresLedger'\n"
        "assert 'psycopg' in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)

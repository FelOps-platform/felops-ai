"""Live Postgres integration tests for PostgresLedger and Executor replay (Task 3.6)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import psycopg
import pytest
from mocks.mock_backend.app import MockBackendConfig, create_app
from psycopg.rows import dict_row

from felops.adapters.connector import BackendConnector, BackendConnectorConfig
from felops.adapters.postgres import (
    PostgresConfig,
    PostgresLedger,
    PostgresPool,
    applied_migrations,
    redact_dsn,
    run_migrations,
)
from felops.app.settings import Settings
from felops.domain.events import EventType
from felops.domain.tools import (
    CatalogSnapshot,
    ExecutionScope,
    ToolCall,
    ToolCallRequest,
    ToolError,
    ToolResult,
)
from felops.domain.workspace import WorkspaceContext
from felops.services.executor import Executor, ExecutorOptions
from felops.services.tool_registry import ToolRegistry, load_subagent_specs

ROOT = Path(__file__).resolve().parents[2]
_CATALOG = ROOT / "fixtures" / "catalog" / "catalog.json"
_MANIFESTS = ROOT / "config" / "subagents"
_ENV_FILE = ROOT / ".env"
_DEFAULT_POSTGRES_DSN = "postgresql://felops:felops_dev@localhost:5432/felops"
_AI_TOKEN = "test-live-ledger-ai-identity-token"
_POSTGRES_PROBE_CACHE: dict[str, str | None] = {}

pytestmark = pytest.mark.live


def _load_env_defaults(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] in {'"', "'"} and value[-1] == value[0]:
            value = value[1:-1]
        elif "#" in value:
            value = value.split("#", 1)[0].strip()
        if key and value:
            os.environ.setdefault(key, value)


def _resolve_postgres_dsn() -> str:
    _load_env_defaults(_ENV_FILE)
    nested = os.getenv("DATABASE__URL", "").strip()
    if nested:
        return nested
    try:
        db_url = Settings(_env_file=None).database.url
    except Exception:
        db_url = None
    if db_url is not None:
        raw = db_url.get_secret_value().strip()
        lowered = raw.lower()
        if raw and "placeholder" not in lowered and not lowered.startswith("your_"):
            return raw
    return _DEFAULT_POSTGRES_DSN


async def _probe_postgres(dsn: str) -> None:
    if dsn in _POSTGRES_PROBE_CACHE:
        cached_skip = _POSTGRES_PROBE_CACHE[dsn]
        if cached_skip is not None:
            pytest.skip(cached_skip)
        return

    parsed = urlsplit(dsn)
    host = parsed.hostname or "localhost"
    try:
        port = parsed.port or 5432
    except ValueError:
        port = 5432

    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=0.5)
        writer.close()
        await writer.wait_closed()
    except Exception as exc:  # pragma: no cover - external service availability
        reason = f"Postgres is not reachable at {redact_dsn(dsn)}: {type(exc).__name__}"
        _POSTGRES_PROBE_CACHE[dsn] = reason
        pytest.skip(reason)

    pool: PostgresPool | None = None
    try:
        pool = PostgresPool(
            PostgresConfig(
                dsn=dsn,
                min_size=1,
                max_size=1,
                connect_timeout=2.0,
                pool_timeout=2.0,
            )
        )
        await pool.open()
        if not await pool.health_check():
            reason = f"Postgres health check failed at {redact_dsn(dsn)}"
            _POSTGRES_PROBE_CACHE[dsn] = reason
            pytest.skip(reason)
        _POSTGRES_PROBE_CACHE[dsn] = None
    except pytest.skip.Exception:
        raise
    except Exception as exc:  # pragma: no cover - external service availability
        reason = f"Postgres is not reachable at {redact_dsn(dsn)}: {type(exc).__name__}"
        _POSTGRES_PROBE_CACHE[dsn] = reason
        pytest.skip(reason)
    finally:
        if pool is not None:
            await pool.close()


async def _open_migrated_pool(
    dsn: str, *, min_size: int = 1, max_size: int = 4
) -> PostgresPool:
    pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=min_size, max_size=max_size))
    await pool.open()
    try:
        await run_migrations(pool)
    except BaseException:
        await pool.close()
        raise
    return pool


async def _cleanup_ledger_rows(dsn: str, workspace_ids: list[str]) -> None:
    unique_workspaces = sorted({ws for ws in workspace_ids if ws})
    if not unique_workspaces:
        return
    pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=1))
    try:
        await pool.open()
        async with pool.connection() as conn, conn.cursor() as cur:
            try:
                await cur.execute(
                    "DELETE FROM idempotency_ledger WHERE workspace_id = ANY(%s)",
                    (unique_workspaces,),
                )
            except psycopg.errors.UndefinedTable:
                pass
    finally:
        await pool.close()


async def _noop_sleep(_delay: float) -> None:
    return None


def _registry() -> ToolRegistry:
    payload = json.loads(_CATALOG.read_text(encoding="utf-8"))
    return ToolRegistry(
        CatalogSnapshot.model_validate(payload),
        load_subagent_specs(_MANIFESTS),
    )


@pytest.mark.asyncio
async def test_migration_0003_idempotency_ledger_applies_live() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=2))
    await pool.open()
    try:
        await run_migrations(pool)
        applied = {row["version"]: row["name"] for row in await applied_migrations(pool)}
        assert applied.get(3) == "idempotency_ledger"
        assert await run_migrations(pool) == []

        async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_name = 'idempotency_ledger'"
            )
            row = await cur.fetchone()
            assert row is not None
            assert row["table_name"] == "idempotency_ledger"
            await cur.execute(
                "SELECT indexname FROM pg_indexes "
                "WHERE schemaname = 'public' AND tablename = 'idempotency_ledger' "
                "ORDER BY indexname"
            )
            indexes = {index_row["indexname"] for index_row in await cur.fetchall()}
            assert "idempotency_ledger_created_at_idx" in indexes
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_ledger_contract_first_writer_wins_isolation_validation_and_sql_checks_live() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)
    ws1 = f"ws_pr135_live_{uuid4()}"
    ws2 = f"ws_pr135_live_{uuid4()}"
    created_workspaces = [ws1, ws2]
    pool: PostgresPool | None = None
    try:
        pool = await _open_migrated_pool(dsn)
        ledger = PostgresLedger(pool)
        key = f"idem-first-{uuid4()}"
        first = ToolResult(
            status="succeeded",
            data={"value": "first", "nested": {"items": [1, 2]}},
            error=None,
        )
        second = ToolResult(status="succeeded", data={"value": "second"}, error=None)
        failed = ToolResult(
            status="failed",
            data=None,
            error=ToolError(code="provider_error", message="down", retryable=False),
        )

        assert await ledger.put(ws1, key, first) is True
        assert await ledger.put(ws1, key, second) is False
        assert await ledger.get(ws1, key) == first
        assert await ledger.get(ws2, key) is None
        assert await ledger.put(ws2, key, second) is True
        assert await ledger.get(ws2, key) == second
        assert await ledger.get(ws1, key) == first

        failed_key = f"idem-failed-{uuid4()}"
        assert await ledger.put(ws1, failed_key, failed) is True
        assert await ledger.get(ws1, failed_key) == failed

        trimmed_key = f"idem-trimmed-{uuid4()}"
        assert await ledger.put(f"  {ws1}  ", f" {trimmed_key} ", first) is True
        assert await ledger.get(ws1, trimmed_key) == first

        for bad_ws, bad_key in (
            ("", key),
            ("   ", key),
            (ws1, ""),
            (ws1, " \t "),
        ):
            with pytest.raises(ValueError):
                await ledger.get(bad_ws, bad_key)
            with pytest.raises(ValueError):
                await ledger.put(bad_ws, bad_key, first)

        # Direct SQL bypassing adapter trimming must be rejected by the CHECK constraints.
        async with pool.connection() as conn, conn.cursor() as cur:
            for bad_ws, bad_key in ((ws1, "   "), ("   ", key)):
                with pytest.raises(psycopg.errors.CheckViolation):
                    await cur.execute(
                        "INSERT INTO idempotency_ledger (workspace_id, idem_key, result) "
                        "VALUES (%s, %s, %s::jsonb)",
                        (bad_ws, bad_key, json.dumps(first.model_dump(mode="json"))),
                    )
    finally:
        if pool is not None and pool.is_open:
            await pool.close()
        await _cleanup_ledger_rows(dsn, created_workspaces)


@pytest.mark.asyncio
async def test_ledger_restart_durability_live() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)
    ws = f"ws_pr135_live_{uuid4()}"
    key = f"idem-restart-{uuid4()}"
    result = ToolResult(
        status="succeeded",
        data={
            "refund_id": "RFD-9",
            "amount": 12.5,
            "status": "completed",
            "meta": {"tags": ["a", "b"]},
        },
        error=None,
    )
    pool_1: PostgresPool | None = None
    pool_2: PostgresPool | None = None
    try:
        pool_1 = await _open_migrated_pool(dsn)
        assert await PostgresLedger(pool_1).put(ws, key, result) is True
        await pool_1.close()
        pool_1 = None

        pool_2 = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=2))
        await pool_2.open()
        reloaded = await PostgresLedger(pool_2).get(ws, key)
        assert reloaded == result
        assert reloaded is not result
    finally:
        for pool in (pool_1, pool_2):
            if pool is not None and pool.is_open:
                await pool.close()
        await _cleanup_ledger_rows(dsn, [ws])


@pytest.mark.asyncio
async def test_executor_with_postgres_ledger_replays_reads_and_side_effects_live() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)
    ws = f"ws_pr135_live_{uuid4()}"
    pool: PostgresPool | None = None
    client: httpx.AsyncClient | None = None
    try:
        pool = await _open_migrated_pool(dsn, min_size=2, max_size=6)
        mock_app = create_app(MockBackendConfig(ai_identity_token=_AI_TOKEN))
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mock_app),
            base_url="http://mock-backend",
        )
        connector = BackendConnector(
            BackendConnectorConfig(
                url="http://mock-backend",
                ai_identity_token=_AI_TOKEN,
                max_running_polls=2,
                running_poll_interval=0.01,
            ),
            client=client,
            sleep=_noop_sleep,
        )
        ledger = PostgresLedger(pool)
        executor = Executor(
            _registry(),
            connector,
            ExecutorOptions(ledger=ledger, sleep=_noop_sleep),
        )
        ctx = WorkspaceContext(workspace_id=ws)
        scope = ExecutionScope(agent_id="agent-7", conversation_id="conv-live")

        read_key = f"idem-read-{uuid4()}"
        read_events_first: list[tuple[EventType, dict[str, Any]]] = []
        read_first = await executor.execute(
            ToolCall(
                call_id="call-read-1",
                tool_id="lookup_order",
                arguments={"order_number": "#1042"},
                idem_key=read_key,
            ),
            ctx,
            scope,
            emit=lambda kind, data: read_events_first.append((kind, data)),
        )
        assert read_first.result.status == "succeeded"
        assert read_first.attempts == 1
        assert read_first.deduplicated is False
        assert [kind for kind, _ in read_events_first] == [
            EventType.TOOL_STARTED,
            EventType.TOOL_COMPLETED,
        ]

        read_events_replay: list[tuple[EventType, dict[str, Any]]] = []
        read_replay = await executor.execute(
            ToolCall(
                call_id="call-read-2",
                tool_id="lookup_order",
                arguments={"order_number": "#1042"},
                idem_key=read_key,
            ),
            ctx,
            scope,
            emit=lambda kind, data: read_events_replay.append((kind, data)),
        )
        assert read_replay.attempts == 0
        assert read_replay.deduplicated is True
        assert read_replay.result == read_first.result
        assert [kind for kind, _ in read_events_replay] == [
            EventType.TOOL_STARTED,
            EventType.TOOL_COMPLETED,
        ]
        assert read_events_replay[-1][1]["status"] == "succeeded"
        assert await ledger.get(ws, read_key) == read_first.result

        refund_args = {
            "order_number": "#1042",
            "amount": 120.0,
            "reason": "damaged_on_arrival",
        }
        refund_key = f"idem-refund-{uuid4()}"
        refund_events_first: list[tuple[EventType, dict[str, Any]]] = []
        refund_first = await executor.execute(
            ToolCall(
                call_id="call-refund-1",
                tool_id="refund_order",
                arguments=refund_args,
                idem_key=refund_key,
            ),
            ctx,
            scope,
            emit=lambda kind, data: refund_events_first.append((kind, data)),
        )
        assert refund_first.result.status == "succeeded"
        assert refund_first.result.data is not None
        assert refund_first.result.data["refund_id"] == "RFD-3081"
        assert refund_first.attempts == 1
        assert refund_first.deduplicated is False
        assert [kind for kind, _ in refund_events_first] == [
            EventType.TOOL_STARTED,
            EventType.TOOL_COMPLETED,
        ]

        refund_events_replay: list[tuple[EventType, dict[str, Any]]] = []
        refund_replay = await executor.execute(
            ToolCall(
                call_id="call-refund-2",
                tool_id="refund_order",
                arguments=refund_args,
                idem_key=refund_key,
            ),
            ctx,
            scope,
            emit=lambda kind, data: refund_events_replay.append((kind, data)),
        )
        assert refund_replay.attempts == 0
        assert refund_replay.deduplicated is True
        assert refund_replay.result == refund_first.result
        assert [kind for kind, _ in refund_events_replay] == [
            EventType.TOOL_STARTED,
            EventType.TOOL_COMPLETED,
        ]
        assert refund_events_replay[-1][1]["status"] == "succeeded"
        assert refund_events_replay[-1][1]["result_summary"].startswith("Refund RFD-3081")
        assert await ledger.get(ws, refund_key) == refund_first.result

        recorded = mock_app.state.mock_backend.tool_calls
        assert len([call for call in recorded if call["idempotencyKey"] == read_key]) == 1
        assert len([call for call in recorded if call["idempotencyKey"] == refund_key]) == 1
    finally:
        if client is not None:
            await client.aclose()
        if pool is not None and pool.is_open:
            await pool.close()
        await _cleanup_ledger_rows(dsn, [ws])


class _BarrierConnector:
    def __init__(self, results: dict[str, ToolResult]) -> None:
        self._results = results
        self.calls: list[str] = []
        self._second_entered = asyncio.Event()

    async def call(self, request: ToolCallRequest, ctx: WorkspaceContext) -> ToolResult:
        self.calls.append(request.call_id)
        if request.call_id == "call-race-1":
            await asyncio.wait_for(self._second_entered.wait(), timeout=5.0)
        else:
            self._second_entered.set()
        return self._results[request.call_id]


@pytest.mark.asyncio
async def test_executor_concurrent_cold_miss_reconciles_over_postgres_live() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)
    ws = f"ws_pr135_live_{uuid4()}"
    pool: PostgresPool | None = None
    try:
        pool = await _open_migrated_pool(dsn, min_size=2, max_size=6)
        ledger = PostgresLedger(pool)
        result_1 = ToolResult(
            status="succeeded",
            data={
                "refund_id": "RFD-1",
                "amount": 120.0,
                "status": "completed",
                "winner": "one",
            },
            error=None,
        )
        result_2 = ToolResult(
            status="succeeded",
            data={
                "refund_id": "RFD-2",
                "amount": 120.0,
                "status": "completed",
                "winner": "two",
            },
            error=None,
        )
        connector = _BarrierConnector({"call-race-1": result_1, "call-race-2": result_2})
        executor = Executor(
            _registry(),
            connector,  # type: ignore[arg-type]
            ExecutorOptions(ledger=ledger, sleep=_noop_sleep),
        )
        ctx = WorkspaceContext(workspace_id=ws)
        scope = ExecutionScope(agent_id="agent-7", conversation_id="conv-live")
        key = f"idem-race-{uuid4()}"
        arguments = {
            "order_number": "#1042",
            "amount": 120.0,
            "reason": "damaged_on_arrival",
        }
        call_1 = ToolCall(
            call_id="call-race-1",
            tool_id="refund_order",
            arguments=arguments,
            idem_key=key,
        )
        call_2 = ToolCall(
            call_id="call-race-2",
            tool_id="refund_order",
            arguments=arguments,
            idem_key=key,
        )
        events_1: list[tuple[EventType, dict[str, Any]]] = []
        events_2: list[tuple[EventType, dict[str, Any]]] = []

        outcome_1, outcome_2 = await asyncio.gather(
            executor.execute(
                call_1,
                ctx,
                scope,
                emit=lambda kind, data: events_1.append((kind, data)),
            ),
            executor.execute(
                call_2,
                ctx,
                scope,
                emit=lambda kind, data: events_2.append((kind, data)),
            ),
        )

        assert len(connector.calls) == 2
        assert outcome_1.attempts == 1
        assert outcome_2.attempts == 1
        assert {outcome_1.deduplicated, outcome_2.deduplicated} == {False, True}
        stored = await ledger.get(ws, key)
        assert stored is not None
        assert stored in (result_1, result_2)
        assert outcome_1.result == stored
        assert outcome_2.result == stored
        assert call_1.outcome == stored.model_dump(mode="json")
        assert call_2.outcome == stored.model_dump(mode="json")
        assert stored.data is not None
        expected_summary = (
            f"Refund {stored.data['refund_id']} \u00b7 "
            f"AED {stored.data['amount']} \u00b7 {stored.data['status']}"
        )
        for events in (events_1, events_2):
            assert [kind for kind, _ in events] == [
                EventType.TOOL_STARTED,
                EventType.TOOL_COMPLETED,
            ]
            assert events[-1][1]["result_summary"] == expected_summary
    finally:
        if pool is not None and pool.is_open:
            await pool.close()
        await _cleanup_ledger_rows(dsn, [ws])

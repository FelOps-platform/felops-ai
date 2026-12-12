"""Live Postgres integration tests for pool, migrations, checkpointer, and full stack."""

from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import langgraph.checkpoint.serde._msgpack as _msgpack
import psycopg
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from qdrant_client import AsyncQdrantClient

from felops.adapters.ingestion.chunker import FixedSizeChunker
from felops.adapters.postgres import (
    MigrationChecksumError,
    MigrationError,
    PostgresConfig,
    PostgresPool,
    applied_migrations,
    build_postgres_checkpointer,
    redact_dsn,
    run_migrations,
    setup_postgres_checkpointer,
)
from felops.adapters.prompts import FilePromptStore
from felops.app.container import Container, init_container, startup_container
from felops.app.settings import Settings
from felops.domain._freeze import FrozenDict, FrozenList
from felops.domain.agent import (
    AgentConfig,
    AgentInstructions,
    AgentToolConfig,
    HandoffReason,
)
from felops.domain.ingestion import IngestionSource, IngestionStatus, SourceType
from felops.domain.policy import Decision, PolicyDecision
from felops.domain.retrieval_types import Query, RetrievedChunk
from felops.domain.state import (
    AgentState,
    Approval,
    ApprovalStatus,
    Plan,
    PlanStep,
    TraceEvent,
)
from felops.domain.tools import ProposedToolCall, ToolCall
from felops.domain.workspace import WorkspaceContext, make_thread_id
from felops.orchestrator.graph import build_graph, make_thread_config
from felops.ports.llm import LLMChunk, LLMRequest, LLMResponse, ProviderCaps
from felops.services.ingestion import IngestionPipeline

ROOT = Path(__file__).resolve().parents[2]
_ENV_FILE = ROOT / ".env"
_DEFAULT_POSTGRES_DSN = "postgresql://felops:felops_dev@localhost:5432/felops"
_EXPORT_PREFIX = re.compile(r"^export\s+(.*)$")


def _has_valid_trailing(value: str, end: int) -> bool:
    trailing = value[end + 1 :].strip()
    return not trailing or trailing.startswith("#")


def _unquote_env_value(value: str) -> str | None:
    if len(value) < 2 or value[0] not in ('"', "'"):
        return None
    end = value.find(value[0], 1)
    if end == -1 or not _has_valid_trailing(value, end):
        return None
    return value[1:end]


def _parse_env_value(raw: str) -> str:
    value = raw.strip()
    unquoted = _unquote_env_value(value)
    if unquoted is not None:
        return unquoted
    return value.split("#", 1)[0].strip()


def _parse_env_line(raw: str) -> tuple[str, str] | None:
    line = raw.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    match = _EXPORT_PREFIX.match(line)
    if match is not None:
        line = match.group(1)
    key, _, value = line.partition("=")
    key, value = key.strip(), _parse_env_value(value)
    if not key or not value:
        return None
    return key, value


def _load_env_file(path: Path) -> None:
    """Load .env values only where the invoking shell left them unset."""
    if path.is_file():
        for raw in path.read_text(encoding="utf-8").splitlines():
            parsed = _parse_env_line(raw)
            if parsed is not None:
                os.environ.setdefault(*parsed)


_ENV_LOADED = False
_POSTGRES_PROBE_CACHE: dict[str, str | None] = {}


def _ensure_live_env_loaded() -> None:
    global _ENV_LOADED
    if not _ENV_LOADED:
        _load_env_file(_ENV_FILE)
        _ENV_LOADED = True


def _valid_api_key(value: str) -> bool:
    normalized = value.strip().casefold()
    if not normalized:
        return False
    placeholders = {"your_api_key_here", "changeme", "change_me", "placeholder", "api_key"}
    return not (
        normalized in placeholders
        or normalized.startswith(("your_", "replace_", "${", "<"))
        or normalized.endswith(">")
        or "placeholder" in normalized
    )


def _resolve_postgres_dsn() -> str:
    _ensure_live_env_loaded()
    nested = os.getenv("DATABASE__URL", "").strip()
    if nested:
        return nested
    flat = os.getenv("DATABASE_URL", "").strip()
    if flat:
        return flat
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
        cfg = PostgresConfig(
            dsn=dsn,
            min_size=1,
            max_size=1,
            connect_timeout=2.0,
            pool_timeout=2.0,
        )
        pool = PostgresPool(cfg)
        await pool.open()
        healthy = await pool.health_check()
        if not healthy:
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


async def _probe_qdrant(url: str, *, api_key: str | None, timeout: int) -> None:
    client = AsyncQdrantClient(url=url, api_key=api_key, timeout=min(timeout, 5))
    try:
        await client.collection_exists("__felops_pg_live_health__")
    except Exception as exc:  # pragma: no cover - external service availability
        pytest.skip(f"Qdrant is not reachable at {url}: {type(exc).__name__}")
    finally:
        await client.close()


async def _probe_tei(url: str) -> None:
    health_url = f"{url.rstrip('/')}/health"
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(health_url)
            response.raise_for_status()
    except Exception as exc:  # pragma: no cover - external service availability
        pytest.skip(f"TEI is not reachable at {health_url}: {type(exc).__name__}")


async def _open_checkpointer_pool(
    dsn: str, *, min_size: int = 1, max_size: int = 3
) -> tuple[PostgresPool, AsyncPostgresSaver]:
    pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=min_size, max_size=max_size))
    await pool.open()
    checkpointer = build_postgres_checkpointer(pool)
    await setup_postgres_checkpointer(checkpointer)
    return pool, checkpointer


async def _delete_threads(dsn: str, thread_ids: list[str]) -> None:
    if not thread_ids:
        return
    pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=1))
    try:
        await pool.open()
        checkpointer = build_postgres_checkpointer(pool)
        await setup_postgres_checkpointer(checkpointer)
        for thread_id in thread_ids:
            await checkpointer.adelete_thread(thread_id)
    finally:
        await pool.close()


async def _shutdown_container(container: Container | None) -> None:
    if container is None:
        return
    await container.message_service.shutdown()
    await container.event_bus.close()
    for adapter in (
        container.knowledge_sources,
        container.embedding,
        container.vector_store,
        container.connector,
        container.catalog_source,
        container.postgres,
    ):
        close_fn = getattr(adapter, "close", None)
        if callable(close_fn):
            await close_fn()


class _FakeRetriever:
    async def retrieve(self, q: Query, ctx: WorkspaceContext) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id="chunk-ship-1",
                source_id="src-ship-1",
                content=(
                    "Standard shipping is AED 25 for orders below AED 250. "
                    "Dubai delivery takes 1 to 2 business days."
                ),
                score=0.94,
                metadata={"source_name": "shipping-delivery.txt"},
            )
        ]


class _FakeStreamingLLM:
    def __init__(self, answers: list[str]) -> None:
        self.capabilities = ProviderCaps(tools=False, json_mode=True, max_ctx=8192)
        self._answers = list(answers)
        self.calls: list[LLMRequest] = []

    async def complete(self, req: LLMRequest) -> LLMResponse:
        raise NotImplementedError("streaming path expected")

    async def stream(self, req: LLMRequest) -> AsyncIterator[LLMChunk]:
        self.calls.append(req)
        answer = self._answers[len(self.calls) - 1]
        payload = json.dumps({"confidence": 0.92, "citations": [1], "answer": answer})
        yield LLMChunk(delta=payload[:20])
        yield LLMChunk(delta=payload[20:], finish_reason="stop")


pytestmark = pytest.mark.live


@pytest.mark.asyncio
async def test_postgres_pool_and_migrations_lifecycle_live(tmp_path: Path) -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=2))
    tmp_schema = f"felops_mig_test_{uuid.uuid4().hex[:12]}"
    schema_pool_1: AsyncConnectionPool[Any] | None = None
    schema_pool_2: AsyncConnectionPool[Any] | None = None

    try:
        await pool.open()
        assert pool.is_open is True
        assert await pool.health_check() is True

        # Packaged baseline migration is idempotent against the shared DB.
        await run_migrations(pool)
        assert await run_migrations(pool) == []
        packaged_rows = await applied_migrations(pool)
        assert any(row["version"] == 1 and row["name"] == "baseline" for row in packaged_rows)

        # Isolate temp DDL/checksum/rollback/concurrency tests in a dedicated schema
        # without public in search_path so felops_schema_migrations is local to tmp_schema.
        async with pool.connection() as conn:
            await conn.execute(f"CREATE SCHEMA {tmp_schema}")

        pool_kwargs = {
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
            "options": f"-c search_path={tmp_schema}",
        }
        schema_pool_1 = AsyncConnectionPool(
            conninfo=dsn, min_size=1, max_size=2, open=False, kwargs=pool_kwargs
        )
        schema_pool_2 = AsyncConnectionPool(
            conninfo=dsn, min_size=1, max_size=2, open=False, kwargs=pool_kwargs
        )
        await schema_pool_1.open(wait=True, timeout=5.0)
        await schema_pool_2.open(wait=True, timeout=5.0)

        assert await applied_migrations(schema_pool_1) == []

        mig_1 = tmp_path / "0001_baseline.sql"
        mig_2 = tmp_path / "0002_create_items.sql"
        mig_1.write_text("SELECT 1;\n", encoding="utf-8")
        mig_2_sql = "CREATE TABLE mig_items (id INTEGER PRIMARY KEY, label TEXT NOT NULL);\n"
        mig_2.write_text(mig_2_sql, encoding="utf-8")

        applied = await run_migrations(schema_pool_1, migrations_dir=tmp_path)
        assert applied == [1, 2]
        assert await run_migrations(schema_pool_1, migrations_dir=tmp_path) == []

        rows = await applied_migrations(schema_pool_1)
        assert [row["version"] for row in rows] == [1, 2]
        async with schema_pool_1.connection() as conn:
            cur = await conn.execute("SELECT to_regclass('mig_items') AS tbl")
            tbl_row = await cur.fetchone()
            assert tbl_row is not None and tbl_row["tbl"] == "mig_items"

        # Checksum drift detection raises MigrationChecksumError.
        mig_2.write_text(mig_2_sql + "-- drifted\n", encoding="utf-8")
        with pytest.raises(MigrationChecksumError):
            await run_migrations(schema_pool_1, migrations_dir=tmp_path)
        mig_2.write_text(mig_2_sql, encoding="utf-8")

        # Faulty migration rolls back atomically (neither table nor version 3 commits).
        mig_3_broken = tmp_path / "0003_broken.sql"
        mig_3_broken.write_text(
            "CREATE TABLE should_rollback (id INTEGER PRIMARY KEY);\nTHIS IS INVALID SQL SYNTAX;\n",
            encoding="utf-8",
        )
        with pytest.raises(MigrationError, match="0003_broken") as err_info:
            await run_migrations(schema_pool_1, migrations_dir=tmp_path)
        assert isinstance(err_info.value.__cause__, psycopg.Error)

        rows_after_error = await applied_migrations(schema_pool_1)
        assert [row["version"] for row in rows_after_error] == [1, 2]
        async with schema_pool_1.connection() as conn:
            cur = await conn.execute("SELECT to_regclass('should_rollback') AS tbl")
            rollback_row = await cur.fetchone()
            assert rollback_row is not None and rollback_row["tbl"] is None

        # Advisory lock serializes concurrent callers so version 3 applies exactly once.
        mig_3_broken.unlink()
        mig_3_ok = tmp_path / "0003_concurrent.sql"
        mig_3_ok.write_text(
            "CREATE TABLE concurrent_items (id INTEGER PRIMARY KEY);\n",
            encoding="utf-8",
        )
        r1, r2 = await asyncio.gather(
            run_migrations(schema_pool_1, migrations_dir=tmp_path),
            run_migrations(schema_pool_2, migrations_dir=tmp_path),
        )
        assert sorted([*r1, *r2]) == [3]

        final_rows = await applied_migrations(schema_pool_1)
        assert [row["version"] for row in final_rows] == [1, 2, 3]
        async with schema_pool_1.connection() as conn:
            cur = await conn.execute("SELECT to_regclass('concurrent_items') AS tbl")
            concurrent_row = await cur.fetchone()
            assert concurrent_row is not None and concurrent_row["tbl"] == "concurrent_items"
    finally:
        if schema_pool_2 is not None:
            await schema_pool_2.close()
        if schema_pool_1 is not None:
            await schema_pool_1.close()
        if pool.is_open:
            async with pool.connection() as conn:
                await conn.execute(f"DROP SCHEMA IF EXISTS {tmp_schema} CASCADE")
            await pool.close()


@pytest.mark.asyncio
async def test_full_agent_state_strict_msgpack_round_trip_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    monkeypatch.setattr(_msgpack, "STRICT_MSGPACK_ENABLED", True)

    workspace_id = f"ws-msgpack-{uuid.uuid4().hex[:8]}"
    conversation_id = f"conv-msgpack-{uuid.uuid4().hex[:8]}"
    thread_id = make_thread_id(workspace_id, conversation_id)
    thread_cfg = make_thread_config(workspace_id, conversation_id)

    def _passthrough(state: AgentState) -> dict[str, Any]:
        return {}

    def _compile_passthrough(checkpointer: AsyncPostgresSaver) -> Any:
        builder = StateGraph(AgentState)
        builder.add_node("passthrough", _passthrough)
        builder.add_edge(START, "passthrough")
        builder.add_edge("passthrough", END)
        return builder.compile(checkpointer=checkpointer)

    expires_at = datetime(2026, 12, 20, 15, 30, tzinfo=timezone.utc)
    trace_ts = datetime(2026, 12, 12, 23, 0, tzinfo=timezone.utc)
    input_state = AgentState(
        workspace_id=workspace_id,
        agent_id="agent-strict-1",
        sub_agent_id="customer_support",
        audience="external",
        channel="widget",
        locale="ar-EG",
        conversation_id=conversation_id,
        preview=True,
        agent_config=AgentConfig(
            name="Dar Nour Concierge",
            description="Bilingual customer support assistant",
            instructions=AgentInstructions(
                role="Help customers in English and Arabic.",
                language_constraints="Match customer language.",
                response_format="Short grounded answers.",
            ),
            tools=[
                AgentToolConfig(tool_id="lookup_order", requires_approval=False),
                AgentToolConfig(tool_id="refund_order", requires_approval=True),
            ],
        ),
        effective_tools={"customer_support": ["lookup_order", "refund_order"]},
        messages=[
            HumanMessage(content="Where is order #1042? أين طلبي رقم ١٠٤٢؟", id="msg-h1"),
            AIMessage(content="Order #1042 is out for delivery. طلبك قيد التوصيل.", id="msg-a1"),
        ],
        plan=Plan(
            steps=[
                PlanStep(
                    step_id="step-1",
                    description="Lookup order status",
                    tool_id="lookup_order",
                    status="done",
                ),
                PlanStep(
                    step_id="step-2",
                    description="Refund order if lost",
                    tool_id="refund_order",
                    depends_on=["step-1"],
                    status="pending",
                ),
            ],
            cursor=1,
        ),
        retrieved_context=[
            RetrievedChunk(
                chunk_id="chunk-1",
                source_id="src-1",
                content="Orders ship within 24h. يتم شحن الطلبات خلال ٢٤ ساعة.",
                score=0.93,
                metadata={"source_name": "shipping-delivery.txt", "locale": "bilingual"},
            )
        ],
        route="task",
        conversation_mode="active",
        guardrails_blocked=False,
        draft_answer="Order #1042 is in transit.",
        citations=[{"chunk_id": "chunk-1", "source_id": "src-1", "source_name": "shipping"}],
        tool_calls=[
            ToolCall(
                call_id="call-hist-1",
                tool_id="lookup_order",
                connector_id="shopify",
                tool_name="lookup_order",
                arguments={"order_id": "1042"},
                params_hash="ph-1",
                idem_key="idem-hist-1",
                outcome={"status": "succeeded", "data": {"state": "in_transit"}, "error": None},
            )
        ],
        pending_approvals=[
            Approval(
                approval_id="appr-1",
                call_id="call-2",
                tool_id="refund_order",
                action="refund",
                integration="shopify",
                params={
                    "order_id": "1042",
                    "nested": {"currency": "AED", "full_refund": True},
                    "items": ["sku-1", {"qty": 2}],
                },
                params_hash="ph-2",
                effect_summary="Refund AED 250 for order #1042",
                status=ApprovalStatus.PENDING,
                expires_at=expires_at,
                approver_id=None,
            )
        ],
        proposed_tool_call=ProposedToolCall(
            call_id="call-2",
            tool_id="refund_order",
            arguments={"order_id": "1042"},
        ),
        selected_tool_call=ToolCall(
            call_id="call-2",
            tool_id="refund_order",
            connector_id="shopify",
            tool_name="refund_order",
            arguments={"order_id": "1042"},
            params_hash="ph-2",
            idem_key="idem-2",
            outcome={"status": "failed", "data": None, "error": {"code": "tool_failed"}},
        ),
        policy_decision=Decision(
            decision=PolicyDecision.REQUIRE_APPROVAL,
            reason="User marked refund_order as requires_approval",
        ),
        tool_selection_error="schema_warning_example",
        turn_tool_calls=[
            ToolCall(
                call_id="call-2",
                tool_id="refund_order",
                connector_id="shopify",
                arguments={"order_id": "1042"},
                params_hash="ph-2",
                idem_key="idem-2",
                outcome={"status": "failed", "data": None, "error": {"code": "tool_failed"}},
            )
        ],
        needs_clarification=True,
        execution_trace=[
            TraceEvent(
                event_type="retrieval.completed",
                timestamp=trace_ts,
                data={"chunk_count": 1, "locale": "ar-EG"},
            )
        ],
        confidence=0.88,
        handoff=HandoffReason.TOOL_FAILED,
    )

    pool_1: PostgresPool | None = None
    pool_2: PostgresPool | None = None
    try:
        pool_1, cp_1 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
        graph_1 = _compile_passthrough(cp_1)
        await graph_1.ainvoke(input_state, config=thread_cfg)
        await pool_1.close()
        pool_1 = None

        pool_2, cp_2 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
        graph_2 = _compile_passthrough(cp_2)
        snapshot = await graph_2.aget_state(thread_cfg)
        values = snapshot.values

        assert values["workspace_id"] == workspace_id
        assert values["agent_id"] == "agent-strict-1"
        assert values["sub_agent_id"] == "customer_support"
        assert values["audience"] == "external"
        assert values["channel"] == "widget"
        assert values["locale"] == "ar-EG"
        assert values["conversation_id"] == conversation_id
        assert values["preview"] is True
        assert values["agent_config"] == input_state.agent_config
        assert values["effective_tools"] == input_state.effective_tools
        assert len(values["messages"]) == 2
        assert isinstance(values["messages"][0], HumanMessage)
        assert isinstance(values["messages"][1], AIMessage)
        assert "أين طلبي" in values["messages"][0].content
        assert "طلبك قيد التوصيل" in values["messages"][1].content
        assert isinstance(values["plan"], Plan)
        assert values["plan"] == input_state.plan
        assert isinstance(values["retrieved_context"][0], RetrievedChunk)
        assert values["retrieved_context"] == input_state.retrieved_context
        assert values["route"] == "task"
        assert values["conversation_mode"] == "active"
        assert values["guardrails_blocked"] is False
        assert values["draft_answer"] == input_state.draft_answer
        assert values["citations"] == input_state.citations
        assert isinstance(values["tool_calls"][0], ToolCall)
        assert values["tool_calls"] == input_state.tool_calls
        assert isinstance(values["proposed_tool_call"], ProposedToolCall)
        assert values["proposed_tool_call"] == input_state.proposed_tool_call
        assert isinstance(values["selected_tool_call"], ToolCall)
        assert values["selected_tool_call"] == input_state.selected_tool_call
        assert isinstance(values["policy_decision"], Decision)
        assert values["policy_decision"].decision is PolicyDecision.REQUIRE_APPROVAL
        assert values["tool_selection_error"] == "schema_warning_example"
        assert values["turn_tool_calls"] == input_state.turn_tool_calls
        assert values["needs_clarification"] is True
        assert isinstance(values["execution_trace"][0], TraceEvent)
        assert values["execution_trace"] == input_state.execution_trace
        assert values["confidence"] == pytest.approx(0.88)
        assert values["handoff"] == HandoffReason.TOOL_FAILED
        rehydrated = AgentState.model_validate(values)
        assert rehydrated.handoff is HandoffReason.TOOL_FAILED

        restored_approval = values["pending_approvals"][0]
        assert isinstance(restored_approval, Approval)
        assert restored_approval.status is ApprovalStatus.PENDING
        assert restored_approval.expires_at == expires_at
        assert isinstance(restored_approval.params, FrozenDict)
        assert isinstance(restored_approval.params["nested"], FrozenDict)
        assert isinstance(restored_approval.params["items"], FrozenList)
        assert isinstance(restored_approval.params["items"][1], FrozenDict)
        with pytest.raises(TypeError, match="immutable"):
            restored_approval.params["order_id"] = "tampered"  # type: ignore[index]
        with pytest.raises(TypeError, match="immutable"):
            restored_approval.params["nested"]["currency"] = "USD"
        with pytest.raises(TypeError, match="immutable"):
            restored_approval.params["items"].append("extra")
        with pytest.raises(TypeError, match="immutable"):
            restored_approval.params["items"][1]["qty"] = 99
    finally:
        if pool_1 is not None:
            await pool_1.close()
        if pool_2 is not None:
            await pool_2.close()
        await _delete_threads(dsn, [thread_id])


@pytest.mark.asyncio
async def test_cross_restart_durability_and_agent_config_semantics_live() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    workspace_id = f"ws-durability-{uuid.uuid4().hex[:8]}"
    conversation_id = f"conv-durability-{uuid.uuid4().hex[:8]}"
    thread_id = make_thread_id(workspace_id, conversation_id)
    thread_cfg = make_thread_config(workspace_id, conversation_id)

    config_v1 = AgentConfig(
        name="Dar Nour V1",
        instructions=AgentInstructions(
            role="Answer shipping questions concisely.",
            language_constraints="Reply in English.",
            response_format="One concise sentence.",
        ),
        tools=[AgentToolConfig(tool_id="lookup_order", requires_approval=False)],
    )
    config_v2 = AgentConfig(
        name="Dar Nour V2",
        instructions=AgentInstructions(
            role="Answer shipping and refund questions concisely.",
            language_constraints="Reply in English or Arabic.",
            response_format="Bullet summary.",
        ),
        tools=[
            AgentToolConfig(tool_id="lookup_order", requires_approval=False),
            AgentToolConfig(tool_id="refund_order", requires_approval=True),
        ],
    )

    llm = _FakeStreamingLLM(
        [
            "Standard shipping is AED 25 for orders below AED 250.",
            "Delivery to Dubai takes 1 to 2 business days.",
            "Remote area surcharges are shown at checkout.",
        ]
    )
    retriever = _FakeRetriever()
    prompt_store = FilePromptStore(ROOT / "prompts")

    pool_1: PostgresPool | None = None
    pool_2: PostgresPool | None = None
    pool_3: PostgresPool | None = None
    try:
        pool_1, cp_1 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
        graph_1 = build_graph(cp_1, llm=llm, prompt_store=prompt_store, retriever=retriever)
        await graph_1.ainvoke(
            {
                "workspace_id": workspace_id,
                "agent_id": "agent-1",
                "conversation_id": conversation_id,
                "agent_config": config_v1,
                "effective_tools": {"customer_support": ["lookup_order"]},
                "messages": [HumanMessage(content="How much is standard shipping?")],
            },
            config=thread_cfg,
        )
        await pool_1.close()
        pool_1 = None

        # Simulate restart: open Pool #2 and fresh Graph #2.
        pool_2, cp_2 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
        graph_2 = build_graph(cp_2, llm=llm, prompt_store=prompt_store, retriever=retriever)
        after_turn_1 = await graph_2.aget_state(thread_cfg)
        assert len(after_turn_1.values["messages"]) == 2
        assert after_turn_1.values["agent_config"] == config_v1
        assert after_turn_1.values["effective_tools"] == {"customer_support": ["lookup_order"]}
        assert [e.event_type for e in after_turn_1.values["execution_trace"]] == [
            "retrieval.completed",
            "message.final",
        ]

        # Turn 2 omits agent_config: Turn 1's agent_config V1 must be preserved.
        await graph_2.ainvoke(
            {"messages": [HumanMessage(content="How long does delivery to Dubai take?")]},
            config=thread_cfg,
        )
        after_turn_2 = await graph_2.aget_state(thread_cfg)
        assert len(after_turn_2.values["messages"]) == 4
        assert after_turn_2.values["agent_config"] == config_v1
        assert after_turn_2.values["effective_tools"] == {"customer_support": ["lookup_order"]}

        # Turn 3 supplies updated agent_config V2: V2 must replace V1.
        await graph_2.ainvoke(
            {
                "agent_config": config_v2,
                "effective_tools": {"customer_support": ["lookup_order", "refund_order"]},
                "messages": [HumanMessage(content="What about remote areas?")],
            },
            config=thread_cfg,
        )
        await pool_2.close()
        pool_2 = None

        # Simulate second restart: verify Turn 3 state and V2 persisted.
        pool_3, cp_3 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
        graph_3 = build_graph(cp_3, llm=llm, prompt_store=prompt_store, retriever=retriever)
        after_turn_3 = await graph_3.aget_state(thread_cfg)
        assert len(after_turn_3.values["messages"]) == 6
        assert after_turn_3.values["agent_config"] == config_v2
        assert after_turn_3.values["effective_tools"] == {
            "customer_support": ["lookup_order", "refund_order"]
        }
        assert len(after_turn_3.values["execution_trace"]) == 6
        assert len(llm.calls) == 3
        assert config_v1.name in llm.calls[0].messages[0].content
        assert config_v1.name in llm.calls[1].messages[0].content
        assert config_v2.name in llm.calls[2].messages[0].content
        assert config_v1.name not in llm.calls[2].messages[0].content
    finally:
        if pool_1 is not None:
            await pool_1.close()
        if pool_2 is not None:
            await pool_2.close()
        if pool_3 is not None:
            await pool_3.close()
        await _delete_threads(dsn, [thread_id])


@pytest.mark.asyncio
async def test_workspace_isolation_on_identical_conversation_id_live() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    shared_conv_id = f"shared-conv-{uuid.uuid4().hex[:8]}"
    ws_alpha = f"ws-alpha-{uuid.uuid4().hex[:8]}"
    ws_beta = f"ws-beta-{uuid.uuid4().hex[:8]}"
    tid_alpha = make_thread_id(ws_alpha, shared_conv_id)
    tid_beta = make_thread_id(ws_beta, shared_conv_id)
    cfg_alpha = make_thread_config(ws_alpha, shared_conv_id)
    cfg_beta = make_thread_config(ws_beta, shared_conv_id)

    def _compile_passthrough(checkpointer: AsyncPostgresSaver) -> Any:
        builder = StateGraph(AgentState)
        builder.add_node("passthrough", lambda _state: {})
        builder.add_edge(START, "passthrough")
        builder.add_edge("passthrough", END)
        return builder.compile(checkpointer=checkpointer)

    pool_1: PostgresPool | None = None
    pool_2: PostgresPool | None = None
    try:
        pool_1, cp_1 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
        graph_1 = _compile_passthrough(cp_1)

        await graph_1.ainvoke(
            {
                "workspace_id": ws_alpha,
                "agent_id": "agent-alpha",
                "conversation_id": shared_conv_id,
                "agent_config": AgentConfig(name="Alpha Store"),
                "messages": [HumanMessage(content="Alpha confidential order A-111")],
            },
            config=cfg_alpha,
        )
        await graph_1.ainvoke(
            {
                "workspace_id": ws_beta,
                "agent_id": "agent-beta",
                "conversation_id": shared_conv_id,
                "agent_config": AgentConfig(name="Beta Store"),
                "messages": [HumanMessage(content="Beta confidential order B-222")],
            },
            config=cfg_beta,
        )
        await pool_1.close()
        pool_1 = None

        pool_2, cp_2 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
        graph_2 = _compile_passthrough(cp_2)

        alpha_state = await graph_2.aget_state(cfg_alpha)
        beta_state = await graph_2.aget_state(cfg_beta)

        assert alpha_state.values["workspace_id"] == ws_alpha
        assert alpha_state.values["agent_config"].name == "Alpha Store"
        assert [m.content for m in alpha_state.values["messages"]] == [
            "Alpha confidential order A-111"
        ]

        assert beta_state.values["workspace_id"] == ws_beta
        assert beta_state.values["agent_config"].name == "Beta Store"
        assert [m.content for m in beta_state.values["messages"]] == [
            "Beta confidential order B-222"
        ]
    finally:
        if pool_1 is not None:
            await pool_1.close()
        if pool_2 is not None:
            await pool_2.close()
        await _delete_threads(dsn, [tid_alpha, tid_beta])


@pytest.mark.asyncio
async def test_interrupt_pause_and_resume_across_restart_live() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    workspace_id = f"ws-interrupt-{uuid.uuid4().hex[:8]}"
    conversation_id = f"conv-interrupt-{uuid.uuid4().hex[:8]}"
    thread_id = make_thread_id(workspace_id, conversation_id)
    thread_cfg = make_thread_config(workspace_id, conversation_id)

    agent_config = AgentConfig(
        name="Approval Guarded Store",
        instructions=AgentInstructions(role="Handle refunds with manager approval."),
        tools=[AgentToolConfig(tool_id="refund_order", requires_approval=True)],
    )

    def _compile_interrupt_graph(checkpointer: AsyncPostgresSaver) -> Any:
        def approval_gate_stub(state: AgentState) -> dict[str, Any]:
            decision = interrupt(
                {
                    "approval_id": "appr-1",
                    "tool_id": "refund_order",
                    "order_id": "1042",
                }
            )
            approved = isinstance(decision, dict) and decision.get("decision") == "approved"
            approver_id = decision.get("approver_id") if isinstance(decision, dict) else None
            resolved = Approval(
                approval_id="appr-1",
                call_id="call-1",
                tool_id="refund_order",
                params={"order_id": "1042"},
                params_hash="hash-1042",
                status=ApprovalStatus.APPROVED if approved else ApprovalStatus.REJECTED,
                approver_id=approver_id,
            )
            return {
                "pending_approvals": [resolved],
                "messages": [AIMessage(content=f"Refund {resolved.status.value} by {approver_id}")],
                "execution_trace": [
                    TraceEvent(
                        event_type="approval.resolved",
                        data={"approval_id": "appr-1", "status": resolved.status.value},
                    )
                ],
            }

        builder = StateGraph(AgentState)
        builder.add_node("approval_gate_stub", approval_gate_stub)
        builder.add_edge(START, "approval_gate_stub")
        builder.add_edge("approval_gate_stub", END)
        return builder.compile(checkpointer=checkpointer)

    pool_1: PostgresPool | None = None
    pool_2: PostgresPool | None = None
    try:
        pool_1, cp_1 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
        graph_1 = _compile_interrupt_graph(cp_1)
        paused_result = await graph_1.ainvoke(
            {
                "workspace_id": workspace_id,
                "agent_id": "agent-appr-1",
                "conversation_id": conversation_id,
                "agent_config": agent_config,
                "messages": [HumanMessage(content="Please refund order #1042")],
            },
            config=thread_cfg,
        )
        assert "__interrupt__" in paused_result
        await pool_1.close()
        pool_1 = None

        # Simulate restart and resume with Command(resume=...).
        pool_2, cp_2 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
        graph_2 = _compile_interrupt_graph(cp_2)

        reloaded_paused = await graph_2.aget_state(thread_cfg)
        assert reloaded_paused.next == ("approval_gate_stub",)
        assert any(task.interrupts for task in reloaded_paused.tasks)
        assert reloaded_paused.values["agent_config"] == agent_config

        resumed = await graph_2.ainvoke(
            Command(resume={"decision": "approved", "approver_id": "mgr-1"}),
            config=thread_cfg,
        )
        assert "__interrupt__" not in resumed

        final_state = await graph_2.aget_state(thread_cfg)
        assert final_state.next == ()
        assert final_state.values["agent_config"] == agent_config
        assert final_state.values["pending_approvals"][0].status is ApprovalStatus.APPROVED
        assert final_state.values["pending_approvals"][0].approver_id == "mgr-1"
        assert any(
            isinstance(msg, AIMessage) and "approved by mgr-1" in msg.content
            for msg in final_state.values["messages"]
        )
        assert final_state.values["execution_trace"][-1].event_type == "approval.resolved"
    finally:
        if pool_1 is not None:
            await pool_1.close()
        if pool_2 is not None:
            await pool_2.close()
        await _delete_threads(dsn, [thread_id])


@pytest.mark.asyncio
async def test_live_end_to_end_postgres_tei_qdrant_llm_restart_durability() -> None:
    _ensure_live_env_loaded()
    api_key = os.getenv("LLM__API_KEY", "").strip()
    if not _valid_api_key(api_key):
        pytest.skip("LLM__API_KEY is missing or is a placeholder")

    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    embedding_url = os.getenv("EMBEDDING__URL", "http://localhost:8081").strip()
    embedding_url = embedding_url or "http://localhost:8081"
    qdrant_url = os.getenv("VECTOR__URL", "http://localhost:6333").strip()
    qdrant_url = qdrant_url or "http://localhost:6333"
    provider_name = os.getenv("LLM__PROVIDER", "groq").strip() or "groq"
    model = (
        os.getenv("FELOPS_LIVE_LLM_MODEL")
        or os.getenv("LLM__MODEL")
        or "openai/gpt-oss-20b"
    ).strip() or "openai/gpt-oss-20b"

    collection = f"felops_live_pg_e2e_{uuid.uuid4().hex[:12]}"
    settings = Settings(
        _env_file=None,
        database={"url": dsn, "checkpointer_backend": "postgres"},
        embedding={"url": embedding_url},
        vector={"url": qdrant_url, "collection_name": collection},
        llm={"provider": provider_name, "model": model, "api_key": api_key},
        backend={"url": None},
    )

    await _probe_qdrant(
        qdrant_url,
        api_key=settings.vector.api_key,
        timeout=settings.vector.timeout,
    )
    await _probe_tei(embedding_url)

    workspace_id = f"live-pg-ws-{uuid.uuid4().hex[:8]}"
    agent_id = f"live-pg-agent-{uuid.uuid4().hex[:8]}"
    conversation_id = f"live-pg-conv-{uuid.uuid4().hex[:8]}"
    thread_id = make_thread_id(workspace_id, conversation_id)
    thread_cfg = make_thread_config(workspace_id, conversation_id)

    agent_config = AgentConfig(
        name="Mina Shipping Support",
        instructions=AgentInstructions(
            role="Answer shipping questions using retrieved policy and conversation history.",
            language_constraints="Reply clearly in English.",
            response_format="Give a concise, factual answer addressing every question asked.",
        ),
    )

    container_1: Container | None = None
    container_2: Container | None = None
    admin_client = AsyncQdrantClient(
        url=qdrant_url,
        api_key=settings.vector.api_key,
        timeout=settings.vector.timeout,
    )
    collection_may_exist = False

    try:
        container_1 = init_container(settings)
        await startup_container(container_1)
        assert container_1.postgres is not None and container_1.postgres.is_open is True
        assert isinstance(container_1.checkpointer, AsyncPostgresSaver)
        assert container_1.embedding is not None
        assert container_1.vector_store is not None

        shipping_path = ROOT / "fixtures/kb/en/shipping-delivery.txt"
        pipeline = IngestionPipeline(
            container_1.embedding,
            container_1.vector_store,
            chunker=FixedSizeChunker(),
        )
        collection_may_exist = True
        ingest_result = await pipeline.ingest(
            IngestionSource(
                workspace_id=workspace_id,
                agent_id=agent_id,
                source_id=f"shipping-en-{uuid.uuid4().hex[:8]}",
                type=SourceType.TEXT,
                name=shipping_path.name,
                ref=shipping_path.read_text(encoding="utf-8"),
            )
        )
        assert ingest_result.status is IngestionStatus.READY
        assert ingest_result.chunks > 0

        turn_1 = await container_1.graph.ainvoke(
            {
                "workspace_id": workspace_id,
                "agent_id": agent_id,
                "conversation_id": conversation_id,
                "sub_agent_id": "customer_support",
                "agent_config": agent_config,
                "messages": [
                    HumanMessage(
                        content=(
                            "Hi, my name is Tariq and my order is #99104. "
                            "How much is standard shipping?"
                        )
                    )
                ],
            },
            config=thread_cfg,
        )
        turn_1_final = next(
            e for e in turn_1["execution_trace"] if e.event_type == "message.final"
        )
        assert "25" in turn_1_final.data["text"]
        assert turn_1_final.data["citations"]

        # Simulate full API shutdown/restart.
        await _shutdown_container(container_1)
        assert container_1.postgres.is_open is False
        container_1 = None

        container_2 = init_container(settings)
        await startup_container(container_2)
        assert container_2.postgres is not None and container_2.postgres.is_open is True
        assert isinstance(container_2.checkpointer, AsyncPostgresSaver)

        # Turn 2 omits agent_config and asks for both prior user details and a KB citation.
        turn_2 = await container_2.graph.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            "What name and order number did I give you earlier, "
                            "and how long does delivery to Dubai take?"
                        )
                    )
                ]
            },
            config=thread_cfg,
        )
        turn_2_finals = [
            e for e in turn_2["execution_trace"] if e.event_type == "message.final"
        ]
        assert len(turn_2_finals) == 2
        turn_2_answer = turn_2_finals[-1].data["text"]
        assert "tariq" in turn_2_answer.casefold()
        assert "99104" in turn_2_answer
        assert "business day" in turn_2_answer.casefold() or "1" in turn_2_answer

        persisted = await container_2.graph.aget_state(thread_cfg)
        assert persisted.values["agent_config"] == agent_config
        assert len(persisted.values["messages"]) == 4
    finally:
        try:
            await _shutdown_container(container_1)
        finally:
            try:
                await _shutdown_container(container_2)
            finally:
                try:
                    if collection_may_exist and await admin_client.collection_exists(collection):
                        await admin_client.delete_collection(collection)
                finally:
                    try:
                        await admin_client.close()
                    finally:
                        await _delete_threads(dsn, [thread_id])

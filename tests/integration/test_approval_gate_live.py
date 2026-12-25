"""Live Postgres, HTTP mock-backend, and LLM integration tests for approval_gate (Task 3.2)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import langgraph.checkpoint.serde._msgpack as _msgpack
import pytest
import uvicorn
from fastapi import FastAPI
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from mocks.mock_backend.app import MockBackendConfig, create_app

from felops.adapters.connector import BackendConnector, BackendConnectorConfig
from felops.adapters.postgres import (
    PostgresConfig,
    PostgresPool,
    build_postgres_checkpointer,
    redact_dsn,
    setup_postgres_checkpointer,
)
from felops.adapters.prompts import FilePromptStore
from felops.app.container import Container, init_container, startup_container
from felops.app.settings import Settings
from felops.domain._freeze import FrozenDict
from felops.domain.agent import AgentConfig, AgentInstructions, AgentToolConfig
from felops.domain.events import EventEnvelope, EventType
from felops.domain.job import JobStatus
from felops.domain.policy import Decision, PolicyDecision
from felops.domain.state import ApprovalStatus, TraceEvent
from felops.domain.workspace import WorkspaceContext, make_thread_id
from felops.orchestrator.graph import build_graph, make_thread_config
from felops.ports.llm import LLMProvider
from felops.services.executor import Executor
from felops.services.message_service import ConversationBusy, MessageService, SubmitMessageCommand
from felops.services.policy import PolicyEngine
from felops.services.tool_registry import ToolRegistry
from tests.fakes.scripted_llm import ScriptedLLM, answer_step, raw_step, tool_step

ROOT = Path(__file__).resolve().parents[2]
_ENV_FILE = ROOT / ".env"
_DEFAULT_POSTGRES_DSN = "postgresql://felops:felops_dev@localhost:5432/felops"
_EXPORT_PREFIX = re.compile(r"^export\s+(.*)$")
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")

_TEST_AI_TOKEN = "test-live-ai-identity-token"
_TEST_BACKEND_TOKEN = "test-live-backend-identity-token"

_BASE_TIME = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
_SEND_INVOICE_ARGS: dict[str, Any] = {
    "invoice_number": "INV-2210",
    "amount": 349.0,
    "recipient_email": "sara.ali@example.com",
    "order_number": "#1042",
}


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
            if ":" in thread_id:
                ws_id, conv_id = thread_id.split(":", 1)
                async with pool.connection() as conn:
                    cur = await conn.execute(
                        "SELECT to_regclass('public.jobs') IS NOT NULL AS exists"
                    )
                    row = await cur.fetchone()
                    if row and row.get("exists"):
                        await conn.execute(
                            "DELETE FROM jobs WHERE workspace_id = %s AND conversation_id = %s",
                            (ws_id, conv_id),
                        )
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


@asynccontextmanager
async def _run_mock_backend_server(
    **config_kwargs: Any,
) -> AsyncIterator[tuple[FastAPI, str]]:
    """Run mock_backend on a free loopback TCP port so BackendConnector exercises real HTTP."""
    app = create_app(
        MockBackendConfig(
            ai_identity_token=_TEST_AI_TOKEN,
            backend_identity_token=_TEST_BACKEND_TOKEN,
            **config_kwargs,
        )
    )
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    port = int(sock.getsockname()[1])

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
        lifespan="off",
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None
    serve_task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        while not server.started:
            if serve_task.done():
                await serve_task
                raise RuntimeError("mock_backend uvicorn server exited before startup")
            await asyncio.sleep(0.01)
        yield app, f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(serve_task, timeout=5.0)
        finally:
            sock.close()


class _MutableClock:
    def __init__(self, initial: datetime = _BASE_TIME) -> None:
        self.now = initial

    def __call__(self) -> datetime:
        return self.now


def _load_registry() -> ToolRegistry:
    return ToolRegistry.from_files(
        ROOT / "fixtures" / "catalog" / "catalog.json",
        ROOT / "config" / "subagents",
    )


def _make_agent_config(
    *tools: tuple[str, bool],
    role: str = "Help customers with orders and invoices using available tools.",
) -> AgentConfig:
    return AgentConfig(
        name="Dar Nour Concierge",
        instructions=AgentInstructions(
            role=role,
            language_constraints="Reply clearly in the customer's language.",
            response_format=(
                "Always include exact order numbers, tracking numbers, statuses, "
                "invoice numbers, and recipient emails returned by tools."
            ),
        ),
        tools=[AgentToolConfig(tool_id=t, requires_approval=a) for t, a in tools],
    )


async def _run_graph_stream(
    graph: Any, input_value: Any, config: dict[str, Any]
) -> tuple[dict[str, Any], list[TraceEvent]]:
    final_state: dict[str, Any] = {}
    traces: list[TraceEvent] = []
    interrupts: Any = None
    async for mode, payload in graph.astream(
        input_value, config=config, stream_mode=["values", "updates", "custom"]
    ):
        if mode == "values":
            final_state = payload
        elif mode == "custom" and isinstance(payload, TraceEvent):
            traces.append(payload)
        elif mode == "updates" and isinstance(payload, dict):
            if "__interrupt__" in payload:
                interrupts = payload["__interrupt__"]
            for node_name, node_output in payload.items():
                if node_name == "__interrupt__" or not isinstance(node_output, dict):
                    continue
                traces.extend(
                    ev
                    for ev in (node_output.get("execution_trace") or ())
                    if isinstance(ev, TraceEvent)
                )
    if interrupts is not None:
        final_state["__interrupt__"] = interrupts
    return final_state, traces


def _build_postgres_tool_graph(
    checkpointer: AsyncPostgresSaver,
    *,
    llm: LLMProvider,
    backend_url: str,
    clock: Callable[[], datetime] | None = None,
    approval_ttl_seconds: float = 86_400.0,
) -> tuple[Any, ToolRegistry, BackendConnector]:
    registry = _load_registry()
    connector = BackendConnector(
        BackendConnectorConfig(url=backend_url, ai_identity_token=_TEST_AI_TOKEN)
    )
    graph = build_graph(
        checkpointer=checkpointer,
        llm=llm,
        prompt_store=FilePromptStore(ROOT / "prompts"),
        tool_registry=registry,
        policy_evaluator=PolicyEngine(registry),
        tool_executor=Executor(registry, connector),
        approval_ttl_seconds=approval_ttl_seconds,
        clock=clock,
    )
    return graph, registry, connector


pytestmark = pytest.mark.live


@pytest.mark.asyncio
async def test_sara_ali_live_llm_postgres_restart_approval_and_execution_live() -> None:
    _ensure_live_env_loaded()
    api_key = os.getenv("LLM__API_KEY", "").strip()
    if not _valid_api_key(api_key):
        pytest.skip("LLM__API_KEY is missing or is a placeholder")

    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    provider_name = os.getenv("LLM__PROVIDER", "groq").strip() or "groq"
    model = os.getenv("LLM__MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b"

    workspace_id = f"live-apr-ws-{uuid.uuid4().hex[:8]}"
    agent_id = f"live-apr-agent-{uuid.uuid4().hex[:8]}"
    conversation_id = f"live-apr-conv-{uuid.uuid4().hex[:8]}"
    thread_id = make_thread_id(workspace_id, conversation_id)
    thread_cfg = make_thread_config(workspace_id, conversation_id)

    agent_config = _make_agent_config(
        ("lookup_order", False),
        ("send_invoice", True),
        role=(
            "You are a customer support assistant for Dar Nour. "
            "Use lookup_order to check order details and send_invoice to email invoices "
            "whenever the customer provides the required parameters."
        ),
    )

    container_1: Container | None = None
    container_2: Container | None = None
    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = Settings(
                _env_file=None,
                database={"url": dsn, "checkpointer_backend": "postgres"},
                embedding={"url": None},
                vector={"url": None},
                llm={
                    "provider": provider_name,
                    "model": model,
                    "api_key": api_key,
                    "tools": True,
                },
                backend={"url": backend_url},
                auth={"ai_identity_token": _TEST_AI_TOKEN},
            )

            container_1 = init_container(settings)
            await startup_container(container_1)
            assert container_1.postgres is not None and container_1.postgres.is_open is True
            assert isinstance(container_1.checkpointer, AsyncPostgresSaver)
            assert container_1.connector is not None

            # Step A: Turn 1 — auto-allowed lookup_order runs immediately.
            turn_1_state, turn_1_traces = await _run_graph_stream(
                container_1.graph,
                {
                    "workspace_id": workspace_id,
                    "agent_id": agent_id,
                    "conversation_id": conversation_id,
                    "sub_agent_id": "customer_support",
                    "agent_config": agent_config,
                    "messages": [HumanMessage(content="Where is my order #1042?")],
                },
                thread_cfg,
            )
            assert "__interrupt__" not in turn_1_state
            recorded_calls = mock_app.state.mock_backend.tool_calls
            assert len(recorded_calls) == 1
            assert recorded_calls[0]["toolId"] == "lookup_order"
            assert recorded_calls[0]["workspace_id"] == workspace_id

            turn_1_final = next(
                ev for ev in turn_1_traces if ev.event_type == EventType.MESSAGE_FINAL.value
            )
            turn_1_text = turn_1_final.data["text"].casefold()
            assert "1042" in turn_1_text
            assert "shipped" in turn_1_text
            assert "trk8812" in turn_1_text

            # Step B: Turn 2 — send_invoice requires approval -> PAUSE before any Backend call.
            paused_state, pause_traces = await _run_graph_stream(
                container_1.graph,
                {
                    "messages": [
                        HumanMessage(
                            content=(
                                "Please send invoice INV-2210 for 349 AED to "
                                "sara.ali@example.com for order #1042"
                            )
                        )
                    ]
                },
                thread_cfg,
            )
            assert "__interrupt__" in paused_state
            paused_snapshot = await container_1.graph.aget_state(thread_cfg)
            assert paused_snapshot.next == ("approval_gate",)
            assert paused_snapshot.tasks and paused_snapshot.tasks[0].interrupts

            pending = paused_snapshot.values["pending_approvals"]
            assert len(pending) == 1
            approval = pending[0]
            assert approval.approval_id.startswith("apr_")
            assert approval.status is ApprovalStatus.PENDING
            assert isinstance(approval.params, FrozenDict)
            assert approval.params["invoice_number"] == "INV-2210"
            assert approval.params["recipient_email"] == "sara.ali@example.com"
            assert float(approval.params["amount"]) == pytest.approx(349.0)

            req_event = next(
                ev for ev in pause_traces if ev.event_type == EventType.APPROVAL_REQUIRED.value
            )
            assert set(req_event.data.keys()) == {
                "approval_id",
                "action",
                "integration",
                "params",
                "params_hash",
                "effect_summary",
                "expires_at",
            }
            assert req_event.data["approval_id"] == approval.approval_id
            assert req_event.data["action"] == "send_invoice"

            holding_final = next(
                ev for ev in pause_traces if ev.event_type == EventType.MESSAGE_FINAL.value
            )
            assert "requires approval" in holding_final.data["text"].casefold()
            assert len(mock_app.state.mock_backend.tool_calls) == 1

            # Step C: Full Container & PostgresPool shutdown + restart.
            await _shutdown_container(container_1)
            assert container_1.postgres.is_open is False
            container_1 = None

            container_2 = init_container(settings)
            await startup_container(container_2)
            assert container_2.postgres is not None and container_2.postgres.is_open is True
            assert isinstance(container_2.checkpointer, AsyncPostgresSaver)

            reloaded = await container_2.graph.aget_state(thread_cfg)
            assert reloaded.next == ("approval_gate",)
            assert reloaded.tasks and reloaded.tasks[0].interrupts
            assert reloaded.values["active_approval_id"] == approval.approval_id
            assert reloaded.values["pending_approvals"][0].approval_id == approval.approval_id
            assert reloaded.values["pending_approvals"][0].status is ApprovalStatus.PENDING
            assert isinstance(reloaded.values["pending_approvals"][0].params, FrozenDict)
            assert reloaded.values["agent_config"] == agent_config

            # Step D: Approve & resume -> executes send_invoice once with initiated_by=mem_77.
            resumed_state, resume_traces = await _run_graph_stream(
                container_2.graph,
                Command(
                    resume={
                        "decision": "approved",
                        "approver_id": "mem_77",
                        "agent_config": agent_config,
                    }
                ),
                thread_cfg,
            )
            assert "__interrupt__" not in resumed_state
            assert not any(
                ev.event_type == EventType.APPROVAL_REQUIRED.value for ev in resume_traces
            )
            all_required = [
                ev
                for ev in resumed_state["execution_trace"]
                if ev.event_type == EventType.APPROVAL_REQUIRED.value
            ]
            assert len(all_required) == 1

            resolved_ev = next(
                ev for ev in resume_traces if ev.event_type == EventType.APPROVAL_RESOLVED.value
            )
            assert resolved_ev.data == {
                "approval_id": approval.approval_id,
                "decision": "approved",
                "approver_id": "mem_77",
            }

            assert [c["toolId"] for c in mock_app.state.mock_backend.tool_calls] == [
                "lookup_order",
                "send_invoice",
            ]
            send_call = mock_app.state.mock_backend.tool_calls[1]
            assert send_call["arguments"]["invoice_number"] == "INV-2210"
            assert send_call["arguments"]["recipient_email"] == "sara.ali@example.com"

            completed_ev = next(
                ev for ev in resume_traces if ev.event_type == EventType.TOOL_COMPLETED.value
            )
            assert completed_ev.data["status"] == "succeeded"
            assert completed_ev.data["initiated_by"] == "mem_77"

            resumed_final = next(
                ev for ev in resume_traces if ev.event_type == EventType.MESSAGE_FINAL.value
            )
            final_text = resumed_final.data["text"].casefold()
            assert "inv-2210" in final_text
            assert "sara.ali@example.com" in final_text
            assert "requires approval" not in final_text
            assert resumed_state["approved_by"] is None
            assert resumed_state["active_approval_id"] is None
    finally:
        try:
            await _shutdown_container(container_1)
        finally:
            try:
                await _shutdown_container(container_2)
            finally:
                await _delete_threads(dsn, [thread_id])


@pytest.mark.asyncio
async def test_approval_pause_reject_and_revoked_after_postgres_restart_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    monkeypatch.setattr(_msgpack, "STRICT_MSGPACK_ENABLED", True)

    thread_ids: list[str] = []
    pools: list[PostgresPool] = []
    connectors: list[BackendConnector] = []

    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            # (a) Explicit rejection across Postgres restart.
            ws_rej = f"live-rej-ws-{uuid.uuid4().hex[:8]}"
            conv_rej = f"live-rej-conv-{uuid.uuid4().hex[:8]}"
            tid_rej = make_thread_id(ws_rej, conv_rej)
            cfg_rej = make_thread_config(ws_rej, conv_rej)
            thread_ids.append(tid_rej)

            clock_rej = _MutableClock(_BASE_TIME)
            llm_rej = ScriptedLLM(
                [tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_pg_rej")]
            )
            pool_rej_1, cp_rej_1 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
            pools.append(pool_rej_1)
            graph_rej_1, _, conn_rej_1 = _build_postgres_tool_graph(
                cp_rej_1, llm=llm_rej, backend_url=backend_url, clock=clock_rej
            )
            connectors.append(conn_rej_1)

            await _run_graph_stream(
                graph_rej_1,
                {
                    "workspace_id": ws_rej,
                    "agent_id": "agent-rej",
                    "conversation_id": conv_rej,
                    "agent_config": _make_agent_config(("send_invoice", True)),
                    "messages": [HumanMessage(content="Send invoice INV-2210")],
                },
                cfg_rej,
            )
            await conn_rej_1.close()
            await pool_rej_1.close()

            pool_rej_2, cp_rej_2 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
            pools.append(pool_rej_2)
            graph_rej_2, _, conn_rej_2 = _build_postgres_tool_graph(
                cp_rej_2, llm=llm_rej, backend_url=backend_url, clock=clock_rej
            )
            connectors.append(conn_rej_2)

            reloaded_rej = await graph_rej_2.aget_state(cfg_rej)
            assert reloaded_rej.next == ("approval_gate",)
            restored_approval = reloaded_rej.values["pending_approvals"][0]
            assert isinstance(restored_approval.params, FrozenDict)
            with pytest.raises(TypeError, match="immutable"):
                restored_approval.params["amount"] = 999.0  # type: ignore[index]

            resumed_rej, traces_rej = await _run_graph_stream(
                graph_rej_2,
                Command(resume={"decision": "rejected", "approver_id": "mem_reject"}),
                cfg_rej,
            )
            assert mock_app.state.mock_backend.tool_calls == []
            assert resumed_rej["pending_approvals"][0].status is ApprovalStatus.REJECTED
            assert resumed_rej["pending_approvals"][0].approver_id == "mem_reject"
            assert resumed_rej["policy_decision"] == Decision(
                decision=PolicyDecision.DENY, reason="approval_rejected"
            )
            assert not any(
                ev.event_type == EventType.APPROVAL_REQUIRED.value for ev in traces_rej
            )
            resolved_rej = next(
                ev for ev in traces_rej if ev.event_type == EventType.APPROVAL_RESOLVED.value
            )
            assert resolved_rej.data == {
                "approval_id": restored_approval.approval_id,
                "decision": "rejected",
                "approver_id": "mem_reject",
            }
            assert "rejected" in resumed_rej["messages"][-1].content.casefold()
            await conn_rej_2.close()
            await pool_rej_2.close()

            # (b) Approved resume with tool omitted from resume-time agent_config -> revoked.
            ws_rev = f"live-rev-ws-{uuid.uuid4().hex[:8]}"
            conv_rev = f"live-rev-conv-{uuid.uuid4().hex[:8]}"
            tid_rev = make_thread_id(ws_rev, conv_rev)
            cfg_rev = make_thread_config(ws_rev, conv_rev)
            thread_ids.append(tid_rev)

            clock_rev = _MutableClock(_BASE_TIME)
            llm_rev = ScriptedLLM(
                [tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_pg_rev")]
            )
            pool_rev_1, cp_rev_1 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
            pools.append(pool_rev_1)
            graph_rev_1, _, conn_rev_1 = _build_postgres_tool_graph(
                cp_rev_1, llm=llm_rev, backend_url=backend_url, clock=clock_rev
            )
            connectors.append(conn_rev_1)

            await _run_graph_stream(
                graph_rev_1,
                {
                    "workspace_id": ws_rev,
                    "agent_id": "agent-rev",
                    "conversation_id": conv_rev,
                    "agent_config": _make_agent_config(("send_invoice", True)),
                    "messages": [HumanMessage(content="Send invoice INV-2210")],
                },
                cfg_rev,
            )
            await conn_rev_1.close()
            await pool_rev_1.close()

            pool_rev_2, cp_rev_2 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
            pools.append(pool_rev_2)
            graph_rev_2, _, conn_rev_2 = _build_postgres_tool_graph(
                cp_rev_2, llm=llm_rev, backend_url=backend_url, clock=clock_rev
            )
            connectors.append(conn_rev_2)

            resumed_rev, traces_rev = await _run_graph_stream(
                graph_rev_2,
                Command(
                    resume={
                        "decision": "approved",
                        "approver_id": "mem_revoked",
                        "agent_config": _make_agent_config(("lookup_order", False)),
                    }
                ),
                cfg_rev,
            )
            assert mock_app.state.mock_backend.tool_calls == []
            assert resumed_rev["pending_approvals"][0].status is ApprovalStatus.REJECTED
            assert resumed_rev["policy_decision"] == Decision(
                decision=PolicyDecision.DENY, reason="approval_tool_revoked"
            )
            resolved_rev = next(
                ev for ev in traces_rev if ev.event_type == EventType.APPROVAL_RESOLVED.value
            )
            assert resolved_rev.data["decision"] == "rejected"
            assert "no longer authorized" in resumed_rev["messages"][-1].content.casefold()
            await conn_rev_2.close()
            await pool_rev_2.close()

            # (c) Expired TTL across Postgres restart.
            ws_exp = f"live-exp-ws-{uuid.uuid4().hex[:8]}"
            conv_exp = f"live-exp-conv-{uuid.uuid4().hex[:8]}"
            tid_exp = make_thread_id(ws_exp, conv_exp)
            cfg_exp = make_thread_config(ws_exp, conv_exp)
            thread_ids.append(tid_exp)

            clock_exp = _MutableClock(_BASE_TIME)
            llm_exp = ScriptedLLM(
                [tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_pg_exp")]
            )
            pool_exp_1, cp_exp_1 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
            pools.append(pool_exp_1)
            graph_exp_1, _, conn_exp_1 = _build_postgres_tool_graph(
                cp_exp_1,
                llm=llm_exp,
                backend_url=backend_url,
                clock=clock_exp,
                approval_ttl_seconds=3600.0,
            )
            connectors.append(conn_exp_1)

            await _run_graph_stream(
                graph_exp_1,
                {
                    "workspace_id": ws_exp,
                    "agent_id": "agent-exp",
                    "conversation_id": conv_exp,
                    "agent_config": _make_agent_config(("send_invoice", True)),
                    "messages": [HumanMessage(content="Send invoice INV-2210")],
                },
                cfg_exp,
            )
            await conn_exp_1.close()
            await pool_exp_1.close()

            clock_exp.now = _BASE_TIME + timedelta(seconds=3601)
            pool_exp_2, cp_exp_2 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
            pools.append(pool_exp_2)
            graph_exp_2, _, conn_exp_2 = _build_postgres_tool_graph(
                cp_exp_2,
                llm=llm_exp,
                backend_url=backend_url,
                clock=clock_exp,
                approval_ttl_seconds=3600.0,
            )
            connectors.append(conn_exp_2)

            resumed_exp, traces_exp = await _run_graph_stream(
                graph_exp_2,
                Command(resume={"decision": "approved", "approver_id": "mem_late"}),
                cfg_exp,
            )
            assert mock_app.state.mock_backend.tool_calls == []
            assert resumed_exp["pending_approvals"][0].status is ApprovalStatus.EXPIRED
            assert resumed_exp["policy_decision"] == Decision(
                decision=PolicyDecision.DENY, reason="approval_expired"
            )
            resolved_exp = next(
                ev for ev in traces_exp if ev.event_type == EventType.APPROVAL_RESOLVED.value
            )
            assert resolved_exp.data["decision"] == "expired"
            assert "expired" in resumed_exp["messages"][-1].content.casefold()
    finally:
        for conn in connectors:
            await conn.close()
        for pool in pools:
            if pool.is_open:
                await pool.close()
        await _delete_threads(dsn, thread_ids)


@pytest.mark.asyncio
async def test_message_service_waiting_approval_and_sse_envelopes_with_postgres_live() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    workspace_id = f"live-svc-ws-{uuid.uuid4().hex[:8]}"
    agent_id = f"live-svc-agent-{uuid.uuid4().hex[:8]}"
    conversation_id = f"live-svc-conv-{uuid.uuid4().hex[:8]}"
    thread_id = make_thread_id(workspace_id, conversation_id)
    thread_cfg = make_thread_config(workspace_id, conversation_id)

    llm = ScriptedLLM(
        [
            raw_step(
                json.dumps(
                    {
                        "steps": [
                            {
                                "step_id": "step_1",
                                "description": "Send invoice INV-2210",
                                "tool_id": "send_invoice",
                                "depends_on": [],
                                "arguments": _SEND_INVOICE_ARGS,
                            }
                        ]
                    }
                )
            )
        ]
    )
    agent_config = _make_agent_config(("send_invoice", True))
    container: Container | None = None

    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = Settings(
                _env_file=None,
                database={"url": dsn, "checkpointer_backend": "postgres"},
                embedding={"url": None},
                vector={"url": None},
                router={"enabled": False},
                backend={"url": backend_url},
                auth={"ai_identity_token": _TEST_AI_TOKEN},
            )
            container = init_container(settings, llm=llm)
            await startup_container(container)
            assert isinstance(container.checkpointer, AsyncPostgresSaver)

            events: list[EventEnvelope] = []
            tasks_drained = asyncio.Event()

            async def _collect_sse() -> None:
                assert container is not None
                async for env in container.event_bus.subscribe(
                    workspace_id, conversation_id, keepalive_seconds=0.1
                ):
                    if env is None:
                        if tasks_drained.is_set():
                            break
                        continue
                    events.append(env)
                    if env.type is EventType.JOB_COMPLETED:
                        break

            subscriber_task = asyncio.create_task(_collect_sse())
            await asyncio.sleep(0)

            job = await container.message_service.submit_message(
                SubmitMessageCommand(
                    workspace=WorkspaceContext(workspace_id=workspace_id),
                    conversation_id=conversation_id,
                    idempotency_key=f"idem-{uuid.uuid4().hex[:8]}",
                    agent_id=agent_id,
                    channel="widget",
                    content="Please send invoice INV-2210 for 349 AED to sara.ali@example.com",
                    locale="en",
                    sender=None,
                    agent_config=agent_config,
                )
            )
            await asyncio.gather(*list(container.message_service._tasks))
            tasks_drained.set()
            await asyncio.wait_for(subscriber_task, timeout=5.0)

            assert mock_app.state.mock_backend.tool_calls == []
            assert job.status is JobStatus.WAITING_APPROVAL
            assert job.approval_id is not None and job.approval_id.startswith("apr_")
            assert job.finished_at is None
            assert job.error is None

            snapshot = await container.graph.aget_state(thread_cfg)
            assert snapshot.next == ("approval_gate",)
            assert snapshot.values["active_approval_id"] == job.approval_id

            event_types = [ev.type for ev in events]
            assert EventType.PLAN_CREATED in event_types
            assert EventType.APPROVAL_REQUIRED in event_types
            assert EventType.MESSAGE_DELTA in event_types
            assert EventType.MESSAGE_FINAL in event_types
            assert EventType.JOB_COMPLETED not in event_types
            assert event_types.index(EventType.PLAN_CREATED) < event_types.index(
                EventType.APPROVAL_REQUIRED
            )

            req_env = next(ev for ev in events if ev.type is EventType.APPROVAL_REQUIRED)
            wire = req_env.model_dump(mode="json")
            assert set(wire.keys()) == {
                "event_id",
                "seq",
                "ts",
                "type",
                "workspace_id",
                "agent_id",
                "sub_agent_id",
                "conversation_id",
                "job_id",
                "data",
            }
            assert wire["workspace_id"] == workspace_id
            assert wire["agent_id"] == agent_id
            assert wire["conversation_id"] == conversation_id
            assert wire["job_id"] == job.job_id
            assert set(wire["data"].keys()) == {
                "approval_id",
                "action",
                "integration",
                "params",
                "params_hash",
                "effect_summary",
                "expires_at",
            }
            assert wire["data"]["approval_id"] == job.approval_id
            assert wire["data"]["action"] == "send_invoice"

            delta_text = "".join(
                ev.data["text"] for ev in events if ev.type is EventType.MESSAGE_DELTA
            )
            final_env = next(ev for ev in events if ev.type is EventType.MESSAGE_FINAL)
            assert delta_text == final_env.data["text"]
            assert "requires approval" in final_env.data["text"].casefold()

            with pytest.raises(ConversationBusy) as exc_info:
                await container.message_service.submit_message(
                    SubmitMessageCommand(
                        workspace=WorkspaceContext(workspace_id=workspace_id),
                        conversation_id=conversation_id,
                        idempotency_key=f"idem-busy-{uuid.uuid4().hex[:8]}",
                        agent_id=agent_id,
                        channel="widget",
                        content="Following up while paused",
                        locale="en",
                        sender=None,
                        agent_config=agent_config,
                    )
                )
            assert exc_info.value.existing_job is not None
            assert exc_info.value.existing_job.job_id == job.job_id
            assert exc_info.value.existing_job.status is JobStatus.WAITING_APPROVAL
            assert exc_info.value.existing_job.approval_id == job.approval_id

            await container.message_service.shutdown()
            assert job.status is JobStatus.WAITING_APPROVAL
            assert job.approval_id == wire["data"]["approval_id"]
            assert job.finished_at is None
            assert job.error is None

            # Simulate restart: a fresh MessageService with empty _active_jobs must
            # still reject a new turn on the paused Postgres checkpoint.
            restarted_service = MessageService(
                container.graph,
                tool_registry=container.tool_registry,
            )
            with pytest.raises(ConversationBusy) as restarted_exc:
                await restarted_service.submit_message(
                    SubmitMessageCommand(
                        workspace=WorkspaceContext(workspace_id=workspace_id),
                        conversation_id=conversation_id,
                        idempotency_key=f"idem-restarted-busy-{uuid.uuid4().hex[:8]}",
                        agent_id=agent_id,
                        channel="widget",
                        content="Turn after restart while approval is pending",
                        locale="en",
                        sender=None,
                        agent_config=agent_config,
                    )
                )
            assert restarted_exc.value.existing_job is None
            assert restarted_exc.value.approval_id == wire["data"]["approval_id"]
            paused_snap = await container.graph.aget_state(
                make_thread_config(workspace_id, conversation_id)
            )
            assert paused_snap.values["active_approval_id"] == wire["data"]["approval_id"]
    finally:
        try:
            await _shutdown_container(container)
        finally:
            await _delete_threads(dsn, [thread_id])


@pytest.mark.asyncio
async def test_approval_workspace_isolation_and_arabic_localization_across_restart_live() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    shared_conv = f"live-shared-conv-{uuid.uuid4().hex[:8]}"
    ws_alpha = f"live-ws-alpha-{uuid.uuid4().hex[:8]}"
    ws_beta = f"live-ws-beta-{uuid.uuid4().hex[:8]}"
    tid_alpha = make_thread_id(ws_alpha, shared_conv)
    tid_beta = make_thread_id(ws_beta, shared_conv)
    cfg_alpha = make_thread_config(ws_alpha, shared_conv)
    cfg_beta = make_thread_config(ws_beta, shared_conv)

    llm_1 = ScriptedLLM(
        [
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_alpha_ar"),
            tool_step("send_invoice", _SEND_INVOICE_ARGS, call_id="call_beta_en"),
        ]
    )
    llm_2 = ScriptedLLM([answer_step("تم إرسال الفاتورة INV-2210 إلى sara.ali@example.com بنجاح.")])
    agent_cfg = _make_agent_config(("send_invoice", True))

    pool_1: PostgresPool | None = None
    pool_2: PostgresPool | None = None
    conn_1: BackendConnector | None = None
    conn_2: BackendConnector | None = None

    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            pool_1, cp_1 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
            graph_1, _, conn_1 = _build_postgres_tool_graph(
                cp_1, llm=llm_1, backend_url=backend_url
            )

            await _run_graph_stream(
                graph_1,
                {
                    "workspace_id": ws_alpha,
                    "agent_id": "agent-alpha",
                    "conversation_id": shared_conv,
                    "locale": "ar",
                    "agent_config": agent_cfg,
                    "messages": [HumanMessage(content="أرسل الفاتورة INV-2210")],
                },
                cfg_alpha,
            )
            await _run_graph_stream(
                graph_1,
                {
                    "workspace_id": ws_beta,
                    "agent_id": "agent-beta",
                    "conversation_id": shared_conv,
                    "locale": "en",
                    "agent_config": agent_cfg,
                    "messages": [HumanMessage(content="Send invoice INV-2210")],
                },
                cfg_beta,
            )
            assert mock_app.state.mock_backend.tool_calls == []

            await conn_1.close()
            conn_1 = None
            await pool_1.close()
            pool_1 = None

            pool_2, cp_2 = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
            graph_2, _, conn_2 = _build_postgres_tool_graph(
                cp_2, llm=llm_2, backend_url=backend_url
            )

            alpha_paused = await graph_2.aget_state(cfg_alpha)
            beta_paused = await graph_2.aget_state(cfg_beta)
            assert alpha_paused.next == ("approval_gate",)
            assert beta_paused.next == ("approval_gate",)

            alpha_apr_id = alpha_paused.values["active_approval_id"]
            beta_apr_id = beta_paused.values["active_approval_id"]
            assert alpha_apr_id != beta_apr_id
            assert isinstance(alpha_paused.values["messages"][-1], AIMessage)
            assert _ARABIC_RE.search(alpha_paused.values["messages"][-1].content)
            assert "requires approval" in beta_paused.values["messages"][-1].content.casefold()

            alpha_resumed, _ = await _run_graph_stream(
                graph_2,
                Command(resume={"decision": "approved", "approver_id": "mem_ar_1"}),
                cfg_alpha,
            )
            assert len(mock_app.state.mock_backend.tool_calls) == 1
            assert mock_app.state.mock_backend.tool_calls[0]["workspace_id"] == ws_alpha
            assert alpha_resumed["pending_approvals"][0].status is ApprovalStatus.APPROVED
            assert _ARABIC_RE.search(alpha_resumed["messages"][-1].content)
            assert "INV-2210" in alpha_resumed["messages"][-1].content

            beta_still_paused = await graph_2.aget_state(cfg_beta)
            assert beta_still_paused.next == ("approval_gate",)
            assert beta_still_paused.values["pending_approvals"][0].status is ApprovalStatus.PENDING

            beta_resumed, _ = await _run_graph_stream(
                graph_2,
                Command(resume={"decision": "rejected", "approver_id": "mem_en_2"}),
                cfg_beta,
            )
            assert len(mock_app.state.mock_backend.tool_calls) == 1
            assert beta_resumed["pending_approvals"][0].status is ApprovalStatus.REJECTED
            assert "rejected" in beta_resumed["messages"][-1].content.casefold()
    finally:
        if conn_1 is not None:
            await conn_1.close()
        if conn_2 is not None:
            await conn_2.close()
        if pool_1 is not None and pool_1.is_open:
            await pool_1.close()
        if pool_2 is not None and pool_2.is_open:
            await pool_2.close()
        await _delete_threads(dsn, [tid_alpha, tid_beta])

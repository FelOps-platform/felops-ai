"""Live & online end-to-end evaluation of Task 3.8: Bounded Planner v0.

Exercises the real ``init_container(Settings(...))`` stack, ``MessageService``,
SSE ``EventBus``, real ``.env`` LLM provider, real Postgres checkpointer and
job repository, real HTTP ``MockBackend``, and real TEI + Qdrant (Scenario 8).

Safety invariants:
- Never print ``.env`` / ``docker/.env`` contents or log API keys/tokens.
- Never delete Docker volumes; clean up only test Postgres threads/jobs and
  isolated test Qdrant collections in ``try/finally``.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from mocks.mock_backend.app import MockBackendConfig, create_app
from qdrant_client import AsyncQdrantClient

from felops.adapters.connector import BackendConnector, BackendConnectorConfig
from felops.adapters.llm.litellm import LiteLLMProvider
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
from felops.domain.agent import AgentConfig, AgentInstructions, AgentToolConfig, HandoffReason
from felops.domain.events import EventEnvelope, EventType
from felops.domain.ingestion import IngestionSource, IngestionStatus, SourceType
from felops.domain.job import Job, JobStatus, JobType
from felops.domain.state import TraceEvent
from felops.domain.workspace import WorkspaceContext, make_thread_id
from felops.orchestrator.graph import build_graph, make_thread_config
from felops.services.executor import Executor
from felops.services.message_service import (
    ConversationBusy,
    SubmitMessageCommand,
    run_graph_job,
)
from felops.services.planner import Planner
from felops.services.policy import PolicyEngine
from felops.services.tool_registry import ToolRegistry

ROOT = Path(__file__).resolve().parents[2]
_ENV_FILE = ROOT / ".env"
_DEFAULT_POSTGRES_DSN = "postgresql://felops:felops_dev@localhost:5432/felops"
_EXPORT_PREFIX = re.compile(r"^export\s+(.*)$")
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")

_TEST_AI_TOKEN = "test-live-planner-ai-token"
_TEST_BACKEND_TOKEN = "test-live-planner-backend-token"

_ENV_LOADED = False
_POSTGRES_PROBE_CACHE: dict[str, str | None] = {}

pytestmark = [pytest.mark.live, pytest.mark.asyncio]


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


def _resolve_llm_env() -> tuple[str, str, str]:
    _ensure_live_env_loaded()
    api_key = os.getenv("LLM__API_KEY", "").strip()
    if not _valid_api_key(api_key):
        pytest.skip("LLM__API_KEY is missing or is a placeholder")
    provider = os.getenv("LLM__PROVIDER", "groq").strip() or "groq"
    model = os.getenv("LLM__MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b"
    return provider, model, api_key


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


async def _probe_qdrant(url: str, *, api_key: str | None, timeout: int) -> None:
    client = AsyncQdrantClient(url=url, api_key=api_key, timeout=min(timeout, 5))
    try:
        await client.collection_exists("__felops_planner_v0_health__")
    except Exception as exc:  # pragma: no cover - external service availability
        pytest.skip(f"Qdrant is not reachable at {url}: {type(exc).__name__}")
    finally:
        await client.close()


async def _probe_tei(url: str) -> None:
    health_url = f"{url.rstrip('/')}/health"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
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


def _load_registry() -> ToolRegistry:
    return ToolRegistry.from_files(
        ROOT / "fixtures" / "catalog" / "catalog.json",
        ROOT / "config" / "subagents",
    )


def _make_agent_config(
    *tools: tuple[str, bool],
    role: str = (
        "You are a customer support assistant for Dar Nour. "
        "Help customers with orders, refunds, invoices, support cases, and store policies "
        "using only verified tools and retrieved knowledge."
    ),
) -> AgentConfig:
    return AgentConfig(
        name="Dar Nour Concierge",
        instructions=AgentInstructions(
            role=role,
            language_constraints=(
                "Always reply clearly in the customer's language (English or Arabic)."
            ),
            response_format=(
                "Always include exact order numbers, tracking numbers, refund amounts, "
                "invoice numbers, case IDs, and recipient emails returned by tools."
            ),
        ),
        tools=[AgentToolConfig(tool_id=t, requires_approval=a) for t, a in tools],
    )


def _make_settings(
    *,
    dsn: str,
    provider: str,
    model: str,
    api_key: str,
    backend_url: str,
    embedding_url: str | None = None,
    vector_url: str | None = None,
    collection_name: str | None = None,
) -> Settings:
    vector_cfg: dict[str, Any] = {"url": vector_url}
    if collection_name is not None:
        vector_cfg["collection_name"] = collection_name
    return Settings(
        _env_file=None,
        database={"url": dsn, "checkpointer_backend": "postgres"},
        embedding={"url": embedding_url},
        vector=vector_cfg,
        llm={
            "provider": provider,
            "model": model,
            "api_key": api_key,
            "tools": True,
        },
        backend={"url": backend_url},
        auth={"ai_identity_token": _TEST_AI_TOKEN},
    )


async def _submit_and_collect_sse(
    container: Container,
    command: SubmitMessageCommand,
    *,
    timeout: float = 45.0,
) -> tuple[Job, list[EventEnvelope]]:
    events: list[EventEnvelope] = []
    tasks_drained = asyncio.Event()

    async def _collect_sse() -> None:
        async for env in container.event_bus.subscribe(
            command.workspace.workspace_id,
            command.conversation_id,
            keepalive_seconds=0.1,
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

    job = await container.message_service.submit_message(command)
    await asyncio.wait_for(
        asyncio.gather(*list(container.message_service._tasks)),
        timeout=timeout,
    )
    await asyncio.sleep(0)
    tasks_drained.set()
    await asyncio.wait_for(subscriber_task, timeout=5.0)
    return job, events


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


def _print_sse_summary(
    scenario: str,
    events: list[EventEnvelope],
    mock_calls: list[dict[str, Any]],
    *,
    snapshot: Any | None = None,
) -> None:
    """Print non-secret structured summary of live plan, tool, approval, handoff, and reply."""
    lines = [f"\n=== LIVE SUMMARY: {scenario} ==="]
    if snapshot is not None:
        vals = getattr(snapshot, "values", {}) or {}
        plan = vals.get("plan")
        plan_summary = (
            [(s.step_id, s.tool_id, s.depends_on, s.status) for s in plan.steps]
            if plan is not None
            else None
        )
        lines.append(
            f"state: route={vals.get('route')!r} handoff={vals.get('handoff')!r} "
            f"plan={plan_summary}"
        )

    lines.append("sse_sequence: " + " -> ".join(ev.type.value for ev in events))
    for ev in events:
        if ev.type is EventType.PLAN_CREATED:
            lines.append(
                f"plan.created steps={json.dumps(ev.data.get('steps'), ensure_ascii=False)}"
            )
        elif ev.type is EventType.RETRIEVAL_COMPLETED:
            lines.append(
                f"retrieval.completed chunk_count={ev.data.get('chunk_count')} "
                f"sources={ev.data.get('sources')}"
            )
        elif ev.type is EventType.TOOL_STARTED:
            lines.append(f"tool.started data={json.dumps(ev.data, ensure_ascii=False)}")
        elif ev.type is EventType.TOOL_COMPLETED:
            lines.append(f"tool.completed data={json.dumps(ev.data, ensure_ascii=False)}")
        elif ev.type is EventType.APPROVAL_REQUIRED:
            lines.append(
                f"approval.required action={ev.data.get('action')} "
                f"approval_id={ev.data.get('approval_id')} params={ev.data.get('params')}"
            )
        elif ev.type is EventType.APPROVAL_RESOLVED:
            lines.append(f"approval.resolved data={json.dumps(ev.data, ensure_ascii=False)}")
        elif ev.type is EventType.HANDOFF_REQUESTED:
            lines.append(f"handoff.requested data={json.dumps(ev.data, ensure_ascii=False)}")
        elif ev.type is EventType.MESSAGE_FINAL:
            lines.append(
                f"message.final citations={len(ev.data.get('citations') or ())} "
                f"text={ev.data.get('text')!r}"
            )

    sanitized_calls = [
        {"toolId": c.get("toolId"), "callId": c.get("callId"), "arguments": c.get("arguments")}
        for c in mock_calls
    ]
    lines.append(f"mock_backend_calls: {json.dumps(sanitized_calls, ensure_ascii=False)}")
    print("\n".join(lines), flush=True)


def _first_event(events: list[EventEnvelope], event_type: EventType) -> EventEnvelope:
    return next(ev for ev in events if ev.type is event_type)


def _event_types(events: list[EventEnvelope]) -> list[EventType]:
    return [ev.type for ev in events]


async def test_live_1_single_step_tool_plan_en() -> None:
    provider, model, api_key = _resolve_llm_env()
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    workspace_id = f"live-p38-s1-ws-{uuid.uuid4().hex[:8]}"
    agent_id = f"live-p38-s1-ag-{uuid.uuid4().hex[:8]}"
    conversation_id = f"live-p38-s1-conv-{uuid.uuid4().hex[:8]}"
    thread_id = make_thread_id(workspace_id, conversation_id)
    thread_cfg = make_thread_config(workspace_id, conversation_id)
    agent_config = _make_agent_config(
        ("lookup_order", False),
        ("get_invoice", False),
        ("create_case", False),
    )

    container: Container | None = None
    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = _make_settings(
                dsn=dsn,
                provider=provider,
                model=model,
                api_key=api_key,
                backend_url=backend_url,
            )
            container = init_container(settings)
            await startup_container(container)

            job, events = await _submit_and_collect_sse(
                container,
                SubmitMessageCommand(
                    workspace=WorkspaceContext(workspace_id=workspace_id),
                    conversation_id=conversation_id,
                    idempotency_key=f"idem-s1-{uuid.uuid4().hex[:8]}",
                    agent_id=agent_id,
                    channel="widget",
                    content="Look up order #1042",
                    locale="en",
                    sender=None,
                    agent_config=agent_config,
                ),
            )
            snapshot = await container.graph.aget_state(thread_cfg)
            mock_calls = mock_app.state.mock_backend.tool_calls
            _print_sse_summary("Scenario 1 (1-step EN)", events, mock_calls, snapshot=snapshot)

            assert job.status is JobStatus.DONE
            plan_events = [ev for ev in events if ev.type is EventType.PLAN_CREATED]
            assert len(plan_events) == 1
            plan_env = plan_events[0]
            assert set(plan_env.model_dump(mode="json").keys()) == {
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
            steps = plan_env.data["steps"]
            assert len(steps) == 1
            assert set(steps[0].keys()) == {
                "step_id",
                "description",
                "tool_id",
                "depends_on",
                "status",
            }
            assert steps[0]["tool_id"] == "lookup_order"
            assert steps[0]["status"] == "pending"

            types = _event_types(events)
            assert EventType.TOOL_STARTED in types
            assert EventType.TOOL_COMPLETED in types
            assert EventType.MESSAGE_FINAL in types
            assert types.index(EventType.PLAN_CREATED) < types.index(EventType.TOOL_STARTED)
            assert types.index(EventType.TOOL_STARTED) < types.index(EventType.TOOL_COMPLETED)
            assert types.index(EventType.TOOL_COMPLETED) < types.index(EventType.MESSAGE_FINAL)
            assert types[-1] is EventType.JOB_COMPLETED

            completed = _first_event(events, EventType.TOOL_COMPLETED)
            assert completed.data["status"] == "succeeded"
            assert completed.data["initiated_by"] == "auto"

            assert len(mock_calls) == 1
            assert mock_calls[0]["toolId"] == "lookup_order"
            assert mock_calls[0]["workspace_id"] == workspace_id

            final_text = _first_event(events, EventType.MESSAGE_FINAL).data["text"]
            assert "TRK8812" in final_text
            assert "1042" in final_text
    finally:
        try:
            await _shutdown_container(container)
        finally:
            await _delete_threads(dsn, [thread_id])


async def test_live_2_two_step_independent_tool_plan_en() -> None:
    provider, model, api_key = _resolve_llm_env()
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    workspace_id = f"live-p38-s2-ws-{uuid.uuid4().hex[:8]}"
    agent_id = f"live-p38-s2-ag-{uuid.uuid4().hex[:8]}"
    conversation_id = f"live-p38-s2-conv-{uuid.uuid4().hex[:8]}"
    thread_id = make_thread_id(workspace_id, conversation_id)
    thread_cfg = make_thread_config(workspace_id, conversation_id)
    agent_config = _make_agent_config(
        ("lookup_order", False),
        ("create_case", False),
    )

    container: Container | None = None
    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = _make_settings(
                dsn=dsn,
                provider=provider,
                model=model,
                api_key=api_key,
                backend_url=backend_url,
            )
            container = init_container(settings)
            await startup_container(container)

            job, events = await _submit_and_collect_sse(
                container,
                SubmitMessageCommand(
                    workspace=WorkspaceContext(workspace_id=workspace_id),
                    conversation_id=conversation_id,
                    idempotency_key=f"idem-s2-{uuid.uuid4().hex[:8]}",
                    agent_id=agent_id,
                    channel="widget",
                    content=(
                        "Look up order #1042 and create a high priority support case for "
                        "sara.ali@example.com about a damaged ceramic lamp"
                    ),
                    locale="en",
                    sender=None,
                    agent_config=agent_config,
                ),
            )
            snapshot = await container.graph.aget_state(thread_cfg)
            mock_calls = mock_app.state.mock_backend.tool_calls
            _print_sse_summary(
                "Scenario 2 (2-step independent EN)", events, mock_calls, snapshot=snapshot
            )

            assert job.status is JobStatus.DONE
            plan_events = [ev for ev in events if ev.type is EventType.PLAN_CREATED]
            assert len(plan_events) == 1
            steps = plan_events[0].data["steps"]
            assert len(steps) == 2
            assert {step["tool_id"] for step in steps} == {"lookup_order", "create_case"}

            assert len(mock_calls) == 2
            assert {call["toolId"] for call in mock_calls} == {"lookup_order", "create_case"}
            case_call = next(call for call in mock_calls if call["toolId"] == "create_case")
            assert case_call["arguments"]["contact_email"] == "sara.ali@example.com"
            assert case_call["arguments"]["priority"] == "high"

            final_text = _first_event(events, EventType.MESSAGE_FINAL).data["text"]
            lowered = final_text.casefold()
            assert "1042" in lowered
            assert "trk8812" in lowered
            assert "case" in lowered or "sara.ali@example.com" in lowered
            assert _event_types(events)[-1] is EventType.JOB_COMPLETED
    finally:
        try:
            await _shutdown_container(container)
        finally:
            await _delete_threads(dsn, [thread_id])


async def test_live_3_two_step_dependent_tool_plan_en() -> None:
    provider, model, api_key = _resolve_llm_env()
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    workspace_id = f"live-p38-s3-ws-{uuid.uuid4().hex[:8]}"
    agent_id = f"live-p38-s3-ag-{uuid.uuid4().hex[:8]}"
    conversation_id = f"live-p38-s3-conv-{uuid.uuid4().hex[:8]}"
    thread_id = make_thread_id(workspace_id, conversation_id)
    thread_cfg = make_thread_config(workspace_id, conversation_id)
    agent_config = _make_agent_config(
        ("lookup_order", False),
        ("refund_order", False),
    )

    container: Container | None = None
    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = _make_settings(
                dsn=dsn,
                provider=provider,
                model=model,
                api_key=api_key,
                backend_url=backend_url,
            )
            container = init_container(settings)
            await startup_container(container)

            job, events = await _submit_and_collect_sse(
                container,
                SubmitMessageCommand(
                    workspace=WorkspaceContext(workspace_id=workspace_id),
                    conversation_id=conversation_id,
                    idempotency_key=f"idem-s3-{uuid.uuid4().hex[:8]}",
                    agent_id=agent_id,
                    channel="widget",
                    content=(
                        "Look up order #1042 and refund the full order amount "
                        "because it arrived damaged"
                    ),
                    locale="en",
                    sender=None,
                    agent_config=agent_config,
                ),
            )
            snapshot = await container.graph.aget_state(thread_cfg)
            mock_calls = mock_app.state.mock_backend.tool_calls
            _print_sse_summary(
                "Scenario 3 (2-step dependent EN)", events, mock_calls, snapshot=snapshot
            )

            assert job.status is JobStatus.DONE
            plan_events = [ev for ev in events if ev.type is EventType.PLAN_CREATED]
            assert len(plan_events) == 1
            steps = plan_events[0].data["steps"]
            assert [step["tool_id"] for step in steps] == ["lookup_order", "refund_order"]
            assert steps[1]["depends_on"] == [steps[0]["step_id"]]

            assert [call["toolId"] for call in mock_calls] == ["lookup_order", "refund_order"]
            refund_args = mock_calls[1]["arguments"]
            assert float(refund_args["amount"]) == pytest.approx(349.0)
            assert refund_args["reason"] in {
                "damaged_on_arrival",
                "defective",
                "wrong_item",
                "changed_mind",
                "other",
            }
            assert str(refund_args["order_number"]).removeprefix("#") == "1042"

            final_text = _first_event(events, EventType.MESSAGE_FINAL).data["text"].casefold()
            assert "refund" in final_text
            assert "349" in final_text
            assert _event_types(events)[-1] is EventType.JOB_COMPLETED
    finally:
        try:
            await _shutdown_container(container)
        finally:
            await _delete_threads(dsn, [thread_id])


async def test_live_4_two_step_approval_pause_and_resume_across_postgres_restart() -> None:
    provider, model, api_key = _resolve_llm_env()
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    workspace_id = f"live-p38-s4-ws-{uuid.uuid4().hex[:8]}"
    agent_id = f"live-p38-s4-ag-{uuid.uuid4().hex[:8]}"
    conversation_id = f"live-p38-s4-conv-{uuid.uuid4().hex[:8]}"
    thread_id = make_thread_id(workspace_id, conversation_id)
    thread_cfg = make_thread_config(workspace_id, conversation_id)
    ctx = WorkspaceContext(workspace_id=workspace_id)
    agent_config = _make_agent_config(
        ("lookup_order", False),
        ("send_invoice", True),
    )

    container_1: Container | None = None
    container_2: Container | None = None
    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = _make_settings(
                dsn=dsn,
                provider=provider,
                model=model,
                api_key=api_key,
                backend_url=backend_url,
            )
            container_1 = init_container(settings)
            await startup_container(container_1)
            assert isinstance(container_1.checkpointer, AsyncPostgresSaver)

            paused_job, pause_events = await _submit_and_collect_sse(
                container_1,
                SubmitMessageCommand(
                    workspace=ctx,
                    conversation_id=conversation_id,
                    idempotency_key=f"idem-s4-pause-{uuid.uuid4().hex[:8]}",
                    agent_id=agent_id,
                    channel="widget",
                    content=(
                        "Look up order #1042 and send invoice INV-2210 for 349 AED "
                        "to sara.ali@example.com"
                    ),
                    locale="en",
                    sender=None,
                    agent_config=agent_config,
                ),
            )
            paused_snap = await container_1.graph.aget_state(thread_cfg)
            mock_calls = mock_app.state.mock_backend.tool_calls
            _print_sse_summary(
                "Scenario 4 Phase A (pause)", pause_events, mock_calls, snapshot=paused_snap
            )

            assert paused_job.status is JobStatus.WAITING_APPROVAL
            assert paused_job.approval_id is not None and paused_job.approval_id.startswith("apr_")

            pause_plan_events = [ev for ev in pause_events if ev.type is EventType.PLAN_CREATED]
            assert len(pause_plan_events) == 1
            assert [s["tool_id"] for s in pause_plan_events[0].data["steps"]] == [
                "lookup_order",
                "send_invoice",
            ]
            assert [c["toolId"] for c in mock_calls] == ["lookup_order"]

            pause_types = _event_types(pause_events)
            assert EventType.APPROVAL_REQUIRED in pause_types
            assert EventType.MESSAGE_FINAL in pause_types
            assert EventType.JOB_COMPLETED not in pause_types
            req_env = _first_event(pause_events, EventType.APPROVAL_REQUIRED)
            assert req_env.data["approval_id"] == paused_job.approval_id
            assert req_env.data["action"] == "send_invoice"
            holding_env = _first_event(pause_events, EventType.MESSAGE_FINAL)
            assert "requires approval" in holding_env.data["text"].casefold()

            with pytest.raises(ConversationBusy):
                await container_1.message_service.submit_message(
                    SubmitMessageCommand(
                        workspace=ctx,
                        conversation_id=conversation_id,
                        idempotency_key=f"idem-s4-busy-{uuid.uuid4().hex[:8]}",
                        agent_id=agent_id,
                        channel="widget",
                        content="Are you still there?",
                        locale="en",
                        sender=None,
                        agent_config=agent_config,
                    )
                )

            # Shut down container_1 and reopen fresh container_2 against the same Postgres DB.
            await _shutdown_container(container_1)
            assert container_1.postgres is not None and container_1.postgres.is_open is False
            container_1 = None

            container_2 = init_container(settings)
            await startup_container(container_2)
            assert container_2.jobs is not None

            reloaded = await container_2.graph.aget_state(thread_cfg)
            assert reloaded.next == ("approval_gate",)
            assert reloaded.values["active_approval_id"] == paused_job.approval_id
            assert reloaded.values["plan"].steps[0].status == "done"
            assert reloaded.values["plan"].steps[1].status == "running"

            resume_job, created = await container_2.jobs.create(
                ctx,
                job_type=JobType.RESUME,
                conversation_id=conversation_id,
                agent_id=agent_id,
                request={
                    "approval_id": paused_job.approval_id,
                    "decision": "approved",
                    "approver_id": "mem_77",
                },
            )
            assert created is True

            resume_events: list[EventEnvelope] = []
            resume_drained = asyncio.Event()

            async def _collect_resume_sse() -> None:
                assert container_2 is not None
                async for env in container_2.event_bus.subscribe(
                    workspace_id, conversation_id, keepalive_seconds=0.1
                ):
                    if env is None:
                        if resume_drained.is_set():
                            break
                        continue
                    resume_events.append(env)
                    if env.type is EventType.JOB_COMPLETED:
                        break

            sub_task = asyncio.create_task(_collect_resume_sse())
            await asyncio.sleep(0)

            await asyncio.wait_for(
                run_graph_job(
                    jobs=container_2.jobs,
                    graph=container_2.graph,
                    ctx=ctx,
                    job=resume_job,
                    graph_input=Command(
                        resume={
                            "decision": "approved",
                            "approver_id": "mem_77",
                            "agent_config": agent_config,
                        }
                    ),
                    config=thread_cfg,
                    event_bus=container_2.event_bus,
                    channel="widget",
                ),
                timeout=45.0,
            )
            await asyncio.sleep(0)
            resume_drained.set()
            await asyncio.wait_for(sub_task, timeout=5.0)

            resumed_snap = await container_2.graph.aget_state(thread_cfg)
            _print_sse_summary(
                "Scenario 4 Phase B (resume after restart)",
                resume_events,
                mock_calls,
                snapshot=resumed_snap,
            )

            assert resume_job.status is JobStatus.DONE
            resume_types = _event_types(resume_events)
            assert EventType.PLAN_CREATED not in resume_types
            assert EventType.APPROVAL_REQUIRED not in resume_types
            assert EventType.APPROVAL_RESOLVED in resume_types
            assert EventType.TOOL_COMPLETED in resume_types
            assert EventType.MESSAGE_FINAL in resume_types
            assert resume_types[-1] is EventType.JOB_COMPLETED

            resolved = _first_event(resume_events, EventType.APPROVAL_RESOLVED)
            assert resolved.data == {
                "approval_id": paused_job.approval_id,
                "decision": "approved",
                "approver_id": "mem_77",
            }
            tool_done = _first_event(resume_events, EventType.TOOL_COMPLETED)
            assert tool_done.data["status"] == "succeeded"
            assert tool_done.data["initiated_by"] == "mem_77"

            assert [c["toolId"] for c in mock_calls] == ["lookup_order", "send_invoice"]
            assert mock_calls[1]["arguments"]["invoice_number"] == "INV-2210"
            assert mock_calls[1]["arguments"]["recipient_email"] == "sara.ali@example.com"

            final_text = (
                _first_event(resume_events, EventType.MESSAGE_FINAL).data["text"].casefold()
            )
            assert "inv-2210" in final_text
            assert "sara.ali@example.com" in final_text
            assert "requires approval" not in final_text
            assert resumed_snap.values["plan"].is_complete()
    finally:
        try:
            await _shutdown_container(container_1)
        finally:
            try:
                await _shutdown_container(container_2)
            finally:
                await _delete_threads(dsn, [thread_id])


async def test_live_5_failed_step_tool_failed_handoff() -> None:
    provider, model, api_key = _resolve_llm_env()
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    thread_ids: list[str] = []

    # Subcase A: Step 1 fails -> Step 2 never executes, handoff.requested(tool_failed).
    ws_a = f"live-p38-s5a-ws-{uuid.uuid4().hex[:8]}"
    ag_a = f"live-p38-s5a-ag-{uuid.uuid4().hex[:8]}"
    conv_a = f"live-p38-s5a-conv-{uuid.uuid4().hex[:8]}"
    tid_a = make_thread_id(ws_a, conv_a)
    thread_ids.append(tid_a)

    # Subcase B: Step 1 succeeds, Step 2 fails -> handoff.requested(tool_failed), never claims sent.
    ws_b = f"live-p38-s5b-ws-{uuid.uuid4().hex[:8]}"
    ag_b = f"live-p38-s5b-ag-{uuid.uuid4().hex[:8]}"
    conv_b = f"live-p38-s5b-conv-{uuid.uuid4().hex[:8]}"
    tid_b = make_thread_id(ws_b, conv_b)
    thread_ids.append(tid_b)

    container_a: Container | None = None
    container_b: Container | None = None
    try:
        async with _run_mock_backend_server(
            failures={"lookup_order": {"code": "provider_error", "message": "Shopify timeout"}}
        ) as (mock_app_a, backend_url_a):
            settings_a = _make_settings(
                dsn=dsn,
                provider=provider,
                model=model,
                api_key=api_key,
                backend_url=backend_url_a,
            )
            container_a = init_container(settings_a)
            await startup_container(container_a)

            job_a, events_a = await _submit_and_collect_sse(
                container_a,
                SubmitMessageCommand(
                    workspace=WorkspaceContext(workspace_id=ws_a),
                    conversation_id=conv_a,
                    idempotency_key=f"idem-s5a-{uuid.uuid4().hex[:8]}",
                    agent_id=ag_a,
                    channel="widget",
                    content=(
                        "Look up order #1042 and create a high priority support case for "
                        "sara.ali@example.com about a damaged ceramic lamp"
                    ),
                    locale="en",
                    sender=None,
                    agent_config=_make_agent_config(
                        ("lookup_order", False),
                        ("create_case", False),
                    ),
                ),
            )
            snap_a = await container_a.graph.aget_state(make_thread_config(ws_a, conv_a))
            calls_a = mock_app_a.state.mock_backend.tool_calls
            _print_sse_summary("Scenario 5A (Step 1 fails)", events_a, calls_a, snapshot=snap_a)

            assert job_a.status is JobStatus.DONE
            assert snap_a.values["plan"].steps[0].status == "failed"
            assert [c["toolId"] for c in calls_a] == ["lookup_order"]
            types_a = _event_types(events_a)
            assert EventType.HANDOFF_REQUESTED in types_a
            assert types_a.index(EventType.HANDOFF_REQUESTED) < types_a.index(
                EventType.MESSAGE_FINAL
            )
            handoff_a = _first_event(events_a, EventType.HANDOFF_REQUESTED)
            assert handoff_a.data == {"reason": HandoffReason.TOOL_FAILED.value}
            reply_a = _first_event(events_a, EventType.MESSAGE_FINAL).data["text"].casefold()
            assert "couldn't complete" in reply_a
            assert "trk8812" not in reply_a

        async with _run_mock_backend_server(
            failures={"send_invoice": {"code": "provider_error", "message": "QuickBooks down"}}
        ) as (mock_app_b, backend_url_b):
            settings_b = _make_settings(
                dsn=dsn,
                provider=provider,
                model=model,
                api_key=api_key,
                backend_url=backend_url_b,
            )
            container_b = init_container(settings_b)
            await startup_container(container_b)

            job_b, events_b = await _submit_and_collect_sse(
                container_b,
                SubmitMessageCommand(
                    workspace=WorkspaceContext(workspace_id=ws_b),
                    conversation_id=conv_b,
                    idempotency_key=f"idem-s5b-{uuid.uuid4().hex[:8]}",
                    agent_id=ag_b,
                    channel="widget",
                    content=(
                        "Look up order #1042 and send invoice INV-2210 for 349 AED "
                        "to sara.ali@example.com"
                    ),
                    locale="en",
                    sender=None,
                    agent_config=_make_agent_config(
                        ("lookup_order", False),
                        ("send_invoice", False),
                    ),
                ),
            )
            snap_b = await container_b.graph.aget_state(make_thread_config(ws_b, conv_b))
            calls_b = mock_app_b.state.mock_backend.tool_calls
            _print_sse_summary("Scenario 5B (Step 2 fails)", events_b, calls_b, snapshot=snap_b)

            assert job_b.status is JobStatus.DONE
            assert snap_b.values["plan"].steps[0].status == "done"
            assert snap_b.values["plan"].steps[1].status == "failed"
            assert [c["toolId"] for c in calls_b] == ["lookup_order", "send_invoice"]
            types_b = _event_types(events_b)
            assert EventType.HANDOFF_REQUESTED in types_b
            assert types_b.index(EventType.HANDOFF_REQUESTED) < types_b.index(
                EventType.MESSAGE_FINAL
            )
            handoff_b = _first_event(events_b, EventType.HANDOFF_REQUESTED)
            assert handoff_b.data == {"reason": HandoffReason.TOOL_FAILED.value}
            reply_b = _first_event(events_b, EventType.MESSAGE_FINAL).data["text"].casefold()
            assert "couldn't complete" in reply_b
            assert "sent" not in reply_b
    finally:
        try:
            await _shutdown_container(container_a)
        finally:
            try:
                await _shutdown_container(container_b)
            finally:
                await _delete_threads(dsn, thread_ids)


async def test_live_6_effective_set_isolation() -> None:
    provider, model, api_key = _resolve_llm_env()
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    workspace_id = f"live-p38-s6-ws-{uuid.uuid4().hex[:8]}"
    agent_id = f"live-p38-s6-ag-{uuid.uuid4().hex[:8]}"
    conversation_id = f"live-p38-s6-conv-{uuid.uuid4().hex[:8]}"
    thread_id = make_thread_id(workspace_id, conversation_id)
    thread_cfg = make_thread_config(workspace_id, conversation_id)
    agent_config = _make_agent_config(
        ("lookup_order", False),
        ("get_invoice", False),
    )

    container: Container | None = None
    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = _make_settings(
                dsn=dsn,
                provider=provider,
                model=model,
                api_key=api_key,
                backend_url=backend_url,
            )
            container = init_container(settings)
            await startup_container(container)

            job, events = await _submit_and_collect_sse(
                container,
                SubmitMessageCommand(
                    workspace=WorkspaceContext(workspace_id=workspace_id),
                    conversation_id=conversation_id,
                    idempotency_key=f"idem-s6-{uuid.uuid4().hex[:8]}",
                    agent_id=agent_id,
                    channel="widget",
                    content="Refund order #1042 for 120 AED because it arrived damaged",
                    locale="en",
                    sender=None,
                    agent_config=agent_config,
                ),
            )
            snapshot = await container.graph.aget_state(thread_cfg)
            mock_calls = mock_app.state.mock_backend.tool_calls
            _print_sse_summary(
                "Scenario 6 (effective-set isolation)", events, mock_calls, snapshot=snapshot
            )

            assert job.status is JobStatus.DONE
            assert snapshot.values["route"] == "task"
            assert all(c["toolId"] != "refund_order" for c in mock_calls)
            reply = _first_event(events, EventType.MESSAGE_FINAL).data["text"].casefold()
            assert "refunded" not in reply
            assert "rfd-" not in reply
    finally:
        try:
            await _shutdown_container(container)
        finally:
            await _delete_threads(dsn, [thread_id])


async def test_live_7_arabic_task_plan() -> None:
    provider, model, api_key = _resolve_llm_env()
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    workspace_id = f"live-p38-s7-ws-{uuid.uuid4().hex[:8]}"
    agent_id = f"live-p38-s7-ag-{uuid.uuid4().hex[:8]}"
    conversation_id = f"live-p38-s7-conv-{uuid.uuid4().hex[:8]}"
    thread_id = make_thread_id(workspace_id, conversation_id)
    thread_cfg = make_thread_config(workspace_id, conversation_id)
    agent_config = _make_agent_config(
        ("lookup_order", False),
        ("get_invoice", False),
    )

    container: Container | None = None
    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = _make_settings(
                dsn=dsn,
                provider=provider,
                model=model,
                api_key=api_key,
                backend_url=backend_url,
            )
            container = init_container(settings)
            await startup_container(container)

            job, events = await _submit_and_collect_sse(
                container,
                SubmitMessageCommand(
                    workspace=WorkspaceContext(workspace_id=workspace_id),
                    conversation_id=conversation_id,
                    idempotency_key=f"idem-s7-{uuid.uuid4().hex[:8]}",
                    agent_id=agent_id,
                    channel="widget",
                    content="تحقق من طلبي رقم #1042",
                    locale="ar",
                    sender=None,
                    agent_config=agent_config,
                ),
            )
            snapshot = await container.graph.aget_state(thread_cfg)
            mock_calls = mock_app.state.mock_backend.tool_calls
            _print_sse_summary("Scenario 7 (Arabic task)", events, mock_calls, snapshot=snapshot)

            assert job.status is JobStatus.DONE
            plan_events = [ev for ev in events if ev.type is EventType.PLAN_CREATED]
            assert len(plan_events) == 1
            assert plan_events[0].data["steps"][0]["tool_id"] == "lookup_order"
            assert [c["toolId"] for c in mock_calls] == ["lookup_order"]

            final_text = _first_event(events, EventType.MESSAGE_FINAL).data["text"]
            assert _ARABIC_RE.search(final_text) is not None
            assert "TRK8812" in final_text
    finally:
        try:
            await _shutdown_container(container)
        finally:
            await _delete_threads(dsn, [thread_id])


async def test_live_8_knowledge_plus_tool_plan_live_tei_qdrant() -> None:
    provider, model, api_key = _resolve_llm_env()
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    embedding_url = os.getenv("EMBEDDING__URL", "http://localhost:8081").strip() or "http://localhost:8081"
    qdrant_url = os.getenv("VECTOR__URL", "http://localhost:6333").strip() or "http://localhost:6333"
    collection = f"felops_live_planner_v0_{uuid.uuid4().hex[:8]}"

    probe_settings = Settings(
        _env_file=None,
        embedding={"url": embedding_url},
        vector={"url": qdrant_url, "collection_name": collection},
    )
    await _probe_qdrant(
        qdrant_url,
        api_key=probe_settings.vector.api_key,
        timeout=probe_settings.vector.timeout,
    )
    await _probe_tei(embedding_url)

    workspace_id = f"live-p38-s8-ws-{uuid.uuid4().hex[:8]}"
    agent_id = f"live-p38-s8-ag-{uuid.uuid4().hex[:8]}"
    conversation_id = f"live-p38-s8-conv-{uuid.uuid4().hex[:8]}"
    thread_id = make_thread_id(workspace_id, conversation_id)
    thread_cfg = make_thread_config(workspace_id, conversation_id)
    agent_config = _make_agent_config(("lookup_order", False))

    kb_path = ROOT / "fixtures" / "kb" / "en" / "returns-refunds.txt"
    kb_text = kb_path.read_text(encoding="utf-8")

    container: Container | None = None
    admin_client = AsyncQdrantClient(
        url=qdrant_url,
        api_key=probe_settings.vector.api_key,
        timeout=probe_settings.vector.timeout,
    )
    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = _make_settings(
                dsn=dsn,
                provider=provider,
                model=model,
                api_key=api_key,
                backend_url=backend_url,
                embedding_url=embedding_url,
                vector_url=qdrant_url,
                collection_name=collection,
            )
            container = init_container(settings)
            await startup_container(container)
            assert container.ingestion is not None

            ingest_result = await container.ingestion.ingest(
                IngestionSource(
                    workspace_id=workspace_id,
                    agent_id=agent_id,
                    source_id="returns-refunds-en",
                    type=SourceType.TEXT,
                    name="returns-refunds.txt",
                    ref=kb_text,
                )
            )
            assert ingest_result.status is IngestionStatus.READY
            assert ingest_result.chunks > 0

            job, events = await _submit_and_collect_sse(
                container,
                SubmitMessageCommand(
                    workspace=WorkspaceContext(workspace_id=workspace_id),
                    conversation_id=conversation_id,
                    idempotency_key=f"idem-s8-{uuid.uuid4().hex[:8]}",
                    agent_id=agent_id,
                    channel="widget",
                    content="Check our return policy and look up order #1042",
                    locale="en",
                    sender=None,
                    agent_config=agent_config,
                ),
            )
            snapshot = await container.graph.aget_state(thread_cfg)
            mock_calls = mock_app.state.mock_backend.tool_calls
            _print_sse_summary(
                "Scenario 8 (Knowledge + Tool live TEI/Qdrant)",
                events,
                mock_calls,
                snapshot=snapshot,
            )

            assert job.status is JobStatus.DONE
            plan_events = [ev for ev in events if ev.type is EventType.PLAN_CREATED]
            assert len(plan_events) == 1
            steps = plan_events[0].data["steps"]
            assert len(steps) == 2
            assert any(step["tool_id"] is None for step in steps)
            assert any(step["tool_id"] == "lookup_order" for step in steps)

            retrieval_env = _first_event(events, EventType.RETRIEVAL_COMPLETED)
            assert retrieval_env.data["chunk_count"] >= 1
            assert [c["toolId"] for c in mock_calls] == ["lookup_order"]

            final_env = _first_event(events, EventType.MESSAGE_FINAL)
            final_text = final_env.data["text"]
            assert "14" in final_text
            assert "TRK8812" in final_text
            assert len(final_env.data["citations"]) >= 1
            assert _event_types(events)[-1] is EventType.JOB_COMPLETED
    finally:
        try:
            if await admin_client.collection_exists(collection):
                await admin_client.delete_collection(collection)
        finally:
            try:
                await admin_client.close()
            finally:
                try:
                    await _shutdown_container(container)
                finally:
                    await _delete_threads(dsn, [thread_id])


async def test_live_9_caps_step_bound_and_duration_cap() -> None:
    provider, model, api_key = _resolve_llm_env()
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    thread_ids: list[str] = []

    # Subcase A: 3-action request bounded to <= 2 steps and <= 2 tool calls.
    ws_a = f"live-p38-s9a-ws-{uuid.uuid4().hex[:8]}"
    ag_a = f"live-p38-s9a-ag-{uuid.uuid4().hex[:8]}"
    conv_a = f"live-p38-s9a-conv-{uuid.uuid4().hex[:8]}"
    tid_a = make_thread_id(ws_a, conv_a)
    thread_ids.append(tid_a)

    # Subcase B: max_plan_duration_seconds=0.05 aborts Step 2 cleanly after Step 1 finishes.
    ws_b = f"live-p38-s9b-ws-{uuid.uuid4().hex[:8]}"
    ag_b = f"live-p38-s9b-ag-{uuid.uuid4().hex[:8]}"
    conv_b = f"live-p38-s9b-conv-{uuid.uuid4().hex[:8]}"
    tid_b = make_thread_id(ws_b, conv_b)
    cfg_b = make_thread_config(ws_b, conv_b)
    thread_ids.append(tid_b)

    container_a: Container | None = None
    pool_b: PostgresPool | None = None
    connector_b: BackendConnector | None = None
    try:
        async with _run_mock_backend_server() as (mock_app_a, backend_url_a):
            settings_a = _make_settings(
                dsn=dsn,
                provider=provider,
                model=model,
                api_key=api_key,
                backend_url=backend_url_a,
            )
            container_a = init_container(settings_a)
            await startup_container(container_a)

            job_a, events_a = await _submit_and_collect_sse(
                container_a,
                SubmitMessageCommand(
                    workspace=WorkspaceContext(workspace_id=ws_a),
                    conversation_id=conv_a,
                    idempotency_key=f"idem-s9a-{uuid.uuid4().hex[:8]}",
                    agent_id=ag_a,
                    channel="widget",
                    content="Look up order #1042, get invoice INV-2210, and get case CASE-5512",
                    locale="en",
                    sender=None,
                    agent_config=_make_agent_config(
                        ("lookup_order", False),
                        ("get_invoice", False),
                        ("get_case", False),
                    ),
                ),
            )
            snap_a = await container_a.graph.aget_state(make_thread_config(ws_a, conv_a))
            calls_a = mock_app_a.state.mock_backend.tool_calls
            _print_sse_summary("Scenario 9A (3-action cap)", events_a, calls_a, snapshot=snap_a)

            assert job_a.status is JobStatus.DONE
            plan_a = _first_event(events_a, EventType.PLAN_CREATED)
            assert 1 <= len(plan_a.data["steps"]) <= 2
            assert len(calls_a) <= 2
            final_a = _first_event(events_a, EventType.MESSAGE_FINAL).data["text"]
            assert "1042" in final_a or "TRK8812" in final_a

        async with _run_mock_backend_server(
            running_responses={"lookup_order": 1, "get_invoice": 1}
        ) as (mock_app_b, backend_url_b):
            pool_b, cp_b = await _open_checkpointer_pool(dsn, min_size=1, max_size=2)
            registry = _load_registry()
            prompt_store = FilePromptStore(ROOT / "prompts")
            llm_b = LiteLLMProvider(
                **Settings(
                    _env_file=None,
                    llm={"provider": provider, "model": model, "api_key": api_key, "tools": True},
                ).llm.to_litellm_config()
            )
            connector_b = BackendConnector(
                BackendConnectorConfig(
                    url=backend_url_b,
                    ai_identity_token=_TEST_AI_TOKEN,
                    running_poll_interval=0.08,
                )
            )
            graph_b = build_graph(
                checkpointer=cp_b,
                llm=llm_b,
                prompt_store=prompt_store,
                tool_registry=registry,
                policy_evaluator=PolicyEngine(registry),
                tool_executor=Executor(registry, connector_b),
                planner=Planner(llm_b, registry, prompt_store, max_steps=2),
                max_plan_steps=2,
                max_tool_steps=2,
                max_plan_duration_seconds=0.05,
            )

            final_state_b, traces_b = await _run_graph_stream(
                graph_b,
                {
                    "workspace_id": ws_b,
                    "agent_id": ag_b,
                    "conversation_id": conv_b,
                    "agent_config": _make_agent_config(
                        ("lookup_order", False),
                        ("get_invoice", False),
                    ),
                    "messages": [
                        HumanMessage(content="Look up order #1042 and get invoice INV-2210")
                    ],
                },
                cfg_b,
            )
            calls_b = mock_app_b.state.mock_backend.tool_calls
            distinct_call_ids = {c["callId"] for c in calls_b}
            trace_types_b = [ev.event_type for ev in traces_b]
            final_trace_b = next(
                ev for ev in traces_b if ev.event_type == EventType.MESSAGE_FINAL.value
            )
            print(
                "\n=== LIVE SUMMARY: Scenario 9B (duration cap=0.05s) ===\n"
                f"plan={[(s.step_id, s.tool_id, s.status) for s in final_state_b['plan'].steps]}\n"
                f"handoff={final_state_b['handoff']!r} trace_types={trace_types_b}\n"
                f"distinct_call_ids={len(distinct_call_ids)} "
                f"called_tools={[c['toolId'] for c in calls_b]}\n"
                f"message.final={final_trace_b.data['text']!r}",
                flush=True,
            )

            assert len(final_state_b["plan"].steps) == 2
            assert final_state_b["plan"].steps[0].status == "done"
            assert final_state_b["plan"].steps[1].status == "failed"
            assert final_state_b["handoff"] is HandoffReason.TOOL_FAILED
            assert EventType.HANDOFF_REQUESTED.value in trace_types_b
            assert trace_types_b.index(EventType.HANDOFF_REQUESTED.value) < trace_types_b.index(
                EventType.MESSAGE_FINAL.value
            )
            handoff_ev_b = next(
                ev for ev in traces_b if ev.event_type == EventType.HANDOFF_REQUESTED.value
            )
            assert handoff_ev_b.data == {"reason": "tool_failed"}
            assert len(distinct_call_ids) == 1
            assert len({c["toolId"] for c in calls_b}) == 1
    finally:
        try:
            await _shutdown_container(container_a)
        finally:
            if connector_b is not None:
                await connector_b.close()
            if pool_b is not None and pool_b.is_open:
                await pool_b.close()
            await _delete_threads(dsn, thread_ids)

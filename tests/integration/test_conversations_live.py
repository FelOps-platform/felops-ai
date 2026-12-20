"""Live Postgres, FastAPI, MockBackend, and DeepSeek tests for Task 4.2."""

from __future__ import annotations

import asyncio
import os
import re
import socket
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

import httpx
import psycopg
import pytest
import uvicorn
from fastapi import FastAPI
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from mocks.mock_backend.app import MockBackendConfig, create_app
from psycopg.rows import dict_row

from felops.adapters.postgres import (
    PostgresConfig,
    PostgresConversationRepository,
    PostgresJobRepository,
    PostgresPool,
    applied_migrations,
    redact_dsn,
    run_migrations,
)
from felops.api.routes.approvals import router as approvals_router
from felops.api.routes.events import router as events_router
from felops.api.routes.jobs import router as jobs_router
from felops.api.routes.messages import router as messages_router
from felops.app.container import Container, init_container, startup_container
from felops.app.settings import Settings
from felops.domain.conversation import ConversationMode, MessageRole
from felops.domain.events import EventEnvelope, EventType
from felops.domain.job import JobStatus
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import make_thread_config
from felops.services.event_bus import EventBus
from tests.fakes.conversation_contract import (
    assert_append_message_seq_idempotency_and_limit,
    assert_append_message_validates_inputs_without_orphan_thread,
    assert_bind_job_and_get_thread_by_job,
    assert_concurrent_append_message_unique_sequences,
    assert_concurrent_set_mode_race_safety,
    assert_ensure_thread_defaults_and_v1_pinning,
    assert_get_thread_returns_deep_copy,
    assert_set_mode_expected_modes_guard,
    assert_set_mode_forbids_regression_to_assistance_requested,
    assert_set_mode_transition_matrix,
    assert_workspace_isolation_for_shared_ids,
)
from tests.fakes.retriever import FakeRetriever

ROOT = Path(__file__).resolve().parents[2]
_ENV_FILES = (ROOT / ".env",)
_DEFAULT_POSTGRES_DSN = "postgresql://felops:felops_dev@localhost:5432/felops"
_EXPORT_PREFIX = re.compile(r"^export\s+(.*)$")

_TEST_AI_TOKEN = "test-live-conversations-ai-identity-token"
_TEST_BACKEND_TOKEN = "test-live-conversations-backend-identity-token"

_ENV_LOADED = False
_POSTGRES_PROBE_CACHE: dict[str, str | None] = {}

pytestmark = pytest.mark.live

_DEFAULT_ROLE = (
    "You are a customer support assistant for Dar Nour. "
    "Use lookup_order to check order details and send_invoice to email invoices "
    "whenever the customer asks."
)
_DEFAULT_RESPONSE_FORMAT = (
    "Always include exact order numbers, tracking numbers, statuses, "
    "invoice numbers, and recipient emails returned by tools."
)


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
        for env_file in _ENV_FILES:
            if env_file.is_file():
                _load_env_file(env_file)
                break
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


async def _cleanup_workspaces(dsn: str, workspace_ids: Sequence[str]) -> None:
    unique_ws = sorted({ws for ws in workspace_ids if ws})
    if not unique_ws:
        return
    pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=1))
    try:
        await pool.open()
        async with pool.connection() as conn, conn.cursor() as cur:
            for table in (
                "conversation_messages",
                "conversation_jobs",
                "conversations",
                "jobs",
                "idempotency_ledger",
            ):
                try:
                    await cur.execute(
                        f"DELETE FROM {table} WHERE workspace_id = ANY(%s)",
                        (unique_ws,),
                    )
                except psycopg.errors.UndefinedTable:
                    pass
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                for ws in unique_ws:
                    try:
                        await cur.execute(
                            f"DELETE FROM {table} WHERE thread_id LIKE %s",
                            (f"{ws}:%",),
                        )
                    except psycopg.errors.UndefinedTable:
                        break
    finally:
        await pool.close()


async def _fetch_thread_row(
    dsn: str, workspace_id: str, conversation_id: str
) -> dict[str, Any] | None:
    pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=1))
    try:
        await pool.open()
        async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT workspace_id, conversation_id, agent_id, active_sub_agent_id, "
                "audience, mode, mode_updated_by, mode_updated_at, last_job_id, "
                "message_count, created_at, updated_at "
                "FROM conversations WHERE workspace_id = %s AND conversation_id = %s",
                (workspace_id, conversation_id),
            )
            row = await cur.fetchone()
            return dict(row) if row is not None else None
    finally:
        await pool.close()


async def _shutdown_container(container: Container | None) -> None:
    if container is None:
        return
    try:
        await container.message_service.shutdown()
    finally:
        try:
            await container.event_bus.close()
        finally:
            for adapter in (
                container.knowledge_sources,
                container.embedding,
                container.vector_store,
                container.connector,
                container.catalog_source,
                container.event_sender,
            ):
                close_fn = getattr(adapter, "close", None)
                if callable(close_fn):
                    await close_fn()
            if container.postgres is not None and container.postgres.is_open:
                await container.postgres.close()


@asynccontextmanager
async def _run_mock_backend_server(
    **config_kwargs: Any,
) -> AsyncIterator[tuple[FastAPI, str]]:
    """Run mock_backend on a free loopback TCP port for real HTTP tool calls."""
    mock_app = create_app(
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
        mock_app,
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
        yield mock_app, f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(serve_task, timeout=5.0)
        finally:
            sock.close()


def _build_test_app(container: Container) -> FastAPI:
    test_app = FastAPI(title="Felops AI Live Conversations Test")
    test_app.include_router(messages_router)
    test_app.include_router(approvals_router)
    test_app.include_router(jobs_router)
    test_app.include_router(events_router)
    test_app.state.container = container
    test_app.state.graph = container.graph
    test_app.state.embedding = container.embedding
    test_app.state.vector_store = container.vector_store
    test_app.state.connector = container.connector
    test_app.state.knowledge_sources = container.knowledge_sources
    test_app.state.postgres = container.postgres
    return test_app


def _auth_headers(token: str = _TEST_BACKEND_TOKEN) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _message_payload(
    *,
    agent_id: str,
    content: str,
    tools: list[dict[str, Any]],
    locale: str = "en",
    role: str | None = None,
    response_format: str | None = None,
) -> dict[str, Any]:
    return {
        "agent_id": agent_id,
        "channel": "widget",
        "sender": {"id": "cus_sara_1042", "name": "Sara Ali"},
        "content": content,
        "locale": locale,
        "agent_config": {
            "name": "Dar Nour Concierge",
            "instructions": {
                "role": role or _DEFAULT_ROLE,
                "language_constraints": "Reply clearly in the customer's language.",
                "response_format": response_format or _DEFAULT_RESPONSE_FORMAT,
            },
            "tools": tools,
        },
    }


async def _poll_job_status(
    client: httpx.AsyncClient,
    workspace_id: str,
    job_id: str,
    *,
    targets: set[str],
    headers: dict[str, str],
    timeout_seconds: float = 60.0,
) -> tuple[str, list[str]]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    observed: list[str] = []
    valid_values = {s.value for s in JobStatus}
    while loop.time() < deadline:
        resp = await client.get(
            f"/workspaces/{workspace_id}/jobs/{job_id}",
            headers=headers,
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert set(body.keys()) == {"status"}
        status_value = body["status"]
        assert status_value in valid_values
        observed.append(status_value)
        if status_value in targets:
            return status_value, observed
        await asyncio.sleep(0.1)
    raise AssertionError(
        f"Job {job_id} did not reach {sorted(targets)} within {timeout_seconds}s; "
        f"observed={observed}"
    )


async def _wait_for_webhook(
    mock_app: FastAPI,
    *,
    workspace_id: str,
    job_id: str,
    status: str = "done",
    timeout_seconds: float = 5.0,
) -> list[dict[str, Any]]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    while loop.time() < deadline:
        events = mock_app.state.mock_backend.list_webhooks("job.completed")
        matches = [
            event
            for event in events
            if str(event.get("workspace_id")) == workspace_id
            and str(event.get("job_id")) == job_id
            and event.get("data", {}).get("status") == status
        ]
        if matches:
            return matches
        await asyncio.sleep(0.05)
    raise AssertionError(
        f"job.completed webhook (status={status}) for workspace={workspace_id} "
        f"job={job_id} was not delivered within {timeout_seconds}s"
    )


def _current_seq(event_bus: EventBus, workspace_id: str, conversation_id: str) -> int:
    return int(event_bus._seq.get((workspace_id, conversation_id), 0))


class _EventCollector:
    def __init__(
        self,
        event_bus: EventBus,
        workspace_id: str,
        conversation_id: str,
        *,
        after_seq: int = 0,
    ) -> None:
        self._event_bus = event_bus
        self._workspace_id = workspace_id
        self._conversation_id = conversation_id
        self._after_seq = after_seq
        self.events: list[EventEnvelope] = []
        self._task: asyncio.Task[None] | None = None

    async def _run(self) -> None:
        async with aclosing(
            self._event_bus.subscribe(
                self._workspace_id,
                self._conversation_id,
                after_seq=self._after_seq,
                keepalive_seconds=0.05,
            )
        ) as stream:
            async for envelope in stream:
                if envelope is not None:
                    self.events.append(envelope)

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="live-conversation-events")
        await asyncio.sleep(0)

    async def stop(self) -> list[EventEnvelope]:
        task, self._task = self._task, None
        if task is None:
            return list(self.events)
        await asyncio.sleep(0.05)
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return list(self.events)


async def _post_turn(
    client: httpx.AsyncClient,
    container: Container,
    mock_app: FastAPI,
    *,
    workspace_id: str,
    conversation_id: str,
    agent_id: str,
    content: str,
    tools: list[dict[str, Any]],
    role: str | None = None,
    response_format: str | None = None,
    timeout_seconds: float = 60.0,
) -> tuple[str, list[EventEnvelope], list[dict[str, Any]]]:
    idempotency_key = f"idem-live-{uuid.uuid4().hex}"
    payload = _message_payload(
        agent_id=agent_id,
        content=content,
        tools=tools,
        role=role,
        response_format=response_format,
    )
    before_seq = _current_seq(container.event_bus, workspace_id, conversation_id)
    collector = _EventCollector(
        container.event_bus,
        workspace_id,
        conversation_id,
        after_seq=before_seq,
    )
    await collector.start()
    try:
        resp = await client.post(
            f"/workspaces/{workspace_id}/conversations/{conversation_id}/messages",
            headers={**_auth_headers(), "Idempotency-Key": idempotency_key},
            json=payload,
        )
        assert resp.status_code == 202, resp.text
        body = resp.json()
        assert set(body.keys()) == {"job_id"}
        job_id = body["job_id"]
        assert str(UUID(job_id)) == job_id
        final_status, _ = await _poll_job_status(
            client,
            workspace_id,
            job_id,
            targets={JobStatus.DONE.value, JobStatus.FAILED.value},
            headers=_auth_headers(),
            timeout_seconds=timeout_seconds,
        )
        assert final_status == JobStatus.DONE.value
        webhooks = await _wait_for_webhook(
            mock_app,
            workspace_id=workspace_id,
            job_id=job_id,
            status="done",
        )
        events = await collector.stop()
        return job_id, events, webhooks
    finally:
        await collector.stop()


async def _checkpoint_messages(
    container: Container, workspace_id: str, conversation_id: str
) -> list[Any]:
    snapshot = await container.graph.aget_state(
        make_thread_config(workspace_id, conversation_id)
    )
    return list(snapshot.values["messages"])


def _assert_silent_turn_events(events: Sequence[EventEnvelope], job_id: str) -> None:
    job_events = [event for event in events if event.job_id == job_id]
    assert job_events == []


def _require_live_llm_settings_env() -> tuple[str, str, str]:
    _ensure_live_env_loaded()
    api_key = os.getenv("LLM__API_KEY", "").strip()
    if not _valid_api_key(api_key):
        pytest.skip("LLM__API_KEY is missing or is a placeholder")
    provider_name = os.getenv("LLM__PROVIDER", "groq").strip() or "groq"
    model = os.getenv("LLM__MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b"
    return provider_name, model, api_key


def _build_live_settings(dsn: str, backend_url: str) -> Settings:
    provider_name, model, api_key = _require_live_llm_settings_env()
    return Settings(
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
        auth={
            "ai_identity_token": _TEST_AI_TOKEN,
            "backend_identity_token": _TEST_BACKEND_TOKEN,
        },
    )


def _conversation_retriever(*scopes: tuple[str, str]) -> FakeRetriever:
    """Seed workspace/agent-scoped chunks so active RAG turns call the real LLM."""
    retriever = FakeRetriever()
    for workspace_id, agent_id in scopes:
        retriever.seed(
            [
                RetrievedChunk(
                    chunk_id="delivery-policy",
                    source_id="shipping-delivery",
                    content=(
                        "Standard delivery costs AED 25. Delivery preferences and "
                        "backup addresses shared by the customer earlier in this "
                        "conversation remain part of the conversation history."
                    ),
                    score=0.95,
                    metadata={"source_name": "Shipping and delivery"},
                )
            ],
            workspace_id=workspace_id,
            agent_id=agent_id,
        )
    return retriever


def _assert_job_completed_webhooks(
    webhooks: Sequence[dict[str, Any]],
    *,
    workspace_id: str,
    job_id: str,
    status: str = "done",
) -> None:
    assert webhooks
    assert any(
        webhook.get("type") == "job.completed"
        and webhook.get("workspace_id") == workspace_id
        and webhook.get("job_id") == job_id
        and webhook.get("sub_agent_id") == "customer_support"
        and webhook.get("data") == {"status": status}
        for webhook in webhooks
    )


@pytest.mark.asyncio
async def test_postgres_conversation_repository_full_contract_and_restart_live() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    created_workspaces: list[str] = []

    def _ctx_factory() -> WorkspaceContext:
        ws = f"ws-live-conv-{uuid.uuid4().hex[:12]}"
        created_workspaces.append(ws)
        return WorkspaceContext(workspace_id=ws)

    pool: PostgresPool | None = None
    pool_1: PostgresPool | None = None
    pool_2: PostgresPool | None = None
    try:
        pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=2, max_size=6))
        await pool.open()

        await run_migrations(pool)
        applied = await applied_migrations(pool)
        applied_versions = {row["version"]: row["name"] for row in applied}
        assert applied_versions.get(5) == "conversations"
        assert await run_migrations(pool) == []

        repo = PostgresConversationRepository(pool)
        contract_checks: tuple[Callable[..., Any], ...] = (
            assert_ensure_thread_defaults_and_v1_pinning,
            assert_get_thread_returns_deep_copy,
            assert_set_mode_transition_matrix,
            assert_set_mode_forbids_regression_to_assistance_requested,
            assert_set_mode_expected_modes_guard,
            assert_append_message_seq_idempotency_and_limit,
            assert_append_message_validates_inputs_without_orphan_thread,
            assert_concurrent_append_message_unique_sequences,
            assert_concurrent_set_mode_race_safety,
            assert_bind_job_and_get_thread_by_job,
            assert_workspace_isolation_for_shared_ids,
        )
        for check in contract_checks:
            await check(repo, _ctx_factory)

        await pool.close()
        pool = None

        ctx = _ctx_factory()
        conv = f"conv-restart-{uuid.uuid4().hex[:8]}"
        job_id = str(uuid.uuid4())

        pool_1 = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=2))
        await pool_1.open()
        repo_1 = PostgresConversationRepository(pool_1)
        thread = await repo_1.ensure_thread(ctx, conv, agent_id="agent-restart")
        assert thread.mode is ConversationMode.ACTIVE
        updated, changed = await repo_1.set_mode(
            ctx, conv, ConversationMode.HUMAN_CONTROL, actor="omar_farouk"
        )
        assert changed is True
        assert updated.mode is ConversationMode.HUMAN_CONTROL
        first = await repo_1.append_message(
            ctx,
            conv,
            role=MessageRole.USER,
            content="Customer note during takeover",
            message_id="m-restart-user",
            sender_id="cus_restart",
            sender_name="Layla",
            job_id=job_id,
            channel="widget",
            locale="en",
        )
        second = await repo_1.append_message(
            ctx,
            conv,
            role=MessageRole.ASSISTANT,
            content="Human reply before restart",
            message_id="m-restart-assistant",
            job_id=job_id,
        )
        assert first.seq == 1
        assert second.seq == 2
        await pool_1.close()
        pool_1 = None

        pool_2 = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=2))
        await pool_2.open()
        repo_2 = PostgresConversationRepository(pool_2)

        reloaded = await repo_2.get_thread(ctx, conv)
        assert reloaded is not None
        assert reloaded.mode is ConversationMode.HUMAN_CONTROL
        assert reloaded.mode_updated_by == "omar_farouk"
        assert reloaded.active_sub_agent_id == "customer_support"
        assert reloaded.updated_at >= reloaded.created_at
        assert reloaded.message_count == 2

        messages = await repo_2.list_messages(ctx, conv)
        assert [message.seq for message in messages] == [1, 2]
        assert [message.role for message in messages] == [
            MessageRole.USER,
            MessageRole.ASSISTANT,
        ]
        assert [message.content for message in messages] == [
            "Customer note during takeover",
            "Human reply before restart",
        ]

        bound = await repo_2.get_thread_by_job(ctx, job_id)
        assert bound is not None
        assert bound.conversation_id == conv
        assert bound.mode is ConversationMode.HUMAN_CONTROL
    finally:
        for open_pool in (pool, pool_1, pool_2):
            if open_pool is not None and open_pool.is_open:
                await open_pool.close()
        await _cleanup_workspaces(dsn, created_workspaces)


@pytest.mark.asyncio
async def test_live_deepseek_takeover_silence_restart_and_context_preserving_resume() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)
    _require_live_llm_settings_env()

    ws = f"ws-live-conv-{uuid.uuid4().hex[:8]}"
    conv = f"conv-live-conv-{uuid.uuid4().hex[:8]}"
    agent_id = f"agent-live-conv-{uuid.uuid4().hex[:8]}"
    ctx = WorkspaceContext(workspace_id=ws)
    retriever = _conversation_retriever((ws, agent_id))

    turn_1 = "Where is my order #1042?"
    turn_2 = "My backup delivery address is 12 Palm Street. Please keep it on file."
    turn_3 = "Please look up order #1042 again right now."
    turn_4 = "Please ask the courier to call me when they arrive."
    turn_5 = "What backup delivery address did I share with you earlier?"

    container_1: Container | None = None
    container_2: Container | None = None
    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = _build_live_settings(dsn, backend_url)
            container_1 = init_container(settings, retriever=retriever)
            await startup_container(container_1)
            assert isinstance(container_1.checkpointer, AsyncPostgresSaver)
            assert isinstance(container_1.jobs, PostgresJobRepository)
            assert container_1.conversation_repository is not None
            assert container_1.conversation_manager is not None

            app_1 = _build_test_app(container_1)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_1),
                base_url="http://testserver",
            ) as client_1:
                job_1, events_1, webhooks_1 = await _post_turn(
                    client_1,
                    container_1,
                    mock_app,
                    workspace_id=ws,
                    conversation_id=conv,
                    agent_id=agent_id,
                    content=turn_1,
                    tools=[{"tool_id": "lookup_order", "requires_approval": False}],
                )
                _assert_job_completed_webhooks(
                    webhooks_1, workspace_id=ws, job_id=job_1
                )
                finals_1 = [
                    event
                    for event in events_1
                    if event.type is EventType.MESSAGE_FINAL and event.job_id == job_1
                ]
                assert finals_1
                final_text_1 = finals_1[-1].data["text"]
                assert isinstance(final_text_1, str) and final_text_1.strip()

                calls = mock_app.state.mock_backend.tool_calls
                assert any(
                    call["workspace_id"] == ws
                    and call["conversationId"] == conv
                    and call["toolId"] == "lookup_order"
                    for call in calls
                )

                row_1 = await _fetch_thread_row(dsn, ws, conv)
                assert row_1 is not None
                assert row_1["mode"] == "active"
                assert row_1["active_sub_agent_id"] == "customer_support"
                assert row_1["message_count"] == 2
                assert row_1["updated_at"] >= row_1["created_at"]
                thread_1 = await container_1.conversation_manager.get_thread(ctx, conv)
                assert thread_1 is not None
                assert thread_1.mode is ConversationMode.ACTIVE
                assert thread_1.active_sub_agent_id == "customer_support"
                assert thread_1.last_job_id == job_1
                messages = await container_1.conversation_manager.list_messages(ctx, conv)
                assert [message.role for message in messages] == [
                    MessageRole.USER,
                    MessageRole.ASSISTANT,
                ]
                assert [message.seq for message in messages] == [1, 2]
                assert messages[0].content == turn_1
                assert messages[1].content == final_text_1
                bound_1 = await container_1.conversation_manager.get_thread_for_job(
                    ctx, job_1
                )
                assert bound_1 is not None
                assert bound_1.conversation_id == conv

                checkpoint = await _checkpoint_messages(container_1, ws, conv)
                assert [m.content for m in checkpoint if isinstance(m, HumanMessage)] == [
                    turn_1
                ]
                assert len([m for m in checkpoint if isinstance(m, AIMessage)]) == 1

                await container_1.conversation_manager.set_mode(
                    ctx, conv, ConversationMode.HUMAN_CONTROL, actor="omar_farouk"
                )
                row = await _fetch_thread_row(dsn, ws, conv)
                assert row is not None
                assert row["mode"] == "human_control"
                assert row["mode_updated_by"] == "omar_farouk"

                tool_calls_before_silence = len(mock_app.state.mock_backend.tool_calls)
                retriever_calls_before_silence = len(retriever.calls)

                job_2, events_2, webhooks_2 = await _post_turn(
                    client_1,
                    container_1,
                    mock_app,
                    workspace_id=ws,
                    conversation_id=conv,
                    agent_id=agent_id,
                    content=turn_2,
                    tools=[],
                )
                _assert_job_completed_webhooks(
                    webhooks_2, workspace_id=ws, job_id=job_2
                )
                _assert_silent_turn_events(events_2, job_2)
                assert len(mock_app.state.mock_backend.tool_calls) == tool_calls_before_silence
                assert len(retriever.calls) == retriever_calls_before_silence
                row_2 = await _fetch_thread_row(dsn, ws, conv)
                assert row_2 is not None
                assert row_2["mode"] == "human_control"
                assert row_2["message_count"] == 3
                messages = await container_1.conversation_manager.list_messages(ctx, conv)
                assert [message.seq for message in messages] == [1, 2, 3]
                assert [message.role for message in messages] == [
                    MessageRole.USER,
                    MessageRole.ASSISTANT,
                    MessageRole.USER,
                ]
                assert messages[2].content == turn_2
                assert messages[2].job_id == job_2
                checkpoint = await _checkpoint_messages(container_1, ws, conv)
                assert [m.content for m in checkpoint if isinstance(m, HumanMessage)] == [
                    turn_1,
                    turn_2,
                ]
                assert len([m for m in checkpoint if isinstance(m, AIMessage)]) == 1

                job_3, events_3, webhooks_3 = await _post_turn(
                    client_1,
                    container_1,
                    mock_app,
                    workspace_id=ws,
                    conversation_id=conv,
                    agent_id=agent_id,
                    content=turn_3,
                    tools=[{"tool_id": "lookup_order", "requires_approval": False}],
                )
                _assert_job_completed_webhooks(
                    webhooks_3, workspace_id=ws, job_id=job_3
                )
                _assert_silent_turn_events(events_3, job_3)
                assert len(mock_app.state.mock_backend.tool_calls) == tool_calls_before_silence
                assert len(retriever.calls) == retriever_calls_before_silence
                row_3 = await _fetch_thread_row(dsn, ws, conv)
                assert row_3 is not None
                assert row_3["mode"] == "human_control"
                assert row_3["message_count"] == 4
                messages = await container_1.conversation_manager.list_messages(ctx, conv)
                assert [message.seq for message in messages] == [1, 2, 3, 4]
                assert [message.role for message in messages] == [
                    MessageRole.USER,
                    MessageRole.ASSISTANT,
                    MessageRole.USER,
                    MessageRole.USER,
                ]
                assert messages[3].content == turn_3
                assert messages[3].job_id == job_3
                checkpoint = await _checkpoint_messages(container_1, ws, conv)
                assert [m.content for m in checkpoint if isinstance(m, HumanMessage)] == [
                    turn_1,
                    turn_2,
                    turn_3,
                ]
                assert len([m for m in checkpoint if isinstance(m, AIMessage)]) == 1

            await _shutdown_container(container_1)
            container_1 = None

            container_2 = init_container(settings, retriever=retriever)
            await startup_container(container_2)
            assert isinstance(container_2.checkpointer, AsyncPostgresSaver)
            assert container_2.conversation_manager is not None
            thread_restart = await container_2.conversation_manager.get_thread(ctx, conv)
            assert thread_restart is not None
            assert thread_restart.mode is ConversationMode.HUMAN_CONTROL
            assert thread_restart.mode_updated_by == "omar_farouk"
            assert thread_restart.active_sub_agent_id == "customer_support"
            assert thread_restart.message_count == 4
            row_restart = await _fetch_thread_row(dsn, ws, conv)
            assert row_restart is not None
            assert row_restart["mode"] == "human_control"
            assert row_restart["active_sub_agent_id"] == "customer_support"
            assert row_restart["message_count"] == 4
            messages = await container_2.conversation_manager.list_messages(ctx, conv)
            assert [message.seq for message in messages] == [1, 2, 3, 4]
            checkpoint = await _checkpoint_messages(container_2, ws, conv)
            assert [m.content for m in checkpoint if isinstance(m, HumanMessage)] == [
                turn_1,
                turn_2,
                turn_3,
            ]
            assert len([m for m in checkpoint if isinstance(m, AIMessage)]) == 1

            app_2 = _build_test_app(container_2)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_2),
                base_url="http://testserver",
            ) as client_2:
                job_4, events_4, webhooks_4 = await _post_turn(
                    client_2,
                    container_2,
                    mock_app,
                    workspace_id=ws,
                    conversation_id=conv,
                    agent_id=agent_id,
                    content=turn_4,
                    tools=[],
                )
                _assert_job_completed_webhooks(
                    webhooks_4, workspace_id=ws, job_id=job_4
                )
                _assert_silent_turn_events(events_4, job_4)
                assert len(mock_app.state.mock_backend.tool_calls) == tool_calls_before_silence
                assert len(retriever.calls) == retriever_calls_before_silence
                row_4 = await _fetch_thread_row(dsn, ws, conv)
                assert row_4 is not None
                assert row_4["mode"] == "human_control"
                assert row_4["message_count"] == 5
                messages = await container_2.conversation_manager.list_messages(ctx, conv)
                assert [message.seq for message in messages] == [1, 2, 3, 4, 5]
                assert [message.role for message in messages] == [
                    MessageRole.USER,
                    MessageRole.ASSISTANT,
                    MessageRole.USER,
                    MessageRole.USER,
                    MessageRole.USER,
                ]
                assert messages[4].content == turn_4
                assert messages[4].job_id == job_4
                checkpoint = await _checkpoint_messages(container_2, ws, conv)
                assert [m.content for m in checkpoint if isinstance(m, HumanMessage)] == [
                    turn_1,
                    turn_2,
                    turn_3,
                    turn_4,
                ]
                assert len([m for m in checkpoint if isinstance(m, AIMessage)]) == 1

                await container_2.conversation_manager.set_mode(
                    ctx, conv, ConversationMode.ACTIVE, actor="omar_farouk"
                )
                row_active = await _fetch_thread_row(dsn, ws, conv)
                assert row_active is not None
                assert row_active["mode"] == "active"
                assert row_active["mode_updated_by"] == "omar_farouk"

                job_5, events_5, webhooks_5 = await _post_turn(
                    client_2,
                    container_2,
                    mock_app,
                    workspace_id=ws,
                    conversation_id=conv,
                    agent_id=agent_id,
                    content=turn_5,
                    tools=[],
                    role=(
                        "You are a customer support assistant for Dar Nour. "
                        "Use the customer details shared earlier in this conversation "
                        "to answer follow-up questions."
                    ),
                    response_format=(
                        "Return one JSON object with confidence 0.95, citations [1], "
                        "and a concise answer that repeats the exact details the "
                        "customer shared earlier in this conversation."
                    ),
                )
                _assert_job_completed_webhooks(
                    webhooks_5, workspace_id=ws, job_id=job_5
                )
                assert len(mock_app.state.mock_backend.tool_calls) == tool_calls_before_silence
                finals_5 = [
                    event
                    for event in events_5
                    if event.type is EventType.MESSAGE_FINAL and event.job_id == job_5
                ]
                assert finals_5
                final_text_5 = finals_5[-1].data["text"]
                assert isinstance(final_text_5, str)
                assert "palm street" in final_text_5.lower()
                assert len(retriever.calls) > retriever_calls_before_silence

                row_5 = await _fetch_thread_row(dsn, ws, conv)
                assert row_5 is not None
                assert row_5["mode"] == "active"
                assert row_5["active_sub_agent_id"] == "customer_support"
                assert row_5["message_count"] == 7
                messages = await container_2.conversation_manager.list_messages(ctx, conv)
                assert [message.seq for message in messages] == [1, 2, 3, 4, 5, 6, 7]
                assert [message.role for message in messages] == [
                    MessageRole.USER,
                    MessageRole.ASSISTANT,
                    MessageRole.USER,
                    MessageRole.USER,
                    MessageRole.USER,
                    MessageRole.USER,
                    MessageRole.ASSISTANT,
                ]
                assert messages[5].content == turn_5
                assert messages[6].content == final_text_5
                checkpoint = await _checkpoint_messages(container_2, ws, conv)
                assert [m.content for m in checkpoint if isinstance(m, HumanMessage)] == [
                    turn_1,
                    turn_2,
                    turn_3,
                    turn_4,
                    turn_5,
                ]
                assert len([m for m in checkpoint if isinstance(m, AIMessage)]) == 2
    finally:
        await _shutdown_container(container_1)
        await _shutdown_container(container_2)
        await _cleanup_workspaces(dsn, [ws])


@pytest.mark.asyncio
async def test_live_handoff_assistance_requested_takeover_race_closed_and_isolation() -> (
    None
):
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)
    _require_live_llm_settings_env()

    ws_1 = f"ws-live-conv-handoff-{uuid.uuid4().hex[:8]}"
    ws_2 = f"ws-live-conv-isolation-{uuid.uuid4().hex[:8]}"
    conv = f"conv-live-handoff-{uuid.uuid4().hex[:8]}"
    agent_id = f"agent-live-handoff-{uuid.uuid4().hex[:8]}"
    ctx_1 = WorkspaceContext(workspace_id=ws_1)
    ctx_2 = WorkspaceContext(workspace_id=ws_2)
    retriever = _conversation_retriever((ws_1, agent_id), (ws_2, agent_id))

    container: Container | None = None
    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = _build_live_settings(dsn, backend_url)
            container = init_container(settings, retriever=retriever)
            await startup_container(container)
            assert isinstance(container.checkpointer, AsyncPostgresSaver)
            assert container.conversation_manager is not None

            app = _build_test_app(container)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                ws_1_job_ids: list[str] = []

                job_1, events_1, webhooks_1 = await _post_turn(
                    client,
                    container,
                    mock_app,
                    workspace_id=ws_1,
                    conversation_id=conv,
                    agent_id=agent_id,
                    content="I want to speak to a human",
                    tools=[],
                )
                ws_1_job_ids.append(job_1)
                _assert_job_completed_webhooks(
                    webhooks_1, workspace_id=ws_1, job_id=job_1
                )
                handoff_events = [
                    event
                    for event in events_1
                    if event.type is EventType.HANDOFF_REQUESTED
                    and event.job_id == job_1
                ]
                assert len(handoff_events) == 1
                assert handoff_events[0].data["reason"] == "assistance_requested"
                assert any(
                    event.type is EventType.MESSAGE_FINAL and event.job_id == job_1
                    for event in events_1
                )
                row_1 = await _fetch_thread_row(dsn, ws_1, conv)
                assert row_1 is not None
                assert row_1["mode"] == "assistance_requested"
                assert row_1["mode_updated_by"] == "system"
                assert row_1["active_sub_agent_id"] == "customer_support"
                thread_1 = await container.conversation_manager.get_thread(ctx_1, conv)
                assert thread_1 is not None
                assert thread_1.mode is ConversationMode.ASSISTANCE_REQUESTED
                assert thread_1.mode_updated_by == "system"
                messages = await container.conversation_manager.list_messages(ctx_1, conv)
                assert [message.seq for message in messages] == [1, 2]
                assert [message.role for message in messages] == [
                    MessageRole.USER,
                    MessageRole.ASSISTANT,
                ]
                bound_1 = await container.conversation_manager.get_thread_for_job(
                    ctx_1, job_1
                )
                assert bound_1 is not None
                assert bound_1.conversation_id == conv

                await container.conversation_manager.set_mode(
                    ctx_1, conv, ConversationMode.HUMAN_CONTROL, actor="omar_farouk"
                )
                takeover_row = await _fetch_thread_row(dsn, ws_1, conv)
                assert takeover_row is not None
                assert takeover_row["mode"] == "human_control"
                assert takeover_row["mode_updated_by"] == "omar_farouk"

                race_thread, race_changed = await container.conversation_manager.request_assistance(
                    ctx_1, conv, actor="system"
                )
                assert race_changed is False
                assert race_thread.mode is ConversationMode.HUMAN_CONTROL
                race_row = await _fetch_thread_row(dsn, ws_1, conv)
                assert race_row is not None
                assert race_row["mode"] == "human_control"
                assert race_row["mode_updated_by"] == "omar_farouk"

                await container.conversation_manager.set_mode(
                    ctx_1, conv, ConversationMode.CLOSED, actor="omar_farouk"
                )
                closed_row = await _fetch_thread_row(dsn, ws_1, conv)
                assert closed_row is not None
                assert closed_row["mode"] == "closed"
                checkpoint_before_closed = await _checkpoint_messages(container, ws_1, conv)
                ai_before_closed = len(
                    [m for m in checkpoint_before_closed if isinstance(m, AIMessage)]
                )
                assert ai_before_closed == 1

                job_closed, events_closed, webhooks_closed = await _post_turn(
                    client,
                    container,
                    mock_app,
                    workspace_id=ws_1,
                    conversation_id=conv,
                    agent_id=agent_id,
                    content="Are you still open? I need help with my order #1042.",
                    tools=[],
                )
                ws_1_job_ids.append(job_closed)
                _assert_job_completed_webhooks(
                    webhooks_closed, workspace_id=ws_1, job_id=job_closed
                )
                closed_finals = [
                    event
                    for event in events_closed
                    if event.type is EventType.MESSAGE_FINAL
                    and event.job_id == job_closed
                ]
                assert closed_finals == []
                _assert_silent_turn_events(events_closed, job_closed)
                closed_after = await _fetch_thread_row(dsn, ws_1, conv)
                assert closed_after is not None
                assert closed_after["mode"] == "closed"
                assert closed_after["message_count"] == 3
                messages = await container.conversation_manager.list_messages(ctx_1, conv)
                assert [message.seq for message in messages] == [1, 2, 3]
                assert [message.role for message in messages] == [
                    MessageRole.USER,
                    MessageRole.ASSISTANT,
                    MessageRole.USER,
                ]
                checkpoint_after_closed = await _checkpoint_messages(container, ws_1, conv)
                assert len(
                    [m for m in checkpoint_after_closed if isinstance(m, AIMessage)]
                ) == ai_before_closed
                assert any(
                    isinstance(m, HumanMessage)
                    and m.content
                    == "Are you still open? I need help with my order #1042."
                    for m in checkpoint_after_closed
                )

                await container.conversation_manager.set_mode(
                    ctx_1, conv, ConversationMode.ACTIVE, actor="omar_farouk"
                )
                active_row = await _fetch_thread_row(dsn, ws_1, conv)
                assert active_row is not None
                assert active_row["mode"] == "active"

                job_reopen, events_reopen, webhooks_reopen = await _post_turn(
                    client,
                    container,
                    mock_app,
                    workspace_id=ws_1,
                    conversation_id=conv,
                    agent_id=agent_id,
                    content="Hello",
                    tools=[],
                )
                ws_1_job_ids.append(job_reopen)
                _assert_job_completed_webhooks(
                    webhooks_reopen, workspace_id=ws_1, job_id=job_reopen
                )
                reopen_finals = [
                    event
                    for event in events_reopen
                    if event.type is EventType.MESSAGE_FINAL
                    and event.job_id == job_reopen
                ]
                assert reopen_finals
                reopen_text = reopen_finals[-1].data["text"]
                assert isinstance(reopen_text, str) and reopen_text.strip()
                messages = await container.conversation_manager.list_messages(ctx_1, conv)
                assert [message.seq for message in messages] == [1, 2, 3, 4, 5]
                assert [message.role for message in messages] == [
                    MessageRole.USER,
                    MessageRole.ASSISTANT,
                    MessageRole.USER,
                    MessageRole.USER,
                    MessageRole.ASSISTANT,
                ]
                assert messages[3].content == "Hello"
                assert messages[4].content == reopen_text
                checkpoint_after_reopen = await _checkpoint_messages(container, ws_1, conv)
                assert len(
                    [m for m in checkpoint_after_reopen if isinstance(m, AIMessage)]
                ) == ai_before_closed + 1

                assert await container.conversation_manager.get_thread(ctx_2, conv) is None
                assert await container.conversation_manager.list_messages(ctx_2, conv) == []
                for job_id in ws_1_job_ids:
                    assert (
                        await container.conversation_manager.get_thread_for_job(
                            ctx_2, job_id
                        )
                        is None
                    )

                await container.conversation_manager.set_mode(
                    ctx_1, conv, ConversationMode.HUMAN_CONTROL, actor="omar_farouk"
                )
                human_row = await _fetch_thread_row(dsn, ws_1, conv)
                assert human_row is not None
                assert human_row["mode"] == "human_control"

                ws_2_content = "Hello from workspace two"
                job_ws2, events_ws2, webhooks_ws2 = await _post_turn(
                    client,
                    container,
                    mock_app,
                    workspace_id=ws_2,
                    conversation_id=conv,
                    agent_id=agent_id,
                    content=ws_2_content,
                    tools=[],
                )
                _assert_job_completed_webhooks(
                    webhooks_ws2, workspace_id=ws_2, job_id=job_ws2
                )
                ws2_finals = [
                    event
                    for event in events_ws2
                    if event.type is EventType.MESSAGE_FINAL and event.job_id == job_ws2
                ]
                assert ws2_finals
                ws2_text = ws2_finals[-1].data["text"]
                assert isinstance(ws2_text, str) and ws2_text.strip()
                ws_2_row = await _fetch_thread_row(dsn, ws_2, conv)
                assert ws_2_row is not None
                assert ws_2_row["mode"] == "active"
                assert ws_2_row["active_sub_agent_id"] == "customer_support"
                assert ws_2_row["message_count"] == 2
                ws_2_thread = await container.conversation_manager.get_thread(ctx_2, conv)
                assert ws_2_thread is not None
                assert ws_2_thread.mode is ConversationMode.ACTIVE
                assert ws_2_thread.workspace_id == ws_2
                ws_2_messages = await container.conversation_manager.list_messages(
                    ctx_2, conv
                )
                assert [message.seq for message in ws_2_messages] == [1, 2]
                assert [message.role for message in ws_2_messages] == [
                    MessageRole.USER,
                    MessageRole.ASSISTANT,
                ]
                assert [message.content for message in ws_2_messages] == [
                    ws_2_content,
                    ws2_text,
                ]
                assert all(message.workspace_id == ws_2 for message in ws_2_messages)
                assert all(message.content != "Hello" for message in ws_2_messages)
                ws_2_binding = await container.conversation_manager.get_thread_for_job(
                    ctx_2, job_ws2
                )
                assert ws_2_binding is not None
                assert ws_2_binding.conversation_id == conv
                assert (
                    await container.conversation_manager.get_thread_for_job(ctx_1, job_ws2)
                    is None
                )
                for job_id in ws_1_job_ids:
                    assert (
                        await container.conversation_manager.get_thread_for_job(
                            ctx_2, job_id
                        )
                        is None
                    )

                ws_1_thread_final = await container.conversation_manager.get_thread(ctx_1, conv)
                assert ws_1_thread_final is not None
                assert ws_1_thread_final.mode is ConversationMode.HUMAN_CONTROL
                assert ws_1_thread_final.message_count == 5
                ws_1_messages = await container.conversation_manager.list_messages(ctx_1, conv)
                assert [message.seq for message in ws_1_messages] == [1, 2, 3, 4, 5]
                assert all(message.workspace_id == ws_1 for message in ws_1_messages)
                assert all(message.content != ws_2_content for message in ws_1_messages)
    finally:
        await _shutdown_container(container)
        await _cleanup_workspaces(dsn, [ws_1, ws_2])

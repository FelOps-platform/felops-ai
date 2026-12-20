"""Live Postgres, FastAPI, MockBackend, and DeepSeek E2E tests for Task 4.3."""

from __future__ import annotations

import asyncio
import os
import re
import socket
import uuid
from collections.abc import AsyncIterator, Sequence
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

from felops.adapters.connector import BackendWebhookSender
from felops.adapters.postgres import (
    PostgresConfig,
    PostgresConversationRepository,
    PostgresJobRepository,
    PostgresPool,
    redact_dsn,
)
from felops.api.routes.approvals import router as approvals_router
from felops.api.routes.conversations import router as conversations_router
from felops.api.routes.events import router as events_router
from felops.api.routes.jobs import router as jobs_router
from felops.api.routes.messages import router as messages_router
from felops.app.container import Container, init_container, startup_container
from felops.app.settings import Settings
from felops.domain.conversation import ConversationMode
from felops.domain.events import EventEnvelope, EventType
from felops.domain.job import JobStatus
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import make_thread_config
from felops.services.event_bus import EventBus
from tests.fakes.retriever import FakeRetriever

ROOT = Path(__file__).resolve().parents[2]
_ENV_FILES = (ROOT / ".env",)
_DEFAULT_POSTGRES_DSN = "postgresql://felops:felops_dev@localhost:5432/felops"
_EXPORT_PREFIX = re.compile(r"^export\s+(.*)$")

_TEST_AI_TOKEN = "test-live-mode-endpoint-ai-identity-token"
_TEST_BACKEND_TOKEN = "test-live-mode-endpoint-backend-identity-token"

_ENV_LOADED = False
_POSTGRES_PROBE_CACHE: dict[str, str | None] = {}

pytestmark = pytest.mark.live

_DEFAULT_ROLE = (
    "You are a customer support assistant for Dar Nour. "
    "Use lookup_order to check order details and send_invoice to email invoices "
    "whenever the customer asks."
)
_APPROVAL_ROLE = (
    "You are a customer support assistant for Dar Nour. "
    "Use send_invoice to email invoices whenever the customer provides the required parameters."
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
                "created_at, updated_at "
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
    test_app = FastAPI(title="Felops AI Live Mode Endpoint Test")
    test_app.include_router(approvals_router)
    test_app.include_router(conversations_router)
    test_app.include_router(events_router)
    test_app.include_router(jobs_router)
    test_app.include_router(messages_router)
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


def _mode_url(workspace_id: str, conversation_id: str) -> str:
    return f"/workspaces/{workspace_id}/conversations/{conversation_id}/mode"


async def _post_mode(
    client: httpx.AsyncClient,
    workspace_id: str,
    conversation_id: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return await client.post(
        _mode_url(workspace_id, conversation_id),
        headers=_auth_headers() if headers is None else headers,
        json=payload,
    )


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
    timeout_seconds: float = 90.0,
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
    event_type: str,
    workspace_id: str,
    job_id: str,
    status: str | None = None,
    timeout_seconds: float = 10.0,
) -> list[dict[str, Any]]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    while loop.time() < deadline:
        events = mock_app.state.mock_backend.list_webhooks(event_type)
        matches = [
            event
            for event in events
            if str(event.get("workspace_id")) == workspace_id
            and str(event.get("job_id")) == job_id
            and (status is None or event.get("data", {}).get("status") == status)
        ]
        if matches:
            return matches
        await asyncio.sleep(0.05)
    raise AssertionError(
        f"{event_type} webhook (status={status}) for workspace={workspace_id} "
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
        self._task = asyncio.create_task(self._run(), name="live-mode-endpoint-events")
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
    timeout_seconds: float = 90.0,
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
            event_type="job.completed",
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
    forbidden = {
        EventType.MESSAGE_DELTA,
        EventType.MESSAGE_FINAL,
        EventType.HANDOFF_REQUESTED,
    }
    assert [event for event in job_events if event.type in forbidden] == []
    assert job_events == []


def _require_live_llm_settings_env() -> tuple[str, str, str]:
    _ensure_live_env_loaded()
    api_key = os.getenv("LLM__API_KEY", "").strip()
    if not _valid_api_key(api_key):
        pytest.skip("LLM__API_KEY is missing or is a placeholder")
    provider_name = os.getenv("LLM__PROVIDER", "groq").strip() or "groq"
    model = os.getenv("LLM__MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b"
    return provider_name, model, api_key


def _build_postgres_only_settings(dsn: str, backend_url: str) -> Settings:
    return Settings(
        _env_file=None,
        database={"url": dsn, "checkpointer_backend": "postgres"},
        embedding={"url": None},
        vector={"url": None},
        llm={"api_key": None},
        backend={"url": backend_url},
        auth={
            "ai_identity_token": _TEST_AI_TOKEN,
            "backend_identity_token": _TEST_BACKEND_TOKEN,
        },
    )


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


def _assert_invalid_transition_409(
    resp: httpx.Response, *, current_mode: str, requested_mode: str
) -> None:
    assert resp.status_code == 409, resp.text
    assert resp.json() == {
        "detail": {
            "code": "invalid_mode_transition",
            "current_mode": current_mode,
            "requested_mode": requested_mode,
        }
    }


@pytest.mark.asyncio
async def test_http_mode_matrix_concurrency_isolation_and_restart_live() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    suffix = uuid.uuid4().hex[:8]
    ws_a = f"ws-mode-a-{suffix}"
    ws_b = f"ws-mode-b-{suffix}"

    container_1: Container | None = None
    container_2: Container | None = None
    try:
        async with _run_mock_backend_server() as (_mock_app, backend_url):
            settings = _build_postgres_only_settings(dsn, backend_url)
            container_1 = init_container(settings)
            await startup_container(container_1)
            assert isinstance(container_1.checkpointer, AsyncPostgresSaver)
            assert isinstance(container_1.jobs, PostgresJobRepository)
            assert isinstance(
                container_1.conversation_repository, PostgresConversationRepository
            )
            assert isinstance(container_1.event_sender, BackendWebhookSender)

            app_1 = _build_test_app(container_1)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_1),
                base_url="http://testserver",
            ) as client_1:
                conv_matrix = f"conv-matrix-{suffix}"
                r1 = await _post_mode(
                    client_1, ws_a, conv_matrix, {"mode": "human_control"}
                )
                assert r1.status_code == 200, r1.text
                body_1 = r1.json()
                assert body_1["conversation_id"] == conv_matrix
                assert body_1["mode"] == "human_control"
                assert body_1["mode_updated_by"] is None
                assert body_1["mode_updated_at"] is not None
                row_1 = await _fetch_thread_row(dsn, ws_a, conv_matrix)
                assert row_1 is not None
                assert row_1["mode"] == "human_control"
                assert row_1["mode_updated_by"] is None
                assert row_1["mode_updated_at"] is not None
                assert row_1["active_sub_agent_id"] == "customer_support"
                assert row_1["audience"] == "external"

                r2 = await _post_mode(
                    client_1,
                    ws_a,
                    conv_matrix,
                    {"mode": "human_control", "actor": "omar_farouk"},
                )
                assert r2.status_code == 200, r2.text
                assert r2.json()["mode"] == "human_control"
                assert r2.json()["mode_updated_by"] == "omar_farouk"
                row_2 = await _fetch_thread_row(dsn, ws_a, conv_matrix)
                assert row_2 is not None
                assert row_2["mode"] == "human_control"
                assert row_2["mode_updated_by"] == "omar_farouk"

                r3 = await _post_mode(
                    client_1, ws_a, conv_matrix, {"mode": "closed", "actor": 42}
                )
                assert r3.status_code == 200, r3.text
                assert r3.json()["mode"] == "closed"
                assert r3.json()["mode_updated_by"] == "42"
                row_3 = await _fetch_thread_row(dsn, ws_a, conv_matrix)
                assert row_3 is not None
                assert row_3["mode"] == "closed"
                assert row_3["mode_updated_by"] == "42"

                r4 = await _post_mode(client_1, ws_a, conv_matrix, {"mode": "closed"})
                assert r4.status_code == 200, r4.text
                assert r4.json()["mode"] == "closed"
                assert r4.json()["mode_updated_by"] is None
                row_4 = await _fetch_thread_row(dsn, ws_a, conv_matrix)
                assert row_4 is not None
                assert row_4["mode"] == "closed"
                assert row_4["mode_updated_by"] is None

                conv_hc = f"conv-hc-{suffix}"
                assert (
                    await _post_mode(
                        client_1,
                        ws_a,
                        conv_hc,
                        {"mode": "human_control", "actor": "agent_hc"},
                    )
                ).status_code == 200
                hc_before = await _fetch_thread_row(dsn, ws_a, conv_hc)
                assert hc_before is not None

                hc_to_active = await _post_mode(
                    client_1, ws_a, conv_hc, {"mode": "active"}
                )
                _assert_invalid_transition_409(
                    hc_to_active,
                    current_mode="human_control",
                    requested_mode="active",
                )
                hc_after = await _fetch_thread_row(dsn, ws_a, conv_hc)
                assert hc_after == hc_before

                closed_before = await _fetch_thread_row(dsn, ws_a, conv_matrix)
                assert closed_before is not None
                closed_to_active = await _post_mode(
                    client_1, ws_a, conv_matrix, {"mode": "active"}
                )
                _assert_invalid_transition_409(
                    closed_to_active,
                    current_mode="closed",
                    requested_mode="active",
                )
                closed_to_hc = await _post_mode(
                    client_1, ws_a, conv_matrix, {"mode": "human_control"}
                )
                _assert_invalid_transition_409(
                    closed_to_hc,
                    current_mode="closed",
                    requested_mode="human_control",
                )
                closed_after = await _fetch_thread_row(dsn, ws_a, conv_matrix)
                assert closed_after == closed_before

                assert (
                    await _post_mode(
                        client_1, ws_a, conv_hc, {"mode": "assistance_requested"}
                    )
                ).status_code == 422
                assert (
                    await _post_mode(
                        client_1,
                        ws_a,
                        conv_hc,
                        {"mode": "human_control", "actor_id": "omar"},
                    )
                ).status_code == 422
                assert (
                    await _post_mode(
                        client_1,
                        ws_a,
                        conv_hc,
                        {"mode": "active"},
                        headers=_auth_headers("wrong-token"),
                    )
                ).status_code == 401
                assert (
                    await _post_mode(
                        client_1,
                        ws_a,
                        conv_hc,
                        {"mode": "active"},
                        headers={},
                    )
                ).status_code == 401
                colon_ws = await client_1.post(
                    "/workspaces/ws%3Abad/conversations/conv-bad/mode",
                    headers=_auth_headers(),
                    json={"mode": "active"},
                )
                assert colon_ws.status_code == 400, colon_ws.text

                conv_shared = f"conv-shared-{suffix}"
                assert (
                    await _post_mode(
                        client_1,
                        ws_a,
                        conv_shared,
                        {"mode": "human_control", "actor": "ops_a"},
                    )
                ).status_code == 200
                ws_b_active = await _post_mode(
                    client_1, ws_b, conv_shared, {"mode": "active"}
                )
                assert ws_b_active.status_code == 200, ws_b_active.text
                ws_b_row = await _fetch_thread_row(dsn, ws_b, conv_shared)
                assert ws_b_row is not None and ws_b_row["mode"] == "active"

                assert (
                    await _post_mode(client_1, ws_a, conv_shared, {"mode": "closed"})
                ).status_code == 200
                ws_b_still = await _fetch_thread_row(dsn, ws_b, conv_shared)
                assert ws_b_still is not None and ws_b_still["mode"] == "active"
                assert (
                    await _post_mode(
                        client_1, ws_b, conv_shared, {"mode": "human_control"}
                    )
                ).status_code == 200
                _assert_invalid_transition_409(
                    await _post_mode(client_1, ws_a, conv_shared, {"mode": "active"}),
                    current_mode="closed",
                    requested_mode="active",
                )
                _assert_invalid_transition_409(
                    await _post_mode(
                        client_1, ws_a, conv_shared, {"mode": "human_control"}
                    ),
                    current_mode="closed",
                    requested_mode="human_control",
                )

                for idx in range(5):
                    conv_race = f"conv-race-{idx}-{suffix}"
                    assert (
                        await _post_mode(
                            client_1, ws_a, conv_race, {"mode": "active"}
                        )
                    ).status_code == 200
                    hc_resp, active_resp = await asyncio.gather(
                        _post_mode(
                            client_1,
                            ws_a,
                            conv_race,
                            {"mode": "human_control", "actor": "ops_race"},
                        ),
                        _post_mode(
                            client_1,
                            ws_a,
                            conv_race,
                            {"mode": "active", "actor": "dismiss_race"},
                        ),
                    )
                    assert hc_resp.status_code == 200, hc_resp.text
                    assert active_resp.status_code in {200, 409}, active_resp.text
                    if active_resp.status_code == 409:
                        _assert_invalid_transition_409(
                            active_resp,
                            current_mode="human_control",
                            requested_mode="active",
                        )
                    race_row = await _fetch_thread_row(dsn, ws_a, conv_race)
                    assert race_row is not None
                    assert race_row["mode"] == "human_control"
                    assert race_row["mode_updated_by"] == "ops_race"

                conv_burst = f"conv-race-burst-{suffix}"
                assert (
                    await _post_mode(client_1, ws_a, conv_burst, {"mode": "active"})
                ).status_code == 200
                burst_responses = await asyncio.gather(
                    _post_mode(client_1, ws_a, conv_burst, {"mode": "human_control"}),
                    _post_mode(client_1, ws_a, conv_burst, {"mode": "closed"}),
                    _post_mode(client_1, ws_a, conv_burst, {"mode": "active"}),
                    _post_mode(client_1, ws_a, conv_burst, {"mode": "human_control"}),
                    _post_mode(client_1, ws_a, conv_burst, {"mode": "active"}),
                )
                for resp in burst_responses:
                    assert resp.status_code in {200, 409}, resp.text
                    if resp.status_code == 409:
                        assert resp.json()["detail"]["code"] == "invalid_mode_transition"
                assert burst_responses[1].status_code == 200, burst_responses[1].text
                burst_row = await _fetch_thread_row(dsn, ws_a, conv_burst)
                assert burst_row is not None and burst_row["mode"] == "closed"

                conv_restart = f"conv-restart-{suffix}"
                restart_set = await _post_mode(
                    client_1,
                    ws_a,
                    conv_restart,
                    {"mode": "human_control", "actor": "ops_restart"},
                )
                assert restart_set.status_code == 200, restart_set.text
                restart_row_before = await _fetch_thread_row(dsn, ws_a, conv_restart)
                assert restart_row_before is not None

            await _shutdown_container(container_1)
            container_1 = None

            container_2 = init_container(settings)
            await startup_container(container_2)
            assert isinstance(container_2.checkpointer, AsyncPostgresSaver)
            assert isinstance(container_2.jobs, PostgresJobRepository)
            assert isinstance(
                container_2.conversation_repository, PostgresConversationRepository
            )
            assert container_2.conversation_manager is not None

            reloaded = await container_2.conversation_manager.get_thread(
                WorkspaceContext(workspace_id=ws_a), conv_restart
            )
            assert reloaded is not None
            assert reloaded.mode is ConversationMode.HUMAN_CONTROL
            assert reloaded.mode_updated_by == "ops_restart"
            assert reloaded.mode_updated_at == restart_row_before["mode_updated_at"]

            restart_row_after = await _fetch_thread_row(dsn, ws_a, conv_restart)
            assert restart_row_after == restart_row_before

            app_2 = _build_test_app(container_2)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_2),
                base_url="http://testserver",
            ) as client_2:
                _assert_invalid_transition_409(
                    await _post_mode(client_2, ws_a, conv_restart, {"mode": "active"}),
                    current_mode="human_control",
                    requested_mode="active",
                )
                assert (
                    await _fetch_thread_row(dsn, ws_a, conv_restart)
                    == restart_row_before
                )
                _assert_invalid_transition_409(
                    await _post_mode(
                        client_2, ws_a, conv_matrix, {"mode": "human_control"}
                    ),
                    current_mode="closed",
                    requested_mode="human_control",
                )
                restart_close = await _post_mode(
                    client_2,
                    ws_a,
                    conv_restart,
                    {"mode": "closed", "actor": "ops_close"},
                )
                assert restart_close.status_code == 200, restart_close.text
                assert restart_close.json()["mode"] == "closed"
                assert restart_close.json()["mode_updated_by"] == "ops_close"
    finally:
        await _shutdown_container(container_1)
        await _shutdown_container(container_2)
        await _cleanup_workspaces(dsn, [ws_a, ws_b])


@pytest.mark.asyncio
async def test_live_deepseek_http_takeover_dismiss_preemptive_and_closed_e2e() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)
    _require_live_llm_settings_env()

    suffix = uuid.uuid4().hex[:8]
    ws = f"ws-live-mode-e2e-{suffix}"
    agent_id = f"agent-live-mode-{suffix}"
    conv_a = f"conv-a-{suffix}"
    conv_b = f"conv-b-{suffix}"
    conv_c = f"conv-c-{suffix}"
    retriever = _conversation_retriever((ws, agent_id))

    container: Container | None = None
    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = _build_live_settings(dsn, backend_url)
            container = init_container(settings, retriever=retriever)
            await startup_container(container)
            assert isinstance(container.checkpointer, AsyncPostgresSaver)
            assert isinstance(container.jobs, PostgresJobRepository)
            assert isinstance(
                container.conversation_repository, PostgresConversationRepository
            )
            assert isinstance(container.event_sender, BackendWebhookSender)

            app = _build_test_app(container)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                # Scenario A: active -> takeover -> silence -> 409 -> close -> 409.
                turn_a1 = "Where is my order #1042?"
                turn_a2 = "Please look up order #1042 again right now."
                turn_a3 = "Are you still there? Please check order #1042."
                order_tools = [{"tool_id": "lookup_order", "requires_approval": False}]

                job_a1, events_a1, webhooks_a1 = await _post_turn(
                    client,
                    container,
                    mock_app,
                    workspace_id=ws,
                    conversation_id=conv_a,
                    agent_id=agent_id,
                    content=turn_a1,
                    tools=order_tools,
                )
                _assert_job_completed_webhooks(
                    webhooks_a1, workspace_id=ws, job_id=job_a1
                )
                finals_a1 = [
                    event
                    for event in events_a1
                    if event.type is EventType.MESSAGE_FINAL and event.job_id == job_a1
                ]
                assert finals_a1
                assert (
                    isinstance(finals_a1[-1].data["text"], str)
                    and finals_a1[-1].data["text"].strip()
                )
                assert any(
                    call["workspace_id"] == ws
                    and call["conversationId"] == conv_a
                    and call["toolId"] == "lookup_order"
                    for call in mock_app.state.mock_backend.tool_calls
                )
                cp_a1 = await _checkpoint_messages(container, ws, conv_a)
                assert [m.content for m in cp_a1 if isinstance(m, HumanMessage)] == [
                    turn_a1
                ]
                assert len([m for m in cp_a1 if isinstance(m, AIMessage)]) == 1

                takeover_a = await _post_mode(
                    client,
                    ws,
                    conv_a,
                    {"mode": "human_control", "actor": "omar_farouk"},
                )
                assert takeover_a.status_code == 200, takeover_a.text
                assert takeover_a.json()["mode"] == "human_control"
                assert takeover_a.json()["mode_updated_by"] == "omar_farouk"
                row_a_hc = await _fetch_thread_row(dsn, ws, conv_a)
                assert row_a_hc is not None
                assert row_a_hc["mode"] == "human_control"
                assert row_a_hc["mode_updated_by"] == "omar_farouk"

                tool_calls_before = len(mock_app.state.mock_backend.tool_calls)
                retriever_calls_before = len(retriever.calls)

                job_a2, events_a2, webhooks_a2 = await _post_turn(
                    client,
                    container,
                    mock_app,
                    workspace_id=ws,
                    conversation_id=conv_a,
                    agent_id=agent_id,
                    content=turn_a2,
                    tools=order_tools,
                )
                _assert_job_completed_webhooks(
                    webhooks_a2, workspace_id=ws, job_id=job_a2
                )
                _assert_silent_turn_events(events_a2, job_a2)
                assert len(mock_app.state.mock_backend.tool_calls) == tool_calls_before
                assert len(retriever.calls) == retriever_calls_before
                cp_a2 = await _checkpoint_messages(container, ws, conv_a)
                assert [m.content for m in cp_a2 if isinstance(m, HumanMessage)] == [
                    turn_a1,
                    turn_a2,
                ]
                assert len([m for m in cp_a2 if isinstance(m, AIMessage)]) == 1

                _assert_invalid_transition_409(
                    await _post_mode(client, ws, conv_a, {"mode": "active"}),
                    current_mode="human_control",
                    requested_mode="active",
                )

                close_a = await _post_mode(client, ws, conv_a, {"mode": "closed"})
                assert close_a.status_code == 200, close_a.text
                assert close_a.json()["mode"] == "closed"
                assert close_a.json()["mode_updated_by"] is None
                row_a_closed = await _fetch_thread_row(dsn, ws, conv_a)
                assert row_a_closed is not None
                assert row_a_closed["mode"] == "closed"
                assert row_a_closed["mode_updated_by"] is None

                job_a3, events_a3, webhooks_a3 = await _post_turn(
                    client,
                    container,
                    mock_app,
                    workspace_id=ws,
                    conversation_id=conv_a,
                    agent_id=agent_id,
                    content=turn_a3,
                    tools=order_tools,
                )
                _assert_job_completed_webhooks(
                    webhooks_a3, workspace_id=ws, job_id=job_a3
                )
                _assert_silent_turn_events(events_a3, job_a3)
                assert len(mock_app.state.mock_backend.tool_calls) == tool_calls_before
                assert len(retriever.calls) == retriever_calls_before
                cp_a3 = await _checkpoint_messages(container, ws, conv_a)
                assert [m.content for m in cp_a3 if isinstance(m, HumanMessage)] == [
                    turn_a1,
                    turn_a2,
                    turn_a3,
                ]
                assert len([m for m in cp_a3 if isinstance(m, AIMessage)]) == 1

                _assert_invalid_transition_409(
                    await _post_mode(client, ws, conv_a, {"mode": "active"}),
                    current_mode="closed",
                    requested_mode="active",
                )
                _assert_invalid_transition_409(
                    await _post_mode(client, ws, conv_a, {"mode": "human_control"}),
                    current_mode="closed",
                    requested_mode="human_control",
                )

                # Scenario B: assistance_requested -> HTTP dismiss -> active reply resumes.
                turn_b1 = "I want to speak to a human"
                turn_b2 = "Hello, how much is standard delivery?"
                job_b1, events_b1, webhooks_b1 = await _post_turn(
                    client,
                    container,
                    mock_app,
                    workspace_id=ws,
                    conversation_id=conv_b,
                    agent_id=agent_id,
                    content=turn_b1,
                    tools=[],
                )
                _assert_job_completed_webhooks(
                    webhooks_b1, workspace_id=ws, job_id=job_b1
                )
                handoffs_b1 = [
                    event
                    for event in events_b1
                    if event.type is EventType.HANDOFF_REQUESTED
                    and event.job_id == job_b1
                ]
                assert len(handoffs_b1) == 1
                assert handoffs_b1[0].data["reason"] == "assistance_requested"
                assert any(
                    event.type is EventType.MESSAGE_FINAL and event.job_id == job_b1
                    for event in events_b1
                )
                row_b1 = await _fetch_thread_row(dsn, ws, conv_b)
                assert row_b1 is not None
                assert row_b1["mode"] == "assistance_requested"
                assert row_b1["mode_updated_by"] == "system"

                dismiss_b = await _post_mode(client, ws, conv_b, {"mode": "active"})
                assert dismiss_b.status_code == 200, dismiss_b.text
                assert dismiss_b.json()["mode"] == "active"
                assert dismiss_b.json()["mode_updated_by"] is None
                row_b_dismissed = await _fetch_thread_row(dsn, ws, conv_b)
                assert row_b_dismissed is not None
                assert row_b_dismissed["mode"] == "active"
                assert row_b_dismissed["mode_updated_by"] is None

                job_b2, events_b2, webhooks_b2 = await _post_turn(
                    client,
                    container,
                    mock_app,
                    workspace_id=ws,
                    conversation_id=conv_b,
                    agent_id=agent_id,
                    content=turn_b2,
                    tools=[],
                )
                _assert_job_completed_webhooks(
                    webhooks_b2, workspace_id=ws, job_id=job_b2
                )
                finals_b2 = [
                    event
                    for event in events_b2
                    if event.type is EventType.MESSAGE_FINAL and event.job_id == job_b2
                ]
                assert finals_b2
                assert (
                    isinstance(finals_b2[-1].data["text"], str)
                    and finals_b2[-1].data["text"].strip()
                )
                cp_b2 = await _checkpoint_messages(container, ws, conv_b)
                assert [m.content for m in cp_b2 if isinstance(m, HumanMessage)] == [
                    turn_b1,
                    turn_b2,
                ]
                assert len([m for m in cp_b2 if isinstance(m, AIMessage)]) == 2

                # Scenario C: pre-emptive HTTP human_control before the first message.
                preemptive_c = await _post_mode(
                    client,
                    ws,
                    conv_c,
                    {"mode": "human_control", "actor": "ops_lead"},
                )
                assert preemptive_c.status_code == 200, preemptive_c.text
                assert preemptive_c.json()["mode"] == "human_control"
                assert preemptive_c.json()["mode_updated_by"] == "ops_lead"
                row_c = await _fetch_thread_row(dsn, ws, conv_c)
                assert row_c is not None
                assert row_c["active_sub_agent_id"] == "customer_support"
                assert row_c["audience"] == "external"
                assert row_c["mode"] == "human_control"
                assert row_c["mode_updated_by"] == "ops_lead"

                tool_calls_before_c = len(mock_app.state.mock_backend.tool_calls)
                retriever_calls_before_c = len(retriever.calls)
                turn_c1 = "Please check order #1042 for me."

                job_c1, events_c1, webhooks_c1 = await _post_turn(
                    client,
                    container,
                    mock_app,
                    workspace_id=ws,
                    conversation_id=conv_c,
                    agent_id=agent_id,
                    content=turn_c1,
                    tools=order_tools,
                )
                _assert_job_completed_webhooks(
                    webhooks_c1, workspace_id=ws, job_id=job_c1
                )
                _assert_silent_turn_events(events_c1, job_c1)
                assert len(mock_app.state.mock_backend.tool_calls) == tool_calls_before_c
                assert len(retriever.calls) == retriever_calls_before_c
                cp_c1 = await _checkpoint_messages(container, ws, conv_c)
                assert [m.content for m in cp_c1 if isinstance(m, HumanMessage)] == [
                    turn_c1
                ]
                assert [m for m in cp_c1 if isinstance(m, AIMessage)] == []
    finally:
        await _shutdown_container(container)
        await _cleanup_workspaces(dsn, [ws])


@pytest.mark.asyncio
async def test_live_deepseek_http_post_approval_takeover_suppression() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)
    _require_live_llm_settings_env()

    suffix = uuid.uuid4().hex[:8]
    ws = f"ws-live-mode-apr-{suffix}"
    conv = f"conv-mode-apr-{suffix}"
    agent_id = f"agent-mode-apr-{suffix}"
    ctx = WorkspaceContext(workspace_id=ws)
    retriever = _conversation_retriever((ws, agent_id))
    tools = [{"tool_id": "send_invoice", "requires_approval": True}]

    container: Container | None = None
    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = _build_live_settings(dsn, backend_url)
            container = init_container(settings, retriever=retriever)
            await startup_container(container)
            assert isinstance(container.checkpointer, AsyncPostgresSaver)
            assert container.jobs is not None
            assert isinstance(container.jobs, PostgresJobRepository)
            assert isinstance(
                container.conversation_repository, PostgresConversationRepository
            )
            assert isinstance(container.event_sender, BackendWebhookSender)

            app = _build_test_app(container)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                msg_resp = await client.post(
                    f"/workspaces/{ws}/conversations/{conv}/messages",
                    headers={
                        **_auth_headers(),
                        "Idempotency-Key": f"idem-apr-{uuid.uuid4().hex}",
                    },
                    json=_message_payload(
                        agent_id=agent_id,
                        content=(
                            "Please send invoice INV-2210 for 349 AED to "
                            "sara.ali@example.com for order #1042"
                        ),
                        tools=tools,
                        role=_APPROVAL_ROLE,
                    ),
                )
                assert msg_resp.status_code == 202, msg_resp.text
                paused_job_id = msg_resp.json()["job_id"]

                paused_status, _ = await _poll_job_status(
                    client,
                    ws,
                    paused_job_id,
                    targets={
                        JobStatus.WAITING_APPROVAL.value,
                        JobStatus.DONE.value,
                        JobStatus.FAILED.value,
                    },
                    headers=_auth_headers(),
                    timeout_seconds=90.0,
                )
                assert paused_status == JobStatus.WAITING_APPROVAL.value

                paused_job = await container.jobs.get(ctx, paused_job_id)
                assert paused_job is not None
                approval_id = paused_job.approval_id
                assert isinstance(approval_id, str) and approval_id.startswith("apr_")

                approval_webhooks = await _wait_for_webhook(
                    mock_app,
                    event_type="approval.required",
                    workspace_id=ws,
                    job_id=paused_job_id,
                )
                assert any(
                    hook.get("data", {}).get("approval_id") == approval_id
                    and hook.get("data", {}).get("action") == "send_invoice"
                    for hook in approval_webhooks
                )
                assert mock_app.state.mock_backend.tool_calls == []

                takeover = await _post_mode(
                    client,
                    ws,
                    conv,
                    {"mode": "human_control", "actor": "supervisor_1"},
                )
                assert takeover.status_code == 200, takeover.text
                assert takeover.json()["mode"] == "human_control"
                assert takeover.json()["mode_updated_by"] == "supervisor_1"
                takeover_row = await _fetch_thread_row(dsn, ws, conv)
                assert takeover_row is not None
                assert takeover_row["mode"] == "human_control"
                assert takeover_row["mode_updated_by"] == "supervisor_1"

                before_seq = _current_seq(container.event_bus, ws, conv)
                collector = _EventCollector(
                    container.event_bus,
                    ws,
                    conv,
                    after_seq=before_seq,
                )
                await collector.start()
                try:
                    decision_resp = await client.post(
                        f"/workspaces/{ws}/approvals/{approval_id}/decision",
                        headers=_auth_headers(),
                        json={
                            "decision": "approved",
                            "approver_id": "approver_1",
                            "note": "Approved after supervisor takeover",
                            "agent_config": _message_payload(
                                agent_id=agent_id,
                                content="config",
                                tools=tools,
                                role=_APPROVAL_ROLE,
                            )["agent_config"],
                        },
                    )
                    assert decision_resp.status_code == 202, decision_resp.text
                    resume_job_id = decision_resp.json()["job_id"]
                    assert resume_job_id != paused_job_id

                    resume_status, _ = await _poll_job_status(
                        client,
                        ws,
                        resume_job_id,
                        targets={JobStatus.DONE.value, JobStatus.FAILED.value},
                        headers=_auth_headers(),
                        timeout_seconds=90.0,
                    )
                    assert resume_status == JobStatus.DONE.value

                    resume_webhooks = await _wait_for_webhook(
                        mock_app,
                        event_type="job.completed",
                        workspace_id=ws,
                        job_id=resume_job_id,
                        status="done",
                    )
                    resume_events = await collector.stop()
                finally:
                    await collector.stop()

                _assert_job_completed_webhooks(
                    resume_webhooks, workspace_id=ws, job_id=resume_job_id
                )
                resume_job_events = [
                    event for event in resume_events if event.job_id == resume_job_id
                ]
                resolved = [
                    event
                    for event in resume_job_events
                    if event.type is EventType.APPROVAL_RESOLVED
                ]
                assert len(resolved) == 1
                assert resolved[0].data == {
                    "approval_id": approval_id,
                    "decision": "approved",
                    "approver_id": "approver_1",
                }
                assert len(mock_app.state.mock_backend.tool_calls) == 1
                assert (
                    mock_app.state.mock_backend.tool_calls[0]["toolId"]
                    == "send_invoice"
                )
                assert not any(
                    event.type
                    in {
                        EventType.MESSAGE_DELTA,
                        EventType.MESSAGE_FINAL,
                        EventType.HANDOFF_REQUESTED,
                    }
                    for event in resume_job_events
                )

                _assert_invalid_transition_409(
                    await _post_mode(client, ws, conv, {"mode": "active"}),
                    current_mode="human_control",
                    requested_mode="active",
                )
                after_row = await _fetch_thread_row(dsn, ws, conv)
                assert after_row is not None
                assert after_row["mode"] == "human_control"
                assert after_row["mode_updated_by"] == "supervisor_1"
    finally:
        await _shutdown_container(container)
        await _cleanup_workspaces(dsn, [ws])

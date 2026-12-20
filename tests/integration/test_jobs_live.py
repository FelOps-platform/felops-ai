"""Live Postgres, FastAPI, MockBackend, TEI/Qdrant, and DeepSeek tests for Task 3.5."""

from __future__ import annotations

import asyncio
import os
import re
import socket
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

import httpx
import psycopg
import pytest
import uvicorn
from fastapi import FastAPI
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from mocks.mock_backend.app import MockBackendConfig, create_app
from psycopg.rows import dict_row

from felops.adapters.postgres import (
    PostgresConfig,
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
from felops.domain.events import EventEnvelope, EventType
from felops.domain.job import ActiveJobExists, JobStatus, JobType
from felops.domain.workspace import WorkspaceContext
from felops.services.event_bus import EventBus
from felops.services.message_service import MessageService
from tests.fakes.job_contract import (
    assert_active_job_blocks_interactive_and_resume,
    assert_blank_idempotency_key_rejected,
    assert_concurrent_same_conversation_creates_one_job_and_one_active_error,
    assert_concurrent_same_idempotency_key_creates_single_job,
    assert_create_round_trips_request_and_metadata_with_immutability,
    assert_cross_workspace_transition_returns_false_and_leaves_job_unchanged,
    assert_duplicate_approval_id_raises_within_workspace_allowed_across_workspaces,
    assert_duplicate_idempotency_key_returns_stored_job_unchanged,
    assert_find_active_resume_by_approval_id_is_active_and_workspace_scoped,
    assert_find_by_approval_id_is_workspace_scoped_strips_and_finds_any_status,
    assert_get_is_workspace_scoped_and_unknown_or_non_uuid_returns_none,
    assert_ingest_job_round_trip_and_non_interference,
    assert_multiple_null_idempotency_keys_allowed,
    assert_same_idempotency_key_across_workspaces_creates_distinct_jobs,
    assert_second_waiting_approval_on_conversation_raises_active_job_exists,
    assert_valid_transitions_illegal_moves_and_finished_at_parity,
    assert_waiting_approval_blocks_interactive_allows_resume_and_unlocks_after_terminal,
)

ROOT = Path(__file__).resolve().parents[2]
_ENV_FILES = (ROOT / ".env",)
_DEFAULT_POSTGRES_DSN = "postgresql://felops:felops_dev@localhost:5432/felops"
_EXPORT_PREFIX = re.compile(r"^export\s+(.*)$")

_TEST_AI_TOKEN = "test-live-jobs-ai-identity-token"
_TEST_BACKEND_TOKEN = "test-live-jobs-backend-identity-token"

_ENV_LOADED = False
_POSTGRES_PROBE_CACHE: dict[str, str | None] = {}

pytestmark = pytest.mark.live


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
            for table in ("jobs", "idempotency_ledger"):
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


async def _fetch_job_row(dsn: str, workspace_id: str, job_id: str) -> dict[str, Any] | None:
    pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=1))
    try:
        await pool.open()
        async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT job_id, workspace_id, conversation_id, agent_id, job_type, status, "
                "idempotency_key, approval_id, request, error, created_at, updated_at, "
                "finished_at "
                "FROM jobs WHERE workspace_id = %s AND job_id = %s",
                (workspace_id, UUID(job_id)),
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
    test_app = FastAPI(title="Felops AI Live Jobs Test")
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
    role: str = (
        "You are a customer support assistant for Dar Nour. "
        "Use lookup_order to check order details and send_invoice to email invoices "
        "whenever the customer asks."
    ),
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
                "role": role,
                "language_constraints": "Reply clearly in the customer's language.",
                "response_format": (
                    "Always include exact order numbers, tracking numbers, statuses, "
                    "invoice numbers, and recipient emails returned by tools."
                ),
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
    embedding_url = os.getenv("EMBEDDING__URL", "").strip() or None
    vector_url = os.getenv("VECTOR__URL", "").strip() or None
    return Settings(
        _env_file=None,
        database={"url": dsn, "checkpointer_backend": "postgres"},
        embedding={"url": embedding_url},
        vector={"url": vector_url},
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


@pytest.mark.asyncio
async def test_postgres_job_repository_full_contract_and_restart_live() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    created_workspaces: list[str] = []

    def _ctx_factory() -> WorkspaceContext:
        ws = f"ws-live-jobs-{uuid.uuid4().hex[:12]}"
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
        assert applied_versions.get(1) == "baseline"
        assert applied_versions.get(2) == "jobs"
        assert await run_migrations(pool) == []

        repo = PostgresJobRepository(pool)
        contract_checks: list[
            Callable[[PostgresJobRepository, Callable[[], WorkspaceContext]], Any]
        ] = [
            assert_create_round_trips_request_and_metadata_with_immutability,
            assert_duplicate_idempotency_key_returns_stored_job_unchanged,
            assert_same_idempotency_key_across_workspaces_creates_distinct_jobs,
            assert_multiple_null_idempotency_keys_allowed,
            assert_blank_idempotency_key_rejected,
            assert_active_job_blocks_interactive_and_resume,
            assert_waiting_approval_blocks_interactive_allows_resume_and_unlocks_after_terminal,
            assert_second_waiting_approval_on_conversation_raises_active_job_exists,
            assert_ingest_job_round_trip_and_non_interference,
            assert_get_is_workspace_scoped_and_unknown_or_non_uuid_returns_none,
            assert_valid_transitions_illegal_moves_and_finished_at_parity,
            assert_cross_workspace_transition_returns_false_and_leaves_job_unchanged,
            assert_find_by_approval_id_is_workspace_scoped_strips_and_finds_any_status,
            assert_find_active_resume_by_approval_id_is_active_and_workspace_scoped,
            assert_duplicate_approval_id_raises_within_workspace_allowed_across_workspaces,
            assert_concurrent_same_idempotency_key_creates_single_job,
            assert_concurrent_same_conversation_creates_one_job_and_one_active_error,
        ]
        for check in contract_checks:
            await check(repo, _ctx_factory)

        await pool.close()
        pool = None

        # Cross-pool / simulated process restart persistence check.
        ctx = _ctx_factory()
        approval_id = f"apr_restart_{uuid.uuid4().hex[:12]}"

        pool_1 = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=2))
        await pool_1.open()
        repo_1 = PostgresJobRepository(pool_1)
        job_1, created_1 = await repo_1.create(
            ctx,
            job_type=JobType.INTERACTIVE,
            conversation_id="conv-restart-1",
            agent_id="agent-restart",
            request={"content": "Send invoice", "locale": "en"},
            idempotency_key="restart-key",
        )
        assert created_1 is True
        assert await repo_1.transition(ctx, job_1.job_id, JobStatus.RUNNING) is True
        assert (
            await repo_1.transition(
                ctx,
                job_1.job_id,
                JobStatus.WAITING_APPROVAL,
                approval_id=approval_id,
            )
            is True
        )
        await pool_1.close()
        pool_1 = None

        pool_2 = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=2))
        await pool_2.open()
        repo_2 = PostgresJobRepository(pool_2)

        reloaded = await repo_2.get(ctx, job_1.job_id)
        assert reloaded is not None
        assert reloaded.job_id == job_1.job_id
        assert reloaded.status is JobStatus.WAITING_APPROVAL
        assert reloaded.approval_id == approval_id
        assert reloaded.finished_at is None

        found_by_apr = await repo_2.find_by_approval_id(ctx, approval_id)
        assert found_by_apr is not None
        assert found_by_apr.job_id == job_1.job_id

        dup_job, dup_created = await repo_2.create(
            ctx,
            job_type=JobType.INTERACTIVE,
            conversation_id="conv-restart-1",
            agent_id="agent-restart",
            request={"content": "changed"},
            idempotency_key="restart-key",
        )
        assert dup_created is False
        assert dup_job.job_id == job_1.job_id

        with pytest.raises(ActiveJobExists) as exc_busy:
            await repo_2.create(
                ctx,
                job_type=JobType.INTERACTIVE,
                conversation_id="conv-restart-1",
                agent_id="agent-restart",
                request={"content": "new message"},
                idempotency_key="restart-key-2",
            )
        assert exc_busy.value.job_id == job_1.job_id

        assert await repo_2.transition(ctx, job_1.job_id, JobStatus.DONE) is True
        done_job = await repo_2.get(ctx, job_1.job_id)
        assert done_job is not None
        assert done_job.status is JobStatus.DONE
        assert done_job.finished_at is not None
    finally:
        for p in (pool, pool_1, pool_2):
            if p is not None and p.is_open:
                await p.close()
        await _cleanup_workspaces(dsn, created_workspaces)


@pytest.mark.asyncio
async def test_live_deepseek_interactive_turn_job_lifecycle_and_idempotency() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)
    _require_live_llm_settings_env()

    ws = f"ws-live-jobs-{uuid.uuid4().hex[:8]}"
    conv = f"conv-live-{uuid.uuid4().hex[:8]}"
    agent_id = f"agent-live-{uuid.uuid4().hex[:8]}"
    idem_key = f"idem-done-{uuid.uuid4().hex[:8]}"

    container: Container | None = None
    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = _build_live_settings(dsn, backend_url)
            container = init_container(settings)
            await startup_container(container)
            assert isinstance(container.checkpointer, AsyncPostgresSaver)
            assert isinstance(container.jobs, PostgresJobRepository)

            test_app = _build_test_app(container)
            payload = _message_payload(
                agent_id=agent_id,
                content="Where is my order #1042?",
                tools=[{"tool_id": "lookup_order", "requires_approval": False}],
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=test_app),
                base_url="http://testserver",
            ) as client:
                post_resp = await client.post(
                    f"/workspaces/{ws}/conversations/{conv}/messages",
                    headers={**_auth_headers(), "Idempotency-Key": idem_key},
                    json=payload,
                )
                assert post_resp.status_code == 202, post_resp.text
                job_id = post_resp.json()["job_id"]
                assert str(UUID(job_id)) == job_id

                final_status, _ = await _poll_job_status(
                    client,
                    ws,
                    job_id,
                    targets={JobStatus.DONE.value, JobStatus.FAILED.value},
                    headers=_auth_headers(),
                    timeout_seconds=60.0,
                )
                assert final_status == JobStatus.DONE.value

                dup_resp = await client.post(
                    f"/workspaces/{ws}/conversations/{conv}/messages",
                    headers={**_auth_headers(), "Idempotency-Key": idem_key},
                    json=payload,
                )
                assert dup_resp.status_code == 202, dup_resp.text
                assert dup_resp.json() == {"job_id": job_id}

            recorded_calls = mock_app.state.mock_backend.tool_calls
            assert any(
                call["toolId"] == "lookup_order" and call["workspace_id"] == ws
                for call in recorded_calls
            )

            row = await _fetch_job_row(dsn, ws, job_id)
            assert row is not None
            assert row["status"] == "done"
            assert row["finished_at"] is not None
            assert row["updated_at"] >= row["created_at"]
            assert row["error"] is None
            assert isinstance(row["request"], dict)
            assert "agent_config" in row["request"]
            assert row["request"].get("locale") == "en"
            assert row["request"].get("sender") == {"id": "cus_sara_1042", "name": "Sara Ali"}
    finally:
        await _shutdown_container(container)
        await _cleanup_workspaces(dsn, [ws])


@pytest.mark.asyncio
async def test_live_deepseek_approval_pause_zero_race_lock_and_restart_survival() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)
    _require_live_llm_settings_env()

    ws = f"ws-live-jobs-{uuid.uuid4().hex[:8]}"
    conv = f"conv-live-apr-{uuid.uuid4().hex[:8]}"
    agent_id = f"agent-live-apr-{uuid.uuid4().hex[:8]}"
    idem_1 = f"idem-apr-1-{uuid.uuid4().hex[:8]}"
    idem_2 = f"idem-apr-2-{uuid.uuid4().hex[:8]}"
    idem_3 = f"idem-apr-3-{uuid.uuid4().hex[:8]}"
    ctx = WorkspaceContext(workspace_id=ws)

    container_1: Container | None = None
    container_2: Container | None = None
    watch_task: asyncio.Task[None] | None = None
    try:
        async with _run_mock_backend_server() as (mock_app, backend_url):
            settings = _build_live_settings(dsn, backend_url)
            container_1 = init_container(settings)
            await startup_container(container_1)
            assert isinstance(container_1.checkpointer, AsyncPostgresSaver)
            assert isinstance(container_1.jobs, PostgresJobRepository)

            approval_queue: asyncio.Queue[EventEnvelope] = asyncio.Queue()

            async def _watch_approval() -> None:
                assert container_1 is not None
                async for env in container_1.event_bus.subscribe(
                    ws, conv, keepalive_seconds=0.1
                ):
                    if env is None:
                        continue
                    if env.type is EventType.APPROVAL_REQUIRED:
                        await approval_queue.put(env)
                        return

            watch_task = asyncio.create_task(_watch_approval())
            await asyncio.sleep(0)

            app_1 = _build_test_app(container_1)
            payload = _message_payload(
                agent_id=agent_id,
                content=(
                    "Please send invoice INV-2210 for 349 AED to "
                    "sara.ali@example.com for order #1042"
                ),
                tools=[{"tool_id": "send_invoice", "requires_approval": True}],
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_1),
                base_url="http://testserver",
            ) as client_1:
                post_resp = await client_1.post(
                    f"/workspaces/{ws}/conversations/{conv}/messages",
                    headers={**_auth_headers(), "Idempotency-Key": idem_1},
                    json=payload,
                )
                assert post_resp.status_code == 202, post_resp.text
                job_id = post_resp.json()["job_id"]
                assert str(UUID(job_id)) == job_id

                approval_env = await asyncio.wait_for(approval_queue.get(), timeout=60.0)
                sse_approval_id = str(approval_env.data["approval_id"])
                assert sse_approval_id.startswith("apr_")

                # B-1 zero-race invariant: Postgres & GET /jobs/{id} are ALREADY waiting_approval.
                immediate_get = await client_1.get(
                    f"/workspaces/{ws}/jobs/{job_id}",
                    headers=_auth_headers(),
                )
                assert immediate_get.status_code == 200
                assert immediate_get.json() == {"status": "waiting_approval"}

                immediate_job = await container_1.jobs.get(ctx, job_id)
                assert immediate_job is not None
                assert immediate_job.status is JobStatus.WAITING_APPROVAL
                assert immediate_job.approval_id == sse_approval_id

                by_approval = await container_1.jobs.find_by_approval_id(ctx, sse_approval_id)
                assert by_approval is not None
                assert by_approval.job_id == job_id
                assert by_approval.status is JobStatus.WAITING_APPROVAL

                if container_1.message_service._tasks:
                    await asyncio.gather(*list(container_1.message_service._tasks))
                assert mock_app.state.mock_backend.tool_calls == []

                # B-2 409 lock while paused.
                busy_resp = await client_1.post(
                    f"/workspaces/{ws}/conversations/{conv}/messages",
                    headers={**_auth_headers(), "Idempotency-Key": idem_2},
                    json=_message_payload(
                        agent_id=agent_id,
                        content="Following up while approval is pending",
                        tools=[{"tool_id": "send_invoice", "requires_approval": True}],
                    ),
                )
                assert busy_resp.status_code == 409, busy_resp.text
                assert busy_resp.json() == {"job_id": job_id}

            # Simulated process restart: shutdown must NOT cancel/overwrite paused job.
            await _shutdown_container(container_1)
            container_1 = None

            row_after_shutdown = await _fetch_job_row(dsn, ws, job_id)
            assert row_after_shutdown is not None
            assert row_after_shutdown["status"] == "waiting_approval"
            assert row_after_shutdown["approval_id"] == sse_approval_id
            assert row_after_shutdown["finished_at"] is None
            assert row_after_shutdown["error"] is None

            container_2 = init_container(settings)
            await startup_container(container_2)
            assert isinstance(container_2.jobs, PostgresJobRepository)
            app_2 = _build_test_app(container_2)

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_2),
                base_url="http://testserver",
            ) as client_2:
                get_after_restart = await client_2.get(
                    f"/workspaces/{ws}/jobs/{job_id}",
                    headers=_auth_headers(),
                )
                assert get_after_restart.status_code == 200
                assert get_after_restart.json() == {"status": "waiting_approval"}

                dup_after_restart = await client_2.post(
                    f"/workspaces/{ws}/conversations/{conv}/messages",
                    headers={**_auth_headers(), "Idempotency-Key": idem_1},
                    json=payload,
                )
                assert dup_after_restart.status_code == 202, dup_after_restart.text
                assert dup_after_restart.json() == {"job_id": job_id}

                busy_after_restart = await client_2.post(
                    f"/workspaces/{ws}/conversations/{conv}/messages",
                    headers={**_auth_headers(), "Idempotency-Key": idem_3},
                    json=_message_payload(
                        agent_id=agent_id,
                        content="Still waiting after restart",
                        tools=[{"tool_id": "send_invoice", "requires_approval": True}],
                    ),
                )
                assert busy_after_restart.status_code == 409, busy_after_restart.text
                assert busy_after_restart.json() == {"job_id": job_id}

            found_after_restart = await container_2.jobs.find_by_approval_id(ctx, sse_approval_id)
            assert found_after_restart is not None
            assert found_after_restart.job_id == job_id
            assert found_after_restart.status is JobStatus.WAITING_APPROVAL
    finally:
        if watch_task is not None and not watch_task.done():
            watch_task.cancel()
            await asyncio.gather(watch_task, return_exceptions=True)
        await _shutdown_container(container_1)
        await _shutdown_container(container_2)
        await _cleanup_workspaces(dsn, [ws])


class _FailingGraph:
    async def astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        raise RuntimeError("boom-secret-never-stored")
        if False:
            yield {}


@pytest.mark.asyncio
async def test_live_jobs_isolation_validation_auth_and_failed_transition() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)

    ws = f"ws-live-jobs-{uuid.uuid4().hex[:8]}"
    conv = f"conv-live-fail-{uuid.uuid4().hex[:8]}"
    idem_fail = f"idem-fail-{uuid.uuid4().hex[:8]}"

    pool: PostgresPool | None = None
    event_bus: EventBus | None = None
    svc: MessageService | None = None
    try:
        pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=3))
        await pool.open()
        await run_migrations(pool)

        repo = PostgresJobRepository(pool)
        event_bus = EventBus()
        svc = MessageService(_FailingGraph(), event_bus=event_bus, jobs=repo)  # type: ignore[arg-type]
        settings = Settings(
            _env_file=None,
            database={"url": dsn, "checkpointer_backend": "postgres"},
            embedding={"url": None},
            vector={"url": None},
            auth={"backend_identity_token": _TEST_BACKEND_TOKEN},
        )
        container = Container(
            settings=settings,
            checkpointer=None,  # type: ignore[arg-type]
            graph=None,  # type: ignore[arg-type]
            message_service=svc,
            event_bus=event_bus,
            postgres=pool,
            jobs=repo,
        )
        test_app = _build_test_app(container)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=test_app),
            base_url="http://testserver",
        ) as client:
            post_resp = await client.post(
                f"/workspaces/{ws}/conversations/{conv}/messages",
                headers={**_auth_headers(), "Idempotency-Key": idem_fail},
                json=_message_payload(
                    agent_id="agent-fail",
                    content="Trigger graph failure",
                    tools=[],
                ),
            )
            assert post_resp.status_code == 202, post_resp.text
            job_id = post_resp.json()["job_id"]

            final_status, _ = await _poll_job_status(
                client,
                ws,
                job_id,
                targets={JobStatus.FAILED.value, JobStatus.DONE.value},
                headers=_auth_headers(),
                timeout_seconds=15.0,
            )
            assert final_status == JobStatus.FAILED.value

            row = await _fetch_job_row(dsn, ws, job_id)
            assert row is not None
            assert row["status"] == "failed"
            assert row["error"] == "internal_error"
            assert row["finished_at"] is not None
            assert row["updated_at"] >= row["created_at"]

            other_ws_resp = await client.get(
                f"/workspaces/ws-other-isolation/jobs/{job_id}",
                headers=_auth_headers(),
            )
            assert other_ws_resp.status_code == 404
            assert other_ws_resp.json() == {"detail": "job_not_found"}

            bad_uuid_resp = await client.get(
                f"/workspaces/{ws}/jobs/not-a-uuid",
                headers=_auth_headers(),
            )
            assert bad_uuid_resp.status_code == 404
            assert bad_uuid_resp.json() == {"detail": "job_not_found"}

            no_auth_resp = await client.get(f"/workspaces/{ws}/jobs/{job_id}")
            assert no_auth_resp.status_code == 401

            wrong_auth_resp = await client.get(
                f"/workspaces/{ws}/jobs/{job_id}",
                headers=_auth_headers("wrong-token"),
            )
            assert wrong_auth_resp.status_code == 401
    finally:
        if svc is not None:
            await svc.shutdown()
        if event_bus is not None:
            await event_bus.close()
        if pool is not None and pool.is_open:
            await pool.close()
        await _cleanup_workspaces(dsn, [ws])

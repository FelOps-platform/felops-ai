"""Live Postgres, FastAPI, MockBackend, and DeepSeek tests for Task 4.2."""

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
from felops.domain.conversation import ConversationMode, InvalidModeTransitionError
from felops.domain.events import EventEnvelope, EventType
from felops.domain.job import JobStatus
from felops.domain.retrieval_types import RetrievedChunk
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import make_thread_config
from tests.fakes.conversation_contract import (
    assert_bind_job_and_get_thread_by_job,
    assert_concurrent_set_mode_race_safety,
    assert_ensure_thread_defaults_and_v1_pinning,
    assert_get_thread_returns_deep_copy,
    assert_set_mode_expected_modes_guard,
    assert_set_mode_transition_matrix,
    assert_workspace_isolation_for_shared_ids,
)
from tests.fakes.retriever import FakeRetriever

ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DSN = "postgresql://felops:felops_dev@localhost:5432/felops"
_AI_TOKEN = "test-live-conversations-ai-identity-token"
_BACKEND_TOKEN = "test-live-conversations-backend-identity-token"
_HEADERS = {"Authorization": f"Bearer {_BACKEND_TOKEN}"}
_PLACEHOLDERS = {"your_api_key_here", "changeme", "change_me", "placeholder", "api_key"}
_ENV_LOADED = False
_PROBE_CACHE: dict[str, str | None] = {}
pytestmark = pytest.mark.live


def _load_env() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    env_file = ROOT / ".env"
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = re.sub(r"^export\s+", "", raw.strip())
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                val = val[1:-1]
            else:
                val = val.split("#", 1)[0].strip()
            if key and val:
                os.environ.setdefault(key, val)
    _ENV_LOADED = True


def _resolve_dsn() -> str:
    _load_env()
    return os.getenv("DATABASE__URL", "").strip() or _DEFAULT_DSN


def _require_llm_env() -> tuple[str, str, str]:
    _load_env()
    key = os.getenv("LLM__API_KEY", "").strip()
    low = key.casefold()
    if (
        not low
        or low in _PLACEHOLDERS
        or low.startswith(("your_", "replace_", "${", "<"))
        or low.endswith(">")
        or "placeholder" in low
    ):
        pytest.skip("LLM__API_KEY is missing or is a placeholder")
    return (
        os.getenv("LLM__PROVIDER", "groq").strip() or "groq",
        os.getenv("LLM__MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b",
        key,
    )


async def _probe_postgres(dsn: str) -> None:
    if dsn in _PROBE_CACHE:
        if _PROBE_CACHE[dsn] is not None:
            pytest.skip(_PROBE_CACHE[dsn])
        return
    parsed = urlsplit(dsn)
    host, port = parsed.hostname or "localhost", parsed.port or 5432
    pool: PostgresPool | None = None
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=0.5)
        writer.close()
        await writer.wait_closed()
        pool = PostgresPool(
            PostgresConfig(dsn=dsn, min_size=1, max_size=1, connect_timeout=2.0, pool_timeout=2.0)
        )
        await pool.open()
        if not await pool.health_check():
            raise RuntimeError("health_check failed")
        _PROBE_CACHE[dsn] = None
    except Exception as exc:
        reason = f"Postgres is not reachable at {redact_dsn(dsn)}: {type(exc).__name__}"
        _PROBE_CACHE[dsn] = reason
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
            for table in ("conversations", "jobs", "idempotency_ledger"):
                try:
                    await cur.execute(
                        f"DELETE FROM {table} WHERE workspace_id = ANY(%s)", (unique_ws,)
                    )
                except psycopg.errors.UndefinedTable:
                    pass
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                for ws in unique_ws:
                    try:
                        await cur.execute(
                            f"DELETE FROM {table} WHERE thread_id LIKE %s", (f"{ws}:%",)
                        )
                    except psycopg.errors.UndefinedTable:
                        break
    finally:
        await pool.close()


async def _fetch_row(dsn: str, ws: str, conv: str) -> dict[str, Any] | None:
    pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=1))
    try:
        await pool.open()
        async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT workspace_id, conversation_id, agent_id, active_sub_agent_id, audience, "
                "mode, mode_updated_by, mode_updated_at, last_job_id, created_at, updated_at "
                "FROM conversations WHERE workspace_id = %s AND conversation_id = %s",
                (ws, conv),
            )
            row = await cur.fetchone()
            return dict(row) if row is not None else None
    finally:
        await pool.close()


async def _schema_snapshot(pool: PostgresPool, table_name: str) -> tuple[set[str], set[str]]:
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema()"
        )
        tables = {row["table_name"] for row in await cur.fetchall()}
        await cur.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = %s",
            (table_name,),
        )
        columns = {row["column_name"] for row in await cur.fetchall()}
    return tables, columns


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
                if callable(close_fn := getattr(adapter, "close", None)):
                    await close_fn()
            if container.postgres is not None and container.postgres.is_open:
                await container.postgres.close()


@asynccontextmanager
async def _mock_backend() -> AsyncIterator[tuple[FastAPI, str]]:
    app = create_app(
        MockBackendConfig(ai_identity_token=_AI_TOKEN, backend_identity_token=_BACKEND_TOKEN)
    )
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=int(sock.getsockname()[1]),
            log_level="error",
            access_log=False,
            lifespan="off",
        )
    )
    server.install_signal_handlers = lambda: None
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("mock_backend exited before startup")
            await asyncio.sleep(0.01)
        yield app, f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=5.0)
        finally:
            sock.close()


def _build_app(container: Container) -> FastAPI:
    app = FastAPI(title="Felops AI Live Conversations Test")
    for router in (messages_router, approvals_router, jobs_router, events_router):
        app.include_router(router)
    app.state.container = container
    for attr in (
        "graph",
        "embedding",
        "vector_store",
        "connector",
        "knowledge_sources",
        "postgres",
    ):
        setattr(app.state, attr, getattr(container, attr))
    return app


def _live_settings(dsn: str, backend_url: str) -> Settings:
    provider, model, api_key = _require_llm_env()
    return Settings(
        _env_file=None,
        database={"url": dsn, "checkpointer_backend": "postgres"},
        embedding={"url": None},
        vector={"url": None},
        llm={"provider": provider, "model": model, "api_key": api_key, "tools": True},
        backend={"url": backend_url},
        auth={"ai_identity_token": _AI_TOKEN, "backend_identity_token": _BACKEND_TOKEN},
    )


def _retriever(*scopes: tuple[str, str]) -> FakeRetriever:
    r = FakeRetriever()
    chunk = RetrievedChunk(
        chunk_id="delivery-policy",
        source_id="shipping-delivery",
        content="Standard delivery costs AED 25. Customer details remain in conversation history.",
        score=0.95,
        metadata={"source_name": "Shipping and delivery"},
    )
    for ws, agent_id in scopes:
        r.seed([chunk], workspace_id=ws, agent_id=agent_id)
    return r


async def _post_turn(
    client: httpx.AsyncClient,
    container: Container,
    mock_app: FastAPI,
    *,
    ws: str,
    conv: str,
    agent_id: str,
    content: str,
    tools: list[dict[str, Any]],
) -> tuple[str, list[EventEnvelope]]:
    after_seq = int(container.event_bus._seq.get((ws, conv), 0))
    events: list[EventEnvelope] = []

    async def _collect() -> None:
        async with aclosing(
            container.event_bus.subscribe(ws, conv, after_seq=after_seq, keepalive_seconds=0.05)
        ) as stream:
            async for env in stream:
                if env is not None:
                    events.append(env)

    task = asyncio.create_task(_collect())
    await asyncio.sleep(0)
    try:
        resp = await client.post(
            f"/workspaces/{ws}/conversations/{conv}/messages",
            headers={**_HEADERS, "Idempotency-Key": f"idem-live-{uuid.uuid4().hex}"},
            json={
                "agent_id": agent_id,
                "channel": "widget",
                "sender": {"id": "cus_sara_1042", "name": "Sara Ali"},
                "content": content,
                "locale": "en",
                "agent_config": {
                    "name": "Dar Nour Concierge",
                    "instructions": {
                        "role": (
                            "You are a customer support assistant for Dar Nour. Use lookup_order "
                            "to check order details and send_invoice to email invoices."
                        ),
                        "language_constraints": "Reply clearly in the customer's language.",
                        "response_format": "Include exact order, tracking, and invoice details.",
                    },
                    "tools": tools,
                },
            },
        )
        assert resp.status_code == 202, resp.text
        job_id = resp.json()["job_id"]
        assert str(UUID(job_id)) == job_id
        deadline = asyncio.get_running_loop().time() + 60.0
        while asyncio.get_running_loop().time() < deadline:
            poll = await client.get(f"/workspaces/{ws}/jobs/{job_id}", headers=_HEADERS)
            assert poll.status_code == 200, poll.text
            assert set(poll.json().keys()) == {"status"}
            if poll.json()["status"] in {JobStatus.DONE.value, JobStatus.FAILED.value}:
                assert poll.json()["status"] == JobStatus.DONE.value
                break
            await asyncio.sleep(0.1)
        else:
            raise AssertionError(f"Job {job_id} timed out")
        wh_deadline = asyncio.get_running_loop().time() + 5.0
        while asyncio.get_running_loop().time() < wh_deadline:
            hooks = [
                h
                for h in mock_app.state.mock_backend.list_webhooks("job.completed")
                if str(h.get("workspace_id")) == ws
                and str(h.get("job_id")) == job_id
                and h.get("sub_agent_id") == "customer_support"
                and h.get("data") == {"status": "done"}
            ]
            if hooks:
                break
            await asyncio.sleep(0.05)
        else:
            raise AssertionError(f"Missing job.completed webhook for {job_id}")
        await asyncio.sleep(0.05)
        return job_id, events
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def _assert_thread(
    dsn: str,
    container: Container,
    ctx: WorkspaceContext,
    conv: str,
    *,
    mode: ConversationMode,
    actor: str | None,
    job_id: str,
) -> None:
    assert container.conversation_manager is not None
    row = await _fetch_row(dsn, ctx.workspace_id, conv)
    assert row is not None
    assert (
        row["mode"],
        row["mode_updated_by"],
        row["active_sub_agent_id"],
        row["last_job_id"],
    ) == (
        mode.value,
        actor,
        "customer_support",
        job_id,
    )
    assert row["updated_at"] >= row["created_at"]
    thread = await container.conversation_manager.get_thread(ctx, conv)
    assert thread is not None
    assert (
        thread.mode,
        thread.mode_updated_by,
        thread.active_sub_agent_id,
        thread.last_job_id,
    ) == (
        mode,
        actor,
        "customer_support",
        job_id,
    )
    bound = await container.conversation_manager.get_thread_for_job(ctx, job_id)
    assert bound is not None and bound.conversation_id == conv


async def _assert_checkpoint(
    container: Container, ws: str, conv: str, *, humans: list[str], ai_count: int
) -> None:
    snap = await container.graph.aget_state(make_thread_config(ws, conv))
    msgs = list(snap.values["messages"])
    assert [m.content for m in msgs if isinstance(m, HumanMessage)] == humans
    assert len([m for m in msgs if isinstance(m, AIMessage)]) == ai_count


@pytest.mark.asyncio
async def test_postgres_conversation_repository_full_contract_and_restart_live() -> None:
    dsn = _resolve_dsn()
    await _probe_postgres(dsn)
    created: list[str] = []

    def _ctx() -> WorkspaceContext:
        ws = f"ws-live-conv-{uuid.uuid4().hex[:12]}"
        created.append(ws)
        return WorkspaceContext(workspace_id=ws)

    pools: list[PostgresPool] = []
    try:
        pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=2, max_size=6))
        pools.append(pool)
        await pool.open()
        await run_migrations(pool)
        assert {r["version"]: r["name"] for r in await applied_migrations(pool)}.get(
            5
        ) == "conversations"
        assert await run_migrations(pool) == []
        tables, cols = await _schema_snapshot(pool, "conversations")
        assert {"conversations", "conversation_jobs"} <= tables
        assert "conversation_messages" not in tables and "message_count" not in cols

        repo = PostgresConversationRepository(pool)
        for check in (
            assert_ensure_thread_defaults_and_v1_pinning,
            assert_get_thread_returns_deep_copy,
            assert_set_mode_transition_matrix,
            assert_set_mode_expected_modes_guard,
            assert_bind_job_and_get_thread_by_job,
            assert_workspace_isolation_for_shared_ids,
            assert_concurrent_set_mode_race_safety,
        ):
            await check(repo, _ctx)
        await pool.close()

        ctx, conv, job_id = _ctx(), f"conv-restart-{uuid.uuid4().hex[:8]}", str(uuid.uuid4())
        p1 = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=2))
        pools.append(p1)
        await p1.open()
        r1 = PostgresConversationRepository(p1)
        assert (
            await r1.ensure_thread(ctx, conv, agent_id="agent-restart")
        ).mode is ConversationMode.ACTIVE
        updated, changed = await r1.set_mode(
            ctx, conv, ConversationMode.HUMAN_CONTROL, actor="omar_farouk"
        )
        assert changed is True and updated.mode is ConversationMode.HUMAN_CONTROL
        assert (await r1.bind_job(ctx, conv, job_id)).last_job_id == job_id
        await p1.close()

        p2 = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=2))
        pools.append(p2)
        await p2.open()
        r2 = PostgresConversationRepository(p2)
        reloaded = await r2.get_thread(ctx, conv)
        assert reloaded is not None and reloaded.updated_at >= reloaded.created_at
        assert (
            reloaded.mode,
            reloaded.mode_updated_by,
            reloaded.active_sub_agent_id,
            reloaded.last_job_id,
        ) == (
            ConversationMode.HUMAN_CONTROL,
            "omar_farouk",
            "customer_support",
            job_id,
        )
        bound = await r2.get_thread_by_job(ctx, job_id)
        assert (
            bound is not None
            and bound.conversation_id == conv
            and bound.mode is ConversationMode.HUMAN_CONTROL
        )
    finally:
        for p in pools:
            if p.is_open:
                await p.close()
        await _cleanup_workspaces(dsn, created)


@pytest.mark.asyncio
async def test_live_deepseek_takeover_silence_restart_and_one_way_modes() -> None:
    dsn = _resolve_dsn()
    await _probe_postgres(dsn)
    _require_llm_env()
    ws, conv, agent_id = (
        f"ws-live-conv-{uuid.uuid4().hex[:8]}",
        f"conv-live-conv-{uuid.uuid4().hex[:8]}",
        f"agent-live-conv-{uuid.uuid4().hex[:8]}",
    )
    ctx, retriever = WorkspaceContext(workspace_id=ws), _retriever((ws, agent_id))
    t1, t2, t3, t4, t5 = (
        "Where is my order #1042?",
        "My backup delivery address is 12 Palm Street.",
        "Please look up order #1042 again right now.",
        "Please ask the courier to call me when they arrive.",
        "What backup delivery address did I share with you earlier?",
    )
    c1: Container | None = None
    c2: Container | None = None
    try:
        async with _mock_backend() as (mock_app, backend_url):
            settings = _live_settings(dsn, backend_url)
            c1 = init_container(settings, retriever=retriever)
            await startup_container(c1)
            assert isinstance(c1.checkpointer, AsyncPostgresSaver) and isinstance(
                c1.jobs, PostgresJobRepository
            )
            assert c1.conversation_repository is not None and c1.conversation_manager is not None
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=_build_app(c1)), base_url="http://testserver"
            ) as client1:
                j1, e1 = await _post_turn(
                    client1,
                    c1,
                    mock_app,
                    ws=ws,
                    conv=conv,
                    agent_id=agent_id,
                    content=t1,
                    tools=[{"tool_id": "lookup_order", "requires_approval": False}],
                )
                assert any(
                    e.type is EventType.MESSAGE_FINAL
                    and e.job_id == j1
                    and str(e.data["text"]).strip()
                    for e in e1
                )
                assert any(
                    call["workspace_id"] == ws
                    and call["conversationId"] == conv
                    and call["toolId"] == "lookup_order"
                    for call in mock_app.state.mock_backend.tool_calls
                )
                await _assert_thread(
                    dsn, c1, ctx, conv, mode=ConversationMode.ACTIVE, actor=None, job_id=j1
                )
                await _assert_checkpoint(c1, ws, conv, humans=[t1], ai_count=1)

                await c1.conversation_manager.set_mode(ctx, conv, ConversationMode.HUMAN_CONTROL)
                calls_before, ret_before = (
                    len(mock_app.state.mock_backend.tool_calls),
                    len(retriever.calls),
                )
                j2, e2 = await _post_turn(
                    client1, c1, mock_app, ws=ws, conv=conv, agent_id=agent_id, content=t2, tools=[]
                )
                j3, e3 = await _post_turn(
                    client1,
                    c1,
                    mock_app,
                    ws=ws,
                    conv=conv,
                    agent_id=agent_id,
                    content=t3,
                    tools=[{"tool_id": "lookup_order", "requires_approval": False}],
                )
                assert [e for e in e2 if e.job_id == j2] == [] and [
                    e for e in e3 if e.job_id == j3
                ] == []
                assert (
                    len(mock_app.state.mock_backend.tool_calls) == calls_before
                    and len(retriever.calls) == ret_before
                )
                await _assert_thread(
                    dsn, c1, ctx, conv, mode=ConversationMode.HUMAN_CONTROL, actor=None, job_id=j3
                )
                await _assert_checkpoint(c1, ws, conv, humans=[t1, t2, t3], ai_count=1)

            await _shutdown_container(c1)
            c1 = None
            c2 = init_container(settings, retriever=retriever)
            await startup_container(c2)
            assert (
                isinstance(c2.checkpointer, AsyncPostgresSaver)
                and c2.conversation_manager is not None
            )
            await _assert_thread(
                dsn, c2, ctx, conv, mode=ConversationMode.HUMAN_CONTROL, actor=None, job_id=j3
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=_build_app(c2)), base_url="http://testserver"
            ) as client2:
                j4, e4 = await _post_turn(
                    client2, c2, mock_app, ws=ws, conv=conv, agent_id=agent_id, content=t4, tools=[]
                )
                assert [e for e in e4 if e.job_id == j4] == []
                await _assert_checkpoint(c2, ws, conv, humans=[t1, t2, t3, t4], ai_count=1)
                with pytest.raises(InvalidModeTransitionError):
                    await c2.conversation_manager.set_mode(
                        ctx, conv, ConversationMode.ACTIVE, actor="omar_farouk"
                    )
                await c2.conversation_manager.set_mode(
                    ctx, conv, ConversationMode.CLOSED, actor="omar_farouk"
                )
                for bad in (ConversationMode.ACTIVE, ConversationMode.HUMAN_CONTROL):
                    with pytest.raises(InvalidModeTransitionError):
                        await c2.conversation_manager.set_mode(ctx, conv, bad, actor="omar_farouk")
                j5, e5 = await _post_turn(
                    client2, c2, mock_app, ws=ws, conv=conv, agent_id=agent_id, content=t5, tools=[]
                )
                assert [e for e in e5 if e.job_id == j5] == []
                assert (
                    len(mock_app.state.mock_backend.tool_calls) == calls_before
                    and len(retriever.calls) == ret_before
                )
                await _assert_thread(
                    dsn, c2, ctx, conv, mode=ConversationMode.CLOSED, actor="omar_farouk", job_id=j5
                )
                await _assert_checkpoint(c2, ws, conv, humans=[t1, t2, t3, t4, t5], ai_count=1)
    finally:
        await _shutdown_container(c1)
        await _shutdown_container(c2)
        await _cleanup_workspaces(dsn, [ws])


@pytest.mark.asyncio
async def test_live_handoff_dismiss_takeover_race_closed_and_isolation() -> None:
    dsn = _resolve_dsn()
    await _probe_postgres(dsn)
    _require_llm_env()
    ws1, ws2 = (
        f"ws-live-conv-handoff-{uuid.uuid4().hex[:8]}",
        f"ws-live-conv-isolation-{uuid.uuid4().hex[:8]}",
    )
    conv, agent_id = (
        f"conv-live-handoff-{uuid.uuid4().hex[:8]}",
        f"agent-live-handoff-{uuid.uuid4().hex[:8]}",
    )
    ctx1, ctx2 = WorkspaceContext(workspace_id=ws1), WorkspaceContext(workspace_id=ws2)
    container: Container | None = None
    try:
        async with _mock_backend() as (mock_app, backend_url):
            container = init_container(
                _live_settings(dsn, backend_url),
                retriever=_retriever((ws1, agent_id), (ws2, agent_id)),
            )
            await startup_container(container)
            assert (
                isinstance(container.checkpointer, AsyncPostgresSaver)
                and container.conversation_manager is not None
            )
            cm = container.conversation_manager
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=_build_app(container)),
                base_url="http://testserver",
            ) as client:
                j1, e1 = await _post_turn(
                    client,
                    container,
                    mock_app,
                    ws=ws1,
                    conv=conv,
                    agent_id=agent_id,
                    content="I want to speak to a human",
                    tools=[],
                )
                handoffs = [
                    e for e in e1 if e.type is EventType.HANDOFF_REQUESTED and e.job_id == j1
                ]
                assert len(handoffs) == 1 and handoffs[0].data["reason"] == "assistance_requested"
                assert any(e.type is EventType.MESSAGE_FINAL and e.job_id == j1 for e in e1)
                await _assert_thread(
                    dsn,
                    container,
                    ctx1,
                    conv,
                    mode=ConversationMode.ASSISTANCE_REQUESTED,
                    actor="system",
                    job_id=j1,
                )

                await cm.set_mode(ctx1, conv, ConversationMode.ACTIVE)
                j2, e2 = await _post_turn(
                    client,
                    container,
                    mock_app,
                    ws=ws1,
                    conv=conv,
                    agent_id=agent_id,
                    content="Hello",
                    tools=[],
                )
                assert any(
                    e.type is EventType.MESSAGE_FINAL
                    and e.job_id == j2
                    and str(e.data["text"]).strip()
                    for e in e2
                )
                await _assert_thread(
                    dsn, container, ctx1, conv, mode=ConversationMode.ACTIVE, actor=None, job_id=j2
                )

                await cm.set_mode(ctx1, conv, ConversationMode.HUMAN_CONTROL, actor="omar_farouk")
                race_thread, race_changed = await cm.request_assistance(ctx1, conv, actor="system")
                assert race_changed is False and race_thread.mode is ConversationMode.HUMAN_CONTROL
                await cm.set_mode(ctx1, conv, ConversationMode.CLOSED, actor="omar_farouk")
                j3, e3 = await _post_turn(
                    client,
                    container,
                    mock_app,
                    ws=ws1,
                    conv=conv,
                    agent_id=agent_id,
                    content="Are you still open? Order #1042.",
                    tools=[],
                )
                assert [e for e in e3 if e.job_id == j3] == []
                await _assert_checkpoint(
                    container,
                    ws1,
                    conv,
                    humans=[
                        "I want to speak to a human",
                        "Hello",
                        "Are you still open? Order #1042.",
                    ],
                    ai_count=2,
                )
                for bad in (ConversationMode.ACTIVE, ConversationMode.HUMAN_CONTROL):
                    with pytest.raises(InvalidModeTransitionError):
                        await cm.set_mode(ctx1, conv, bad, actor="omar_farouk")

                assert await cm.get_thread(ctx2, conv) is None
                j_ws2, e_ws2 = await _post_turn(
                    client,
                    container,
                    mock_app,
                    ws=ws2,
                    conv=conv,
                    agent_id=agent_id,
                    content="Hello from workspace two",
                    tools=[],
                )
                assert any(
                    e.type is EventType.MESSAGE_FINAL
                    and e.job_id == j_ws2
                    and str(e.data["text"]).strip()
                    for e in e_ws2
                )
                await _assert_thread(
                    dsn,
                    container,
                    ctx2,
                    conv,
                    mode=ConversationMode.ACTIVE,
                    actor=None,
                    job_id=j_ws2,
                )
                assert await cm.get_thread_for_job(ctx1, j_ws2) is None
                for jid in (j1, j2, j3):
                    assert await cm.get_thread_for_job(ctx2, jid) is None
                await _assert_thread(
                    dsn,
                    container,
                    ctx1,
                    conv,
                    mode=ConversationMode.CLOSED,
                    actor="omar_farouk",
                    job_id=j3,
                )
    finally:
        await _shutdown_container(container)
        await _cleanup_workspaces(dsn, [ws1, ws2])

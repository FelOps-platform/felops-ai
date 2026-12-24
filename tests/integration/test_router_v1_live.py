"""Live benchmark and full-stack end-to-end tests for Router v1 (Task 4.7).

Reads configuration directly from ``os.environ`` (no hardcoded ``.env`` paths)
and skips cleanly when required variables or live services are unreachable.
Never prints or logs API keys, tokens, or unredacted database DSNs.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import socket
import time
import uuid
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import UUID

import httpx
import psycopg
import pytest
import uvicorn
from fastapi import FastAPI
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from mocks.mock_backend.app import MockBackendConfig, create_app
from qdrant_client import AsyncQdrantClient

from felops.adapters.llm.litellm import LiteLLMProvider
from felops.adapters.postgres import PostgresConfig, PostgresPool, redact_dsn
from felops.adapters.prompts.file_store import FilePromptStore
from felops.api.knowledge_sources import router as knowledge_sources_router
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
from felops.domain.router import (
    RouterMessage,
    RouterRequest,
    RouterResult,
    classify_intent_deterministic,
)
from felops.domain.workspace import WorkspaceContext
from felops.orchestrator.graph import make_thread_config
from felops.ports.llm import LLMChunk, LLMRequest, LLMResponse
from felops.services.router import LLMIntentRouter

pytestmark = pytest.mark.live

ROOT = Path(__file__).resolve().parents[2]
_BENCHMARK_PATH = ROOT / "fixtures" / "router" / "router_v1_cases.json"
_PLACEHOLDERS = {"your_api_key_here", "changeme", "change_me", "placeholder", "api_key"}
_DEFAULT_AI_TOKEN = "test-live-router-v1-ai-identity-token"
_DEFAULT_BACKEND_TOKEN = "test-live-router-v1-backend-identity-token"
_INTENTS = ("question", "task", "greeting", "assistance_requested")
_LANGUAGES = ("en", "ar")


@dataclass(frozen=True)
class _BenchmarkRow:
    case_id: str
    language: str
    category: str
    expected: str
    llm_predicted: str
    baseline_predicted: str
    source: str
    fallback_reason: str | None
    prompt_version: str
    latency_ms: float


def _require_llm_env() -> tuple[str, str, str]:
    api_key = os.environ.get("LLM__API_KEY", "").strip()
    low = api_key.casefold()
    if (
        not low
        or low in _PLACEHOLDERS
        or low.startswith(("your_", "replace_", "${", "<"))
        or low.endswith(">")
        or "placeholder" in low
    ):
        pytest.skip("LLM__API_KEY is missing or is a placeholder")
    defaults = Settings(_env_file=None).llm
    provider = os.environ.get("LLM__PROVIDER", "").strip() or (defaults.provider or "groq")
    model = os.environ.get("LLM__MODEL", "").strip() or (defaults.model or "openai/gpt-oss-20b")
    return provider, model, api_key


def _require_env(var_name: str) -> str:
    value = os.environ.get(var_name, "").strip()
    if not value:
        pytest.skip(f"{var_name} is not set")
    return value


def _resolve_auth_tokens() -> tuple[str, str]:
    ai_token = os.environ.get("AUTH__AI_IDENTITY_TOKEN", "").strip() or _DEFAULT_AI_TOKEN
    backend_token = (
        os.environ.get("AUTH__BACKEND_IDENTITY_TOKEN", "").strip() or _DEFAULT_BACKEND_TOKEN
    )
    return ai_token, backend_token


def _safe_url_host(url: str) -> str:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return "<invalid-url>"
    if not parsed.scheme or not parsed.hostname:
        return "<redacted-url>"
    port = f":{parsed.port}" if parsed.port is not None else ""
    return f"{parsed.scheme}://{parsed.hostname}{port}"


async def _probe_postgres(dsn: str) -> None:
    parsed = urlsplit(dsn)
    host = parsed.hostname or "localhost"
    port = parsed.port or 5432
    pool: PostgresPool | None = None
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=1.0)
        writer.close()
        await writer.wait_closed()
        pool = PostgresPool(
            PostgresConfig(dsn=dsn, min_size=1, max_size=1, connect_timeout=2.0, pool_timeout=2.0)
        )
        await pool.open()
        if not await pool.health_check():
            raise RuntimeError("health_check failed")
    except Exception as exc:
        pytest.skip(f"Postgres is not reachable at {redact_dsn(dsn)}: {type(exc).__name__}")
    finally:
        if pool is not None:
            await pool.close()


async def _probe_tei(url: str) -> None:
    try:
        async with httpx.AsyncClient(base_url=url, timeout=5.0) as client:
            resp = await client.get("/health")
            resp.raise_for_status()
    except Exception as exc:
        pytest.skip(f"TEI is not reachable at {_safe_url_host(url)}: {type(exc).__name__}")


async def _probe_qdrant(url: str, api_key: str | None) -> None:
    client = AsyncQdrantClient(url=url, api_key=api_key, timeout=5)
    try:
        await client.collection_exists("__felops_health__")
    except Exception as exc:
        pytest.skip(f"Qdrant is not reachable at {_safe_url_host(url)}: {type(exc).__name__}")
    finally:
        await client.close()


@asynccontextmanager
async def _mock_backend(*, ai_token: str, backend_token: str) -> AsyncIterator[tuple[FastAPI, str]]:
    app = create_app(
        MockBackendConfig(ai_identity_token=ai_token, backend_identity_token=backend_token)
    )
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    port = int(sock.getsockname()[1])
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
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
        yield app, f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=5.0)
        finally:
            sock.close()


def _build_app(container: Container) -> FastAPI:
    app = FastAPI(title="Felops AI Live Router v1 Test")
    for router in (
        messages_router,
        events_router,
        jobs_router,
        conversations_router,
        knowledge_sources_router,
        approvals_router,
    ):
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


async def _shutdown_container(container: Container | None) -> None:
    if container is None:
        return
    try:
        await container.message_service.shutdown()
    except Exception:
        pass
    try:
        await container.event_bus.close()
    except Exception:
        pass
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
            try:
                await close_fn()
            except Exception:
                pass
    if container.postgres is not None and container.postgres.is_open:
        await container.postgres.close()


async def _cleanup_workspace(dsn: str, workspace_id: str) -> None:
    pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=1, max_size=1))
    try:
        await pool.open()
        async with pool.connection() as conn, conn.cursor() as cur:
            for table in (
                "conversation_jobs",
                "conversations",
                "jobs",
                "knowledge_sources",
                "idempotency_ledger",
            ):
                try:
                    async with conn.transaction():
                        await cur.execute(
                            f"DELETE FROM {table} WHERE workspace_id = %s",
                            (workspace_id,),
                        )
                except psycopg.errors.UndefinedTable:
                    pass
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                try:
                    async with conn.transaction():
                        await cur.execute(
                            f"DELETE FROM {table} WHERE thread_id LIKE %s",
                            (f"{workspace_id}:%",),
                        )
                except psycopg.errors.UndefinedTable:
                    pass
    finally:
        await pool.close()


async def _post_turn(
    client: httpx.AsyncClient,
    container: Container,
    mock_app: FastAPI,
    *,
    ws: str,
    conv: str,
    agent_id: str,
    content: str,
    backend_token: str,
    locale: str = "en",
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, list[EventEnvelope]]:
    headers = {"Authorization": f"Bearer {backend_token}"}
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
            headers={**headers, "Idempotency-Key": f"idem-r47-{uuid.uuid4().hex}"},
            json={
                "agent_id": agent_id,
                "channel": "widget",
                "sender": {"id": "cus_sara_1042", "name": "Sara Ali"},
                "content": content,
                "locale": locale,
                "agent_config": {
                    "name": "Dar Nour Concierge",
                    "instructions": {
                        "role": (
                            "You are a customer support assistant for Dar Nour. "
                            "Use lookup_order whenever an order number is provided to check "
                            "its status or delay. If the customer asks to check an order "
                            "without giving an order number, ask them for the order number."
                        ),
                        "language_constraints": "Reply clearly in the customer's language.",
                        "response_format": (
                            "Include exact order numbers and tracking numbers when available."
                        ),
                    },
                    "tools": tools or [],
                },
            },
        )
        assert resp.status_code == 202, resp.text
        job_id = resp.json()["job_id"]
        assert str(UUID(job_id)) == job_id

        deadline = asyncio.get_running_loop().time() + 60.0
        while asyncio.get_running_loop().time() < deadline:
            poll = await client.get(f"/workspaces/{ws}/jobs/{job_id}", headers=headers)
            assert poll.status_code == 200, poll.text
            status_val = poll.json()["status"]
            if status_val in {JobStatus.DONE.value, JobStatus.FAILED.value}:
                assert status_val == JobStatus.DONE.value, f"Job {job_id} ended with {status_val}"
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
        return job_id, [e for e in events if e.job_id == job_id]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def _percentile_ms(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[idx]


def _format_slice_line(label: str, rows: list[_BenchmarkRow]) -> str:
    total = len(rows)
    llm_ok = sum(1 for r in rows if r.llm_predicted == r.expected)
    base_ok = sum(1 for r in rows if r.baseline_predicted == r.expected)
    llm_pct = (100.0 * llm_ok / total) if total else 0.0
    base_pct = (100.0 * base_ok / total) if total else 0.0
    return (
        f"  {label:<26} router_v1={llm_ok:2d}/{total:<2d} ({llm_pct:5.1f}%)  "
        f"p1={base_ok:2d}/{total:<2d} ({base_pct:5.1f}%)"
    )


def _print_benchmark_report(rows: list[_BenchmarkRow]) -> None:
    latencies = [r.latency_ms for r in rows]
    fallbacks = [r for r in rows if r.source == "fallback"]
    reason_counts = Counter(r.fallback_reason or "unknown" for r in fallbacks)
    misclassified = [r for r in rows if r.llm_predicted != r.expected]

    lines = [
        "",
        "=== LIVE ROUTER V1 BENCHMARK REPORT ===",
        _format_slice_line("OVERALL", rows),
        "By language:",
        *[
            _format_slice_line(lang, [r for r in rows if r.language == lang])
            for lang in _LANGUAGES
        ],
        "By expected intent:",
        *[
            _format_slice_line(intent, [r for r in rows if r.expected == intent])
            for intent in _INTENTS
        ],
        "By category:",
        *[
            _format_slice_line(cat, [r for r in rows if r.category == cat])
            for cat in sorted({r.category for r in rows})
        ],
        (
            f"Fallbacks: {len(fallbacks)}/{len(rows)} "
            f"breakdown={dict(reason_counts)}"
        ),
        (
            f"Latency ms: p50={_percentile_ms(latencies, 0.50):.1f} "
            f"p95={_percentile_ms(latencies, 0.95):.1f} max={max(latencies):.1f}"
        ),
    ]
    if fallbacks:
        lines.append(f"Fallback rows ({len(fallbacks)}):")
        for r in fallbacks:
            lines.append(
                f"  - id={r.case_id} lang={r.language} category={r.category} "
                f"expected={r.expected} predicted={r.llm_predicted} "
                f"fallback_reason={r.fallback_reason}"
            )
    else:
        lines.append("Fallback rows: none")
    if misclassified:
        lines.append(f"Misclassified ({len(misclassified)}):")
        for r in misclassified:
            lines.append(
                f"  - id={r.case_id} lang={r.language} category={r.category} "
                f"expected={r.expected} predicted={r.llm_predicted} "
                f"source={r.source} fallback_reason={r.fallback_reason}"
            )
    else:
        lines.append("Misclassified: none")
    print("\n".join(lines), flush=True)


@pytest.mark.asyncio
async def test_live_router_v1_benchmark_accuracy_90_percent() -> None:
    _require_llm_env()
    cases: list[dict[str, Any]] = json.loads(_BENCHMARK_PATH.read_text(encoding="utf-8"))
    assert len(cases) == 66, f"Expected 66 benchmark cases, got {len(cases)}"

    settings = Settings(_env_file=None)
    llm = LiteLLMProvider(**settings.llm.to_litellm_config())
    prompt_store = FilePromptStore(ROOT / "prompts")
    router_service = LLMIntentRouter(
        llm,
        prompt_store,
        model=settings.router.model,
        timeout_seconds=max(settings.router.timeout_seconds, 10.0),
        max_tokens=settings.router.max_tokens,
        max_history_messages=settings.router.max_history_messages,
        max_message_chars=settings.router.max_message_chars,
        max_history_message_chars=settings.router.max_history_message_chars,
        retry_on_transient=settings.router.retry_on_transient,
    )

    sem = asyncio.Semaphore(4)

    async def _eval_case(item: dict[str, Any]) -> _BenchmarkRow:
        history = tuple(
            RouterMessage(role=turn["role"], content=turn["content"])
            for turn in item.get("history", ())
        )
        request = RouterRequest(
            workspace_id="ws-router-v1-bench",
            agent_id="101",
            conversation_id=f"bench-{item['id']}",
            locale=item["language"],
            user_message=item["message"],
            history=history,
        )
        async with sem:
            started = time.perf_counter()
            result = await router_service.classify(request)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
        return _BenchmarkRow(
            case_id=item["id"],
            language=item["language"],
            category=item["category"],
            expected=item["expected_intent"],
            llm_predicted=result.intent,
            baseline_predicted=classify_intent_deterministic(item["message"]),
            source=result.source,
            fallback_reason=result.fallback_reason,
            prompt_version=result.prompt_versions.get("router", ""),
            latency_ms=elapsed_ms,
        )

    rows = list(await asyncio.gather(*(_eval_case(item) for item in cases)))
    _print_benchmark_report(rows)

    for row in rows:
        if row.source == "llm":
            assert row.prompt_version.startswith("sha256:"), (
                f"Expected sha256 prompt version for {row.case_id}, got {row.prompt_version!r}"
            )

    correct = sum(1 for r in rows if r.llm_predicted == r.expected)
    accuracy = correct / len(rows)
    fallbacks = [r for r in rows if r.source == "fallback"]
    assert accuracy >= 0.90, f"Router v1 accuracy {correct}/{len(rows)} ({accuracy:.1%}) < 90%"
    assert len(fallbacks) == 0, (
        "Unexpected LLM fallbacks during benchmark: "
        + ", ".join(f"{r.case_id}:{r.fallback_reason}" for r in fallbacks)
    )


async def _ingest_returns_policy(
    client: httpx.AsyncClient,
    *,
    ws: str,
    agent_id: str,
    source_id: int,
    backend_url: str,
    headers: dict[str, str],
) -> None:
    ingest_resp = await client.post(
        f"/workspaces/{ws}/knowledge-sources",
        headers=headers,
        json={
            "source_id": source_id,
            "agent_id": agent_id,
            "type": "txt",
            "ref": f"{backend_url}/files/en/returns-refunds.txt",
            "name": "Returns & Refunds Policy",
        },
    )
    assert ingest_resp.status_code == 202, ingest_resp.text

    deadline = asyncio.get_running_loop().time() + 60.0
    while asyncio.get_running_loop().time() < deadline:
        status_resp = await client.get(
            f"/workspaces/{ws}/knowledge-sources/{source_id}",
            headers=headers,
        )
        assert status_resp.status_code == 200, status_resp.text
        body = status_resp.json()
        if body["status"] == "ready":
            assert body["chunks"] > 0 and body["error"] is None
            return
        if body["status"] == "failed":
            raise AssertionError(f"Ingestion failed for source {source_id}: {body['error']}")
        await asyncio.sleep(0.2)
    raise AssertionError(f"Ingestion timed out for source {source_id}")


@pytest.mark.asyncio
async def test_live_router_v1_full_stack_e2e() -> None:
    provider, model, api_key = _require_llm_env()
    dsn = _require_env("DATABASE__URL")
    embedding_url = _require_env("EMBEDDING__URL")
    vector_url = _require_env("VECTOR__URL")
    vector_api_key = os.environ.get("VECTOR__API_KEY", "").strip() or None
    router_model = os.environ.get("ROUTER__MODEL", "").strip() or None
    ai_token, backend_token = _resolve_auth_tokens()

    await _probe_postgres(dsn)
    await _probe_tei(embedding_url)
    await _probe_qdrant(vector_url, vector_api_key)

    ws = f"ws-router47-{uuid.uuid4().hex[:8]}"
    agent_id = "101"
    source_id = int(uuid.uuid4().int % 1_000_000_000) + 1000
    ctx = WorkspaceContext(workspace_id=ws)
    headers = {"Authorization": f"Bearer {backend_token}"}
    base_settings = Settings(_env_file=None)
    router_timeout = min(max(base_settings.router.timeout_seconds, 10.0), 30.0)
    lookup_tool = [{"tool_id": "lookup_order", "requires_approval": False}]

    container: Container | None = None
    source_submitted = False
    try:
        async with _mock_backend(ai_token=ai_token, backend_token=backend_token) as (
            mock_app,
            backend_url,
        ):
            vector_cfg: dict[str, Any] = {"url": vector_url}
            if vector_api_key:
                vector_cfg["api_key"] = vector_api_key
            settings = Settings(
                _env_file=None,
                database={"url": dsn, "checkpointer_backend": "postgres"},
                embedding={"url": embedding_url},
                vector=vector_cfg,
                llm={"provider": provider, "model": model, "api_key": api_key, "tools": True},
                router={"enabled": True, "model": router_model, "timeout_seconds": router_timeout},
                backend={"url": backend_url},
                auth={"ai_identity_token": ai_token, "backend_identity_token": backend_token},
                ingestion={
                    "fetch": {
                        "require_https": False,
                        "allowed_hosts": ["127.0.0.1"],
                        "allow_private_hosts": ["127.0.0.1"],
                    }
                },
            )
            container = init_container(settings)
            await startup_container(container)
            assert isinstance(container.checkpointer, AsyncPostgresSaver)
            assert container.intent_router is not None
            assert container.knowledge_sources is not None
            assert container.conversation_manager is not None
            cm = container.conversation_manager
            intent_router = container.intent_router

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=_build_app(container)),
                base_url="http://testserver",
            ) as client:
                try:
                    # 1. KB ingestion (ready)
                    source_submitted = True
                    await _ingest_returns_policy(
                        client,
                        ws=ws,
                        agent_id=agent_id,
                        source_id=source_id,
                        backend_url=backend_url,
                        headers=headers,
                    )
                    print(f"[PASS] 1. KB ingestion ready (source_id={source_id})", flush=True)

                    # 2. Pure greeting (greeting)
                    _, greet_events = await _post_turn(
                        client,
                        container,
                        mock_app,
                        ws=ws,
                        conv="conv-greet",
                        agent_id=agent_id,
                        content="Hello there!",
                        backend_token=backend_token,
                    )
                    greet_types = {e.type for e in greet_events}
                    assert EventType.MESSAGE_FINAL in greet_types
                    assert EventType.RETRIEVAL_COMPLETED not in greet_types
                    assert EventType.PLAN_CREATED not in greet_types
                    assert EventType.TOOL_STARTED not in greet_types
                    greet_state = (
                        await container.graph.aget_state(make_thread_config(ws, "conv-greet"))
                    ).values
                    assert greet_state["route"] == "greeting"
                    assert greet_state.get("prompt_versions", {}).get("router", "").startswith(
                        "sha256:"
                    )
                    print("[PASS] 2. Pure greeting routed with sha256 prompt version", flush=True)

                    # 3. Grounded RAG policy question (question)
                    _, rag_events = await _post_turn(
                        client,
                        container,
                        mock_app,
                        ws=ws,
                        conv="conv-rag",
                        agent_id=agent_id,
                        content=(
                            "What is your return window and how many business days do "
                            "refunds take?"
                        ),
                        backend_token=backend_token,
                    )
                    rag_types = {e.type for e in rag_events}
                    assert EventType.RETRIEVAL_COMPLETED in rag_types
                    assert EventType.PLAN_CREATED not in rag_types
                    rag_final = next(e for e in rag_events if e.type is EventType.MESSAGE_FINAL)
                    assert rag_final.data.get("citations"), f"Missing citations: {rag_final.data}"
                    rag_state = (
                        await container.graph.aget_state(make_thread_config(ws, "conv-rag"))
                    ).values
                    assert rag_state["route"] == "question"
                    print("[PASS] 3. Grounded RAG policy question cited ingested doc", flush=True)

                    # 4. Arabic dialect tool task (task)
                    _, task_events = await _post_turn(
                        client,
                        container,
                        mock_app,
                        ws=ws,
                        conv="conv-task",
                        agent_id=agent_id,
                        content="لو سمحت شوفلي الأوردر بتاعي رقم #1042 اتأخر ليه",
                        backend_token=backend_token,
                        locale="ar",
                        tools=lookup_tool,
                    )
                    task_types = {e.type for e in task_events}
                    assert {
                        EventType.PLAN_CREATED,
                        EventType.TOOL_STARTED,
                        EventType.TOOL_COMPLETED,
                        EventType.MESSAGE_FINAL,
                    } <= task_types
                    task_final = next(e for e in task_events if e.type is EventType.MESSAGE_FINAL)
                    task_text = str(task_final.data.get("text", ""))
                    assert "1042" in task_text or "١٠٤٢" in task_text, task_text
                    assert any(
                        c["workspace_id"] == ws
                        and c["conversationId"] == "conv-task"
                        and c["toolId"] == "lookup_order"
                        for c in mock_app.state.mock_backend.tool_calls
                    )
                    task_state = (
                        await container.graph.aget_state(make_thread_config(ws, "conv-task"))
                    ).values
                    assert task_state["route"] == "task"
                    print("[PASS] 4. Arabic dialect task triggered lookup_order", flush=True)

                    # 5. Multi-turn follow-up ("#1042")
                    _, mt1_events = await _post_turn(
                        client,
                        container,
                        mock_app,
                        ws=ws,
                        conv="conv-multi",
                        agent_id=agent_id,
                        content="Can you check an order for me?",
                        backend_token=backend_token,
                        tools=lookup_tool,
                    )
                    assert any(e.type is EventType.MESSAGE_FINAL for e in mt1_events)
                    assert not any(e.type is EventType.TOOL_STARTED for e in mt1_events)
                    assert not any(
                        c["conversationId"] == "conv-multi"
                        for c in mock_app.state.mock_backend.tool_calls
                    )

                    _, mt2_events = await _post_turn(
                        client,
                        container,
                        mock_app,
                        ws=ws,
                        conv="conv-multi",
                        agent_id=agent_id,
                        content="#1042",
                        backend_token=backend_token,
                        tools=lookup_tool,
                    )
                    mt2_types = {e.type for e in mt2_events}
                    assert EventType.TOOL_STARTED in mt2_types
                    assert EventType.TOOL_COMPLETED in mt2_types
                    mt2_final = next(e for e in mt2_events if e.type is EventType.MESSAGE_FINAL)
                    mt2_text = str(mt2_final.data.get("text", ""))
                    assert "1042" in mt2_text or "TRK8812" in mt2_text, mt2_text
                    assert any(
                        c["workspace_id"] == ws
                        and c["conversationId"] == "conv-multi"
                        and c["toolId"] == "lookup_order"
                        for c in mock_app.state.mock_backend.tool_calls
                    )
                    mt2_state = (
                        await container.graph.aget_state(make_thread_config(ws, "conv-multi"))
                    ).values
                    assert mt2_state["route"] == "task"
                    print("[PASS] 5. Multi-turn '#1042' follow-up executed tool", flush=True)

                    # 6. Natural paraphrased human handoff (assistance_requested)
                    _, assist_events = await _post_turn(
                        client,
                        container,
                        mock_app,
                        ws=ws,
                        conv="conv-assist",
                        agent_id=agent_id,
                        content="I'd rather chat with a real person from your team.",
                        backend_token=backend_token,
                    )
                    assist_types = [e.type for e in assist_events]
                    assert EventType.HANDOFF_REQUESTED in assist_types
                    assert EventType.MESSAGE_FINAL in assist_types
                    assert assist_types.index(EventType.HANDOFF_REQUESTED) < assist_types.index(
                        EventType.MESSAGE_FINAL
                    )
                    handoff_ev = next(
                        e for e in assist_events if e.type is EventType.HANDOFF_REQUESTED
                    )
                    assert handoff_ev.data.get("reason") == "assistance_requested"
                    assist_thread = await cm.get_thread(ctx, "conv-assist")
                    assert assist_thread is not None
                    assert assist_thread.mode is ConversationMode.ASSISTANCE_REQUESTED
                    print("[PASS] 6. Paraphrased handoff transitioned conversation", flush=True)

                    # 7. human_control zero-LLM silence
                    mode_resp = await client.post(
                        f"/workspaces/{ws}/conversations/conv-silent/mode",
                        headers=headers,
                        json={"mode": "human_control", "actor": "agent_omar"},
                    )
                    assert mode_resp.status_code == 200, mode_resp.text

                    classify_calls = 0
                    orig_classify = intent_router.classify

                    async def _counting_classify(request: RouterRequest) -> RouterResult:
                        nonlocal classify_calls
                        classify_calls += 1
                        return await orig_classify(request)

                    with patch.object(intent_router, "classify", side_effect=_counting_classify):
                        _, silent_events = await _post_turn(
                            client,
                            container,
                            mock_app,
                            ws=ws,
                            conv="conv-silent",
                            agent_id=agent_id,
                            content="Where is my order #1042?",
                            backend_token=backend_token,
                            tools=lookup_tool,
                        )
                    silent_types = {e.type for e in silent_events}
                    assert EventType.MESSAGE_FINAL not in silent_types
                    assert EventType.MESSAGE_DELTA not in silent_types
                    assert EventType.RETRIEVAL_COMPLETED not in silent_types
                    assert EventType.TOOL_STARTED not in silent_types
                    assert classify_calls == 0, f"Expected 0 router calls, got {classify_calls}"
                    print("[PASS] 7. human_control executed zero router LLM calls", flush=True)

                    # 8. Timeout fallback
                    class _SlowLLMProvider:
                        def __init__(self, inner: LiteLLMProvider) -> None:
                            self._inner = inner
                            self.capabilities = inner.capabilities

                        async def complete(self, req: LLMRequest) -> LLMResponse:
                            await asyncio.sleep(1.0)
                            return await self._inner.complete(req)

                        def stream(self, req: LLMRequest) -> AsyncIterator[LLMChunk]:
                            return self._inner.stream(req)

                    timeout_router = LLMIntentRouter(
                        _SlowLLMProvider(LiteLLMProvider(**settings.llm.to_litellm_config())),
                        FilePromptStore(ROOT / "prompts"),
                        model=settings.router.model,
                        timeout_seconds=0.05,
                        max_tokens=settings.router.max_tokens,
                        retry_on_transient=False,
                    )
                    timeout_result = await timeout_router.classify(
                        RouterRequest(
                            workspace_id=ws,
                            agent_id=agent_id,
                            conversation_id="conv-timeout",
                            locale="en",
                            user_message="Where is my order #1042?",
                        )
                    )
                    assert timeout_result.source == "fallback"
                    assert timeout_result.fallback_reason == "router_timeout"
                    assert timeout_result.intent == "task"
                    print("[PASS] 8. Timeout fallback returned deterministic task", flush=True)
                finally:
                    if source_submitted:
                        try:
                            del_resp = await client.delete(
                                f"/workspaces/{ws}/knowledge-sources/{source_id}",
                                headers=headers,
                            )
                        except Exception as exc:
                            print(
                                f"[WARN] Cleanup delete failed for source_id={source_id}: "
                                f"{type(exc).__name__}",
                                flush=True,
                            )
                        else:
                            if del_resp.status_code not in {204, 404}:
                                print(
                                    f"[WARN] Cleanup delete returned unexpected status "
                                    f"{del_resp.status_code} for source_id={source_id}",
                                    flush=True,
                                )
    finally:
        await _shutdown_container(container)
        await _cleanup_workspace(dsn, ws)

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
from collections import Counter, namedtuple
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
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
_BenchmarkRow = namedtuple("_BenchmarkRow", (
    "case_id", "language", "category", "expected", "llm_predicted",
    "baseline_predicted", "source", "fallback_reason", "prompt_version", "latency_ms"))

def _require_llm_env() -> tuple[str, str, str]:
    api_key = os.environ.get("LLM__API_KEY", "").strip()
    low = api_key.casefold()
    if (
        not low or low in _PLACEHOLDERS or "placeholder" in low
        or low.startswith(("your_", "replace_", "${", "<")) or low.endswith(">")):
        pytest.skip("LLM__API_KEY is missing or is a placeholder")
    d = Settings(_env_file=None).llm
    return (
        os.environ.get("LLM__PROVIDER", "").strip() or d.provider or "groq",
        os.environ.get("LLM__MODEL", "").strip() or d.model or "openai/gpt-oss-20b", api_key)

def _require_env(var_name: str) -> str:
    val = os.environ.get(var_name, "").strip()
    if not val:
        pytest.skip(f"{var_name} is not set")
    return val

def _resolve_auth_tokens() -> tuple[str, str]:
    return (
        os.environ.get("AUTH__AI_IDENTITY_TOKEN", "").strip() or _DEFAULT_AI_TOKEN,
        os.environ.get("AUTH__BACKEND_IDENTITY_TOKEN", "").strip() or _DEFAULT_BACKEND_TOKEN)

def _safe_url_host(url: str) -> str:
    try:
        p = urlsplit(url)
    except ValueError:
        return "<invalid-url>"
    if not p.scheme or not p.hostname:
        return "<redacted-url>"
    return f"{p.scheme}://{p.hostname}{f':{p.port}' if p.port else ''}"

async def _probe_postgres(dsn: str) -> None:
    p, pool = urlsplit(dsn), None
    try:
        _, writer = await asyncio.wait_for(
            asyncio.open_connection(p.hostname or "localhost", p.port or 5432), timeout=1.0)
        writer.close()
        await writer.wait_closed()
        pool = PostgresPool(PostgresConfig(
            dsn=dsn, min_size=1, max_size=1, connect_timeout=2.0, pool_timeout=2.0))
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
            (await client.get("/health")).raise_for_status()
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
    app = create_app(MockBackendConfig(
        ai_identity_token=ai_token, backend_identity_token=backend_token))
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    port = int(sock.getsockname()[1])
    cfg = uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="error", access_log=False, lifespan="off")
    server = uvicorn.Server(cfg)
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
    for r in (messages_router, events_router, jobs_router,
              conversations_router, knowledge_sources_router, approvals_router):
        app.include_router(r)
    app.state.container = container
    for a in ("graph", "embedding", "vector_store", "connector", "knowledge_sources", "postgres"):
        setattr(app.state, a, getattr(container, a))
    return app

async def _shutdown_container(container: Container | None) -> None:
    if container is None:
        return
    for fn in (container.message_service.shutdown, container.event_bus.close):
        try:
            await fn()
        except Exception:
            pass
    for adapter in (container.knowledge_sources, container.embedding, container.vector_store,
                    container.connector, container.catalog_source, container.event_sender):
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
    ws_tables = (
        "conversation_jobs", "conversations", "jobs", "knowledge_sources", "idempotency_ledger")
    cp_tables = ("checkpoint_writes", "checkpoint_blobs", "checkpoints")
    try:
        await pool.open()
        async with pool.connection() as conn, conn.cursor() as cur:
            deletes = [(t, "workspace_id = %s", workspace_id) for t in ws_tables] + [
                (t, "thread_id LIKE %s", f"{workspace_id}:%") for t in cp_tables]
            for table, where, param in deletes:
                try:
                    async with conn.transaction():
                        await cur.execute(f"DELETE FROM {table} WHERE {where}", (param,))
                except psycopg.errors.UndefinedTable:
                    pass
    finally:
        await pool.close()

async def _wait_for(timeout: float, interval: float, probe: Any, msg: str) -> Any:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        res = await probe()
        if res:
            return res
        await asyncio.sleep(interval)
    raise AssertionError(msg)

async def _post_turn(
    client: httpx.AsyncClient, container: Container, mock_app: FastAPI, *,
    ws: str, conv: str, agent_id: str, content: str, backend_token: str,
    locale: str = "en", tools: list[dict[str, Any]] | None = None,
) -> tuple[str, list[EventEnvelope]]:
    headers = {"Authorization": f"Bearer {backend_token}"}
    after_seq = int(container.event_bus._seq.get((ws, conv), 0))
    events: list[EventEnvelope] = []
    async def _collect() -> None:
        stream = container.event_bus.subscribe(
            ws, conv, after_seq=after_seq, keepalive_seconds=0.05)
        async with aclosing(stream) as sub:
            async for env in sub:
                if env is not None:
                    events.append(env)
    task = asyncio.create_task(_collect())
    await asyncio.sleep(0)
    try:
        body = {
            "agent_id": agent_id, "channel": "widget", "content": content, "locale": locale,
            "sender": {"id": "cus_sara_1042", "name": "Sara Ali"},
            "agent_config": {
                "name": "Dar Nour Concierge",
                "instructions": {
                    "role": (
                        "You are a customer support assistant for Dar Nour. Use lookup_order "
                        "whenever an order number is provided to check its status or delay. If the "
                        "customer asks to check an order without giving an order number, ask them "
                        "for the order number."),
                    "language_constraints": "Reply clearly in the customer's language.",
                    "response_format": (
                        "Include exact order numbers and tracking numbers when available.")},
                "tools": tools or []}}
        resp = await client.post(
            f"/workspaces/{ws}/conversations/{conv}/messages",
            headers={**headers, "Idempotency-Key": f"idem-r47-{uuid.uuid4().hex}"}, json=body)
        assert resp.status_code == 202, resp.text
        job_id = resp.json()["job_id"]
        assert str(UUID(job_id)) == job_id
        async def _job_done() -> bool:
            poll = await client.get(f"/workspaces/{ws}/jobs/{job_id}", headers=headers)
            assert poll.status_code == 200, poll.text
            st = poll.json()["status"]
            if st in {JobStatus.DONE.value, JobStatus.FAILED.value}:
                assert st == JobStatus.DONE.value, f"Job {job_id} ended with {st}"
                return True
            return False
        async def _webhook_seen() -> bool:
            return any(
                str(h.get("workspace_id")) == ws and str(h.get("job_id")) == job_id
                and h.get("sub_agent_id") == "customer_support"
                and h.get("data") == {"status": "done"}
                for h in mock_app.state.mock_backend.list_webhooks("job.completed"))
        await _wait_for(60.0, 0.1, _job_done, f"Job {job_id} timed out")
        await _wait_for(5.0, 0.05, _webhook_seen, f"Missing job.completed webhook for {job_id}")
        await asyncio.sleep(0.05)
        return job_id, [e for e in events if e.job_id == job_id]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

def _percentile_ms(samples: list[float], fraction: float) -> float:
    ordered = sorted(samples)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))]

def _format_slice_line(label: str, rows: list[_BenchmarkRow]) -> str:
    n = len(rows)
    llm_ok = sum(r.llm_predicted == r.expected for r in rows)
    base_ok = sum(r.baseline_predicted == r.expected for r in rows)
    lp, bp = (100.0 * llm_ok / n if n else 0.0), (100.0 * base_ok / n if n else 0.0)
    return (f"  {label:<26} router_v1={llm_ok:2d}/{n:<2d} ({lp:5.1f}%)  "
            f"p1={base_ok:2d}/{n:<2d} ({bp:5.1f}%)")

def _print_benchmark_report(rows: list[_BenchmarkRow]) -> None:
    lats, fbs = [r.latency_ms for r in rows], [r for r in rows if r.source == "fallback"]
    mis = [r for r in rows if r.llm_predicted != r.expected]
    reasons = Counter(r.fallback_reason or "unknown" for r in fbs)
    def fmt(r: _BenchmarkRow, src: bool = False) -> str:
        s = f"source={r.source} " if src else ""
        return (f"  - id={r.case_id} lang={r.language} category={r.category} expected={r.expected} "
                f"predicted={r.llm_predicted} {s}fallback_reason={r.fallback_reason}")
    lines = [
        "", "=== LIVE ROUTER V1 BENCHMARK REPORT ===", _format_slice_line("OVERALL", rows),
        "By language:", *[_format_slice_line(lg, [r for r in rows if r.language == lg])
                          for lg in _LANGUAGES],
        "By expected intent:", *[_format_slice_line(i, [r for r in rows if r.expected == i])
                                 for i in _INTENTS],
        "By category:", *[_format_slice_line(c, [r for r in rows if r.category == c])
                          for c in sorted({r.category for r in rows})],
        f"Fallbacks: {len(fbs)}/{len(rows)} breakdown={dict(reasons)}",
        f"Latency ms: p50={_percentile_ms(lats, 0.50):.1f} "
        f"p95={_percentile_ms(lats, 0.95):.1f} max={max(lats):.1f}",
        *([f"Fallback rows ({len(fbs)}):", *[fmt(r) for r in fbs]] if fbs
          else ["Fallback rows: none"]),
        *([f"Misclassified ({len(mis)}):", *[fmt(r, True) for r in mis]] if mis
          else ["Misclassified: none"])]
    print("\n".join(lines), flush=True)

@pytest.mark.asyncio
async def test_live_router_v1_benchmark_accuracy_90_percent() -> None:
    _require_llm_env()
    cases: list[dict[str, Any]] = json.loads(_BENCHMARK_PATH.read_text(encoding="utf-8"))
    assert len(cases) == 66, f"Expected 66 benchmark cases, got {len(cases)}"
    s = Settings(_env_file=None)
    router_svc = LLMIntentRouter(
        LiteLLMProvider(**s.llm.to_litellm_config()), FilePromptStore(ROOT / "prompts"),
        model=s.router.model, timeout_seconds=max(s.router.timeout_seconds, 10.0),
        max_tokens=s.router.max_tokens, max_history_messages=s.router.max_history_messages,
        max_message_chars=s.router.max_message_chars,
        max_history_message_chars=s.router.max_history_message_chars,
        retry_on_transient=s.router.retry_on_transient)
    sem = asyncio.Semaphore(4)
    async def _eval(item: dict[str, Any]) -> _BenchmarkRow:
        hist = tuple(RouterMessage(role=t["role"], content=t["content"])
                     for t in item.get("history", ()))
        req = RouterRequest(
            workspace_id="ws-router-v1-bench", agent_id="101",
            conversation_id=f"bench-{item['id']}", locale=item["language"],
            user_message=item["message"], history=hist)
        async with sem:
            t0 = time.perf_counter()
            res = await router_svc.classify(req)
            ms = (time.perf_counter() - t0) * 1000.0
        return _BenchmarkRow(
            item["id"], item["language"], item["category"], item["expected_intent"],
            res.intent, classify_intent_deterministic(item["message"]), res.source,
            res.fallback_reason, res.prompt_versions.get("router", ""), ms)
    rows = list(await asyncio.gather(*(_eval(item) for item in cases)))
    _print_benchmark_report(rows)
    for r in rows:
        if r.source == "llm":
            assert r.prompt_version.startswith("sha256:"), (
                f"Expected sha256 prompt version for {r.case_id}, got {r.prompt_version!r}")
    correct = sum(r.llm_predicted == r.expected for r in rows)
    acc, fbs = correct / len(rows), [r for r in rows if r.source == "fallback"]
    assert acc >= 0.90, f"Router v1 accuracy {correct}/{len(rows)} ({acc:.1%}) < 90%"
    assert len(fbs) == 0, "Unexpected LLM fallbacks during benchmark: " + ", ".join(
        f"{r.case_id}:{r.fallback_reason}" for r in fbs)

async def _ingest_returns_policy(
    client: httpx.AsyncClient, *, ws: str, agent_id: str, source_id: int,
    backend_url: str, headers: dict[str, str]) -> None:
    payload = {
        "source_id": source_id, "agent_id": agent_id, "type": "txt",
        "ref": f"{backend_url}/files/en/returns-refunds.txt", "name": "Returns & Refunds Policy"}
    resp = await client.post(f"/workspaces/{ws}/knowledge-sources", headers=headers, json=payload)
    assert resp.status_code == 202, resp.text
    url = f"/workspaces/{ws}/knowledge-sources/{source_id}"
    async def _ready() -> bool:
        st_resp = await client.get(url, headers=headers)
        assert st_resp.status_code == 200, st_resp.text
        body = st_resp.json()
        if body["status"] == "ready":
            assert body["chunks"] > 0 and body["error"] is None
            return True
        if body["status"] == "failed":
            raise AssertionError(f"Ingestion failed for source {source_id}: {body['error']}")
        return False
    await _wait_for(60.0, 0.2, _ready, f"Ingestion timed out for source {source_id}")

@pytest.mark.asyncio
async def test_live_router_v1_full_stack_e2e() -> None:
    provider, model, api_key = _require_llm_env()
    dsn, emb_url, vec_url = (
        _require_env("DATABASE__URL"), _require_env("EMBEDDING__URL"), _require_env("VECTOR__URL"))
    vec_key = os.environ.get("VECTOR__API_KEY", "").strip() or None
    router_model = os.environ.get("ROUTER__MODEL", "").strip() or None
    ai_token, backend_token = _resolve_auth_tokens()
    await _probe_postgres(dsn)
    await _probe_tei(emb_url)
    await _probe_qdrant(vec_url, vec_key)
    ws, agent_id = f"ws-router47-{uuid.uuid4().hex[:8]}", "101"
    source_id = int(uuid.uuid4().int % 1_000_000_000) + 1000
    ctx, headers = WorkspaceContext(workspace_id=ws), {"Authorization": f"Bearer {backend_token}"}
    router_timeout = min(max(Settings(_env_file=None).router.timeout_seconds, 10.0), 30.0)
    lookup_tool = [{"tool_id": "lookup_order", "requires_approval": False}]
    container: Container | None = None
    source_submitted = False
    try:
        async with _mock_backend(ai_token=ai_token, backend_token=backend_token) as (
            mock_app, backend_url):
            v_cfg: dict[str, Any] = {"url": vec_url, **({"api_key": vec_key} if vec_key else {})}
            settings = Settings(
                _env_file=None, database={"url": dsn, "checkpointer_backend": "postgres"},
                embedding={"url": emb_url}, vector=v_cfg, backend={"url": backend_url},
                llm={"provider": provider, "model": model, "api_key": api_key, "tools": True},
                router={"enabled": True, "model": router_model, "timeout_seconds": router_timeout},
                auth={"ai_identity_token": ai_token, "backend_identity_token": backend_token},
                ingestion={"fetch": {
                    "require_https": False, "allowed_hosts": ["127.0.0.1"],
                    "allow_private_hosts": ["127.0.0.1"]}})
            container = init_container(settings)
            await startup_container(container)
            assert isinstance(container.checkpointer, AsyncPostgresSaver)
            assert container.intent_router and container.knowledge_sources
            assert container.conversation_manager
            cm, intent_router = container.conversation_manager, container.intent_router
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=_build_app(container)),
                base_url="http://testserver") as client:
                async def post(conv: str, content: str, *, locale: str = "en",
                               tools: list[dict[str, Any]] | None = None) -> list[EventEnvelope]:
                    _, evs = await _post_turn(
                        client, container, mock_app, ws=ws, conv=conv, agent_id=agent_id,
                        content=content, backend_token=backend_token, locale=locale, tools=tools)
                    return evs
                async def state_of(conv: str) -> dict[str, Any]:
                    return (await container.graph.aget_state(make_thread_config(ws, conv))).values
                def has_lookup(conv: str) -> bool:
                    return any(c["workspace_id"] == ws and c["conversationId"] == conv
                               and c["toolId"] == "lookup_order"
                               for c in mock_app.state.mock_backend.tool_calls)
                def final_of(evs: list[EventEnvelope]) -> EventEnvelope:
                    return next(e for e in evs if e.type is EventType.MESSAGE_FINAL)
                try:
                    # 1. KB ingestion (ready)
                    source_submitted = True
                    await _ingest_returns_policy(
                        client, ws=ws, agent_id=agent_id, source_id=source_id,
                        backend_url=backend_url, headers=headers)
                    print(f"[PASS] 1. KB ingestion ready (source_id={source_id})", flush=True)
                    # 2. Pure greeting (greeting)
                    g_t = {e.type for e in await post("conv-greet", "Hello there!")}
                    assert EventType.MESSAGE_FINAL in g_t and not g_t & {
                        EventType.RETRIEVAL_COMPLETED, EventType.PLAN_CREATED,
                        EventType.TOOL_STARTED}
                    g_st = await state_of("conv-greet")
                    assert g_st["route"] == "greeting"
                    assert g_st.get("prompt_versions", {}).get("router", "").startswith("sha256:")
                    print("[PASS] 2. Pure greeting routed with sha256 prompt version", flush=True)
                    # 3. Grounded RAG policy question (question)
                    rag_ev = await post(
                        "conv-rag",
                        "What is your return window and how many business days do refunds take?")
                    rag_t = {e.type for e in rag_ev}
                    assert EventType.RETRIEVAL_COMPLETED in rag_t
                    assert EventType.PLAN_CREATED not in rag_t
                    rag_final = final_of(rag_ev)
                    assert rag_final.data.get("citations"), f"Missing citations: {rag_final.data}"
                    assert (await state_of("conv-rag"))["route"] == "question"
                    print("[PASS] 3. Grounded RAG policy question cited ingested doc", flush=True)
                    # 4. Arabic dialect tool task (task)
                    t_ev = await post(
                        "conv-task", "لو سمحت شوفلي الأوردر بتاعي رقم #1042 اتأخر ليه",
                        locale="ar", tools=lookup_tool)
                    assert {EventType.PLAN_CREATED, EventType.TOOL_STARTED,
                            EventType.TOOL_COMPLETED, EventType.MESSAGE_FINAL} <= {
                        e.type for e in t_ev}
                    t_txt = str(final_of(t_ev).data.get("text", ""))
                    assert "1042" in t_txt or "١٠٤٢" in t_txt, t_txt
                    assert has_lookup("conv-task")
                    assert (await state_of("conv-task"))["route"] == "task"
                    print("[PASS] 4. Arabic dialect task triggered lookup_order", flush=True)
                    # 5. Multi-turn follow-up ("#1042")
                    mt1 = await post(
                        "conv-multi", "Can you check an order for me?", tools=lookup_tool)
                    assert any(e.type is EventType.MESSAGE_FINAL for e in mt1)
                    assert not any(e.type is EventType.TOOL_STARTED for e in mt1)
                    assert not any(c["conversationId"] == "conv-multi"
                                   for c in mock_app.state.mock_backend.tool_calls)
                    mt2 = await post("conv-multi", "#1042", tools=lookup_tool)
                    assert {EventType.TOOL_STARTED, EventType.TOOL_COMPLETED} <= {
                        e.type for e in mt2}
                    mt2_txt = str(final_of(mt2).data.get("text", ""))
                    assert "1042" in mt2_txt or "TRK8812" in mt2_txt, mt2_txt
                    assert has_lookup("conv-multi")
                    assert (await state_of("conv-multi"))["route"] == "task"
                    print("[PASS] 5. Multi-turn '#1042' follow-up executed tool", flush=True)
                    # 6. Natural paraphrased human handoff (assistance_requested)
                    a_ev = await post(
                        "conv-assist", "I'd rather chat with a real person from your team.")
                    a_t = [e.type for e in a_ev]
                    h_idx = a_t.index(EventType.HANDOFF_REQUESTED)
                    assert h_idx < a_t.index(EventType.MESSAGE_FINAL)
                    handoff = next(e for e in a_ev if e.type is EventType.HANDOFF_REQUESTED)
                    assert handoff.data.get("reason") == "assistance_requested"
                    thread = await cm.get_thread(ctx, "conv-assist")
                    assert thread is not None
                    assert thread.mode is ConversationMode.ASSISTANCE_REQUESTED
                    print("[PASS] 6. Paraphrased handoff transitioned conversation", flush=True)
                    # 7. human_control zero-LLM silence
                    m_resp = await client.post(
                        f"/workspaces/{ws}/conversations/conv-silent/mode",
                        headers=headers, json={"mode": "human_control", "actor": "agent_omar"})
                    assert m_resp.status_code == 200, m_resp.text
                    classify_calls, orig_classify = 0, intent_router.classify
                    async def _counting_classify(request: RouterRequest) -> RouterResult:
                        nonlocal classify_calls
                        classify_calls += 1
                        return await orig_classify(request)
                    with patch.object(intent_router, "classify", side_effect=_counting_classify):
                        s_ev = await post(
                            "conv-silent", "Where is my order #1042?", tools=lookup_tool)
                    assert not {e.type for e in s_ev} & {
                        EventType.MESSAGE_FINAL, EventType.MESSAGE_DELTA,
                        EventType.RETRIEVAL_COMPLETED, EventType.TOOL_STARTED}
                    assert classify_calls == 0, f"Expected 0 router calls, got {classify_calls}"
                    print("[PASS] 7. human_control executed zero router LLM calls", flush=True)
                    # 8. Timeout fallback
                    class _SlowLLMProvider:
                        def __init__(self, inner: LiteLLMProvider) -> None:
                            self._inner, self.capabilities = inner, inner.capabilities
                        async def complete(self, req: LLMRequest) -> LLMResponse:
                            await asyncio.sleep(1.0)
                            return await self._inner.complete(req)
                        def stream(self, req: LLMRequest) -> AsyncIterator[LLMChunk]:
                            return self._inner.stream(req)
                    timeout_router = LLMIntentRouter(
                        _SlowLLMProvider(LiteLLMProvider(**settings.llm.to_litellm_config())),
                        FilePromptStore(ROOT / "prompts"), model=settings.router.model,
                        timeout_seconds=0.05, max_tokens=settings.router.max_tokens,
                        retry_on_transient=False)
                    res = await timeout_router.classify(RouterRequest(
                        workspace_id=ws, agent_id=agent_id, conversation_id="conv-timeout",
                        locale="en", user_message="Where is my order #1042?"))
                    assert res.source == "fallback" and res.fallback_reason == "router_timeout"
                    assert res.intent == "task"
                    print("[PASS] 8. Timeout fallback returned deterministic task", flush=True)
                finally:
                    if source_submitted:
                        try:
                            d = await client.delete(
                                f"/workspaces/{ws}/knowledge-sources/{source_id}", headers=headers)
                        except Exception as exc:
                            print(f"[WARN] Cleanup delete failed for source_id={source_id}: "
                                  f"{type(exc).__name__}", flush=True)
                        else:
                            if d.status_code not in {204, 404}:
                                print(f"[WARN] Cleanup delete returned unexpected status "
                                      f"{d.status_code} for source_id={source_id}", flush=True)
    finally:
        await _shutdown_container(container)
        await _cleanup_workspace(dsn, ws)

"""Live Postgres and Qdrant-adapter tests for Task 3.11."""

from __future__ import annotations

import asyncio
import os
import re
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import psycopg
import pytest
from psycopg.rows import dict_row
from qdrant_client import AsyncQdrantClient, models

import felops.api.main as main_module
import felops.app.container as container_module
from felops.adapters.ingestion import FixedSizeChunker, LocalFileImageStore
from felops.adapters.postgres import (
    PostgresConfig,
    PostgresJobRepository,
    PostgresKnowledgeSourceRepository,
    PostgresPool,
    applied_migrations,
    redact_dsn,
    run_migrations,
)
from felops.adapters.vector import QdrantConfig, QdrantVectorStore
from felops.app.settings import Settings
from felops.domain.ingestion import ChunkingConfig, SourceType
from felops.services.ingestion import IngestionPipeline
from felops.services.knowledge_sources import KnowledgeSourceService
from tests.fakes.knowledge_source_contract import (
    assert_add_returns_existing_unchanged_without_overwriting,
    assert_begin_attempt_preserves_dedupe_fields_and_clears_status,
    assert_finish_attempt_is_job_id_fenced_and_validated,
    assert_get_and_delete_are_workspace_scoped,
    assert_list_for_agent_filters_workspace_and_agent_in_stable_order,
)
from tests.fakes.knowledge_sources import RecordingSender
from tests.fakes.retrieval import FakeEmbeddingModel

ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_POSTGRES_DSN = "postgresql://felops:felops_dev@localhost:5432/felops"
_EXPORT_PREFIX = re.compile(r"^export\s+(.*)$")
_POSTGRES_PROBE_CACHE: dict[str, str | None] = {}

pytestmark = pytest.mark.live


def _resolve_postgres_dsn() -> str:
    env_file = ROOT / ".env"
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            match = _EXPORT_PREFIX.match(line)
            if match is not None:
                line = match.group(1)
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'").split("#", 1)[0].strip()
            if key and value:
                os.environ.setdefault(key, value)
    nested = os.getenv("DATABASE__URL", "").strip()
    return nested or _DEFAULT_POSTGRES_DSN


async def _probe_postgres(dsn: str) -> None:
    if dsn in _POSTGRES_PROBE_CACHE:
        cached = _POSTGRES_PROBE_CACHE[dsn]
        if cached is not None:
            pytest.skip(cached)
        return
    host = "localhost"
    port = 5432
    try:
        from urllib.parse import urlsplit

        parsed = urlsplit(dsn)
        host = parsed.hostname or host
        port = parsed.port or port
    except ValueError:
        pass
    try:
        _, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), timeout=0.5
        )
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
            for table in ("knowledge_sources", "jobs"):
                try:
                    await cur.execute(
                        f"DELETE FROM {table} WHERE workspace_id = ANY(%s)",
                        (unique_ws,),
                    )
                except psycopg.errors.UndefinedTable:
                    pass
    finally:
        await pool.close()


class _FlakyTextFetcher:
    async def fetch(self, ref: str) -> bytes:
        if "fail" in ref:
            raise OSError("simulated fetch failure")
        return ref.encode("utf-8")


@pytest.mark.asyncio
async def test_postgres_knowledge_source_repository_contract_live() -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)
    pool: PostgresPool | None = None
    workspaces: list[str] = []

    def _ws() -> str:
        ws = f"ws-live-ks-{uuid.uuid4().hex[:12]}"
        workspaces.append(ws)
        return ws

    try:
        pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=2, max_size=4))
        await pool.open()
        await run_migrations(pool)
        assert await run_migrations(pool) == []
        applied = {row["version"]: row["name"] for row in await applied_migrations(pool)}
        assert applied.get(3) == "idempotency_ledger"
        assert applied.get(4) == "knowledge_sources"

        repo = PostgresKnowledgeSourceRepository(pool)
        checks = [
            assert_add_returns_existing_unchanged_without_overwriting,
            assert_get_and_delete_are_workspace_scoped,
            assert_begin_attempt_preserves_dedupe_fields_and_clears_status,
            assert_finish_attempt_is_job_id_fenced_and_validated,
            assert_list_for_agent_filters_workspace_and_agent_in_stable_order,
        ]
        for check in checks:
            await check(repo, _ws)
    finally:
        if pool is not None:
            await pool.close()
        await _cleanup_workspaces(dsn, workspaces)


@pytest.mark.asyncio
async def test_postgres_backed_service_lifecycle_restart_delete_and_purge_live(
    tmp_path: Path,
) -> None:
    dsn = _resolve_postgres_dsn()
    await _probe_postgres(dsn)
    workspace_id = f"ws-live-ks-flow-{uuid.uuid4().hex[:12]}"
    pool: PostgresPool | None = None
    service: KnowledgeSourceService | None = None
    service_after_restart: KnowledgeSourceService | None = None
    store: QdrantVectorStore | None = None
    client: AsyncQdrantClient | None = None
    try:
        pool = PostgresPool(PostgresConfig(dsn=dsn, min_size=2, max_size=6))
        await pool.open()
        await run_migrations(pool)

        client = AsyncQdrantClient(location=":memory:")
        collection = f"knowledge_sources_live_{uuid.uuid4().hex}"
        store = QdrantVectorStore(
            QdrantConfig(collection_name=collection),
            client=client,
        )
        image_store = LocalFileImageStore(tmp_path / "images")
        embedding = FakeEmbeddingModel(dim=16)
        pipeline = IngestionPipeline(
            embedding,
            store,
            text_fetcher=_FlakyTextFetcher(),
            chunker=FixedSizeChunker(ChunkingConfig(chunk_size=40, chunk_overlap=0)),
            image_store=image_store,
        )
        source_repo = PostgresKnowledgeSourceRepository(pool)
        job_repo = PostgresJobRepository(pool)
        service = KnowledgeSourceService(
            repository=source_repo,
            pipeline=pipeline,
            jobs=job_repo,
            vector_store=store,
            image_store=image_store,
        )

        # First attempt fails at fetch; extracted images are cleaned on retry.
        failed = await service.submit(
            workspace_id=workspace_id,
            agent_id="12",
            source_id="101",
            source_type=SourceType.TXT,
            name="policy.txt",
            ref="https://files.example/fail.txt",
        )
        failed = await _wait_final(service, workspace_id, failed.source_id)
        assert (failed.status.value, failed.error) == ("failed", "fetch_failed")

        await image_store.save(
            workspace_id=workspace_id,
            source_id="101",
            image_id="page-1",
            data=b"fake-png-bytes",
        )
        image_dir = tmp_path / "images" / workspace_id / "101"
        assert image_dir.is_dir()

        retried = await service.retry(
            workspace_id=workspace_id,
            source_id="101",
            ref="https://files.example/fresh.txt",
        )
        assert retried.status.value == "processing"
        assert not image_dir.exists()
        ready = await _wait_final(service, workspace_id, "101")
        assert ready.status.value == "ready"
        assert ready.chunks >= 1
        assert ready.content_hash is not None
        assert ready.index_fingerprint is not None
        assert ready.job_id == retried.job_id != failed.job_id

        hits = await _search_source(store, embedding, workspace_id, "12", "101")
        assert len(hits) == ready.chunks

        # Same source, same agent, same content -> dedupe without re-embedding.
        embeds_before = embedding.embed_documents_calls
        await service.submit(
            workspace_id=workspace_id,
            agent_id="12",
            source_id="101",
            source_type=SourceType.TXT,
            name="policy.txt",
            ref="https://files.example/fresh.txt",
        )
        deduped = await _wait_final(service, workspace_id, "101")
        assert deduped.status.value == "ready"
        assert deduped.chunks == ready.chunks
        assert embedding.embed_documents_calls == embeds_before
        hits_after = await _search_source(store, embedding, workspace_id, "12", "101")
        assert len(hits_after) == ready.chunks

        async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT job_type, status, conversation_id, request, error "
                "FROM jobs WHERE workspace_id = %s ORDER BY created_at ASC",
                (workspace_id,),
            )
            job_rows = await cur.fetchall()
        assert len(job_rows) == 3
        assert all(row["job_type"] == "ingest" for row in job_rows)
        assert all(row["conversation_id"] == "" for row in job_rows)
        assert [row["status"] for row in job_rows] == ["failed", "done", "done"]
        assert all("ref" not in row["request"] for row in job_rows)
        assert job_rows[0]["error"] == "fetch_failed"

        # Simulated service restart: a fresh service reads the durable status.
        await service.close()
        service = None
        source_repo_2 = PostgresKnowledgeSourceRepository(pool)
        job_repo_2 = PostgresJobRepository(pool)
        service_after_restart = KnowledgeSourceService(
            repository=source_repo_2,
            pipeline=pipeline,
            jobs=job_repo_2,
            vector_store=store,
            image_store=image_store,
        )
        reloaded = await service_after_restart.get(workspace_id, "101")
        assert reloaded is not None
        assert reloaded.status.value == "ready"
        assert reloaded.chunks == ready.chunks
        assert reloaded.job_id == deduped.job_id
        assert reloaded.error is None

        # Delete source: row, vector points, and images are cleaned up.
        await image_store.save(
            workspace_id=workspace_id,
            source_id="101",
            image_id="page-2",
            data=b"fake-png-bytes",
        )
        assert image_dir.is_dir()
        await service_after_restart.delete(workspace_id=workspace_id, source_id="101")
        assert await source_repo_2.get(workspace_id, "101") is None
        assert await _search_source(store, embedding, workspace_id, "12", "101") == []
        assert not image_dir.exists()
        await service_after_restart.delete(workspace_id=workspace_id, source_id="101")

        # Agent purge removes only that agent's remaining sources in this workspace.
        for source_id, agent_id, text in (
            ("102", "12", "Agent twelve source one"),
            ("103", "12", "Agent twelve source two"),
            ("104", "99", "Agent ninety nine source"),
        ):
            record = await service_after_restart.submit(
                workspace_id=workspace_id,
                agent_id=agent_id,
                source_id=source_id,
                source_type=SourceType.TEXT,
                name=f"{source_id}.txt",
                ref=text,
            )
            done = await _wait_final(service_after_restart, workspace_id, record.source_id)
            assert done.status.value == "ready"
        await image_store.save(
            workspace_id=workspace_id,
            source_id="102",
            image_id="purge-page",
            data=b"fake-png-bytes",
        )
        await service_after_restart.purge_agent(workspace_id=workspace_id, agent_id="12")
        assert await source_repo_2.get(workspace_id, "102") is None
        assert await source_repo_2.get(workspace_id, "103") is None
        assert await source_repo_2.get(workspace_id, "104") is not None
        assert not (tmp_path / "images" / workspace_id / "102").exists()
        assert await _search_source(store, embedding, workspace_id, "12", "102") == []
        assert await _search_source(store, embedding, workspace_id, "12", "103") == []
        assert await _search_source(store, embedding, workspace_id, "99", "104")
        await service_after_restart.purge_agent(workspace_id=workspace_id, agent_id="12")
    finally:
        if service is not None:
            await service.close()
        if service_after_restart is not None:
            await service_after_restart.close()
        if store is not None:
            await store.close()
        elif client is not None:
            await client.close()
        if pool is not None:
            await pool.close()
        await _cleanup_workspaces(dsn, [workspace_id])


async def _wait_final(service: KnowledgeSourceService, workspace_id: str, source_id: str):
    for _ in range(400):
        record = await service.get(workspace_id, source_id)
        if record is None:
            raise AssertionError("source disappeared")
        if record.status.value != "processing":
            return record
        await asyncio.sleep(0.01)
    raise AssertionError("source still processing")


async def _search_source(
    store: QdrantVectorStore,
    embedding: FakeEmbeddingModel,
    workspace_id: str,
    agent_id: str,
    source_id: str,
) -> list:
    from felops.domain.retrieval_types import HybridQuery
    from felops.domain.workspace import NameSpace

    ns = NameSpace(workspace_id=workspace_id, agent_id=agent_id, source_id=source_id)
    query_text = "content"
    query = HybridQuery(
        text=query_text,
        vector=await embedding.embed_query(query_text),
    )
    return await store.search(ns, query, k=100)


async def _probe_http_health(url: str, service_name: str) -> None:
    try:
        async with httpx.AsyncClient(timeout=2.0, trust_env=False) as client:
            response = await client.get(url)
    except Exception as exc:  # pragma: no cover - external service availability
        pytest.skip(f"{service_name} is not reachable at {url}: {type(exc).__name__}")
    if response.status_code != 200:
        pytest.skip(f"{service_name} health check returned {response.status_code} at {url}")


async def _count_qdrant_points(
    client: AsyncQdrantClient,
    collection: str,
    *,
    workspace_id: str,
    agent_id: str | None = None,
    source_id: str | None = None,
) -> int:
    if not await client.collection_exists(collection):
        return 0
    must: list[dict[str, object]] = [
        {"key": "workspace_id", "match": {"value": workspace_id}}
    ]
    if agent_id is not None:
        must.append({"key": "agent_id", "match": {"value": agent_id}})
    if source_id is not None:
        must.append({"key": "source_id", "match": {"value": source_id}})
    res = await client.count(
        collection_name=collection,
        count_filter=models.Filter(must=must),
        exact=True,
    )
    return int(res.count)


async def _poll_http_final(
    client: httpx.AsyncClient,
    workspace_id: str,
    source_id: int,
    headers: dict[str, str],
) -> dict[str, object]:
    for _ in range(300):
        resp = await client.get(
            f"/workspaces/{workspace_id}/knowledge-sources/{source_id}",
            headers=headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] != "processing":
            return body
        await asyncio.sleep(0.1)
    raise AssertionError(f"source {source_id} still processing")


@asynccontextmanager
async def _local_text_server(routes: dict[str, tuple[int, bytes]]) -> AsyncIterator[int]:
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_line = await asyncio.wait_for(reader.readline(), timeout=2.0)
            parts = raw_line.decode("ascii", errors="replace").split()
            path = parts[1].split("?", 1)[0] if len(parts) >= 2 else "/"
            while True:
                header_line = await asyncio.wait_for(reader.readline(), timeout=2.0)
                if header_line in (b"", b"\r\n", b"\n"):
                    break
            status, body = routes.get(path, (404, b"not found"))
            reason = "OK" if status == 200 else "Not Found"
            head = (
                f"HTTP/1.1 {status} {reason}\r\n"
                f"Content-Type: text/plain; charset=utf-8\r\n"
                f"Content-Length: {len(body)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(head + body)
            await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield port
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_knowledge_sources_full_stack_http_qdrant_tei_restart_live(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dsn = _resolve_postgres_dsn()
    vector_url = os.getenv("VECTOR__URL", "").strip() or "http://localhost:6333"
    embedding_url = os.getenv("EMBEDDING__URL", "").strip() or "http://localhost:8081"

    await _probe_postgres(dsn)
    await _probe_http_health(f"{vector_url.rstrip('/')}/healthz", "Qdrant")
    await _probe_http_health(f"{embedding_url.rstrip('/')}/health", "TEI")

    workspace_id = f"ws-live-e2e-{uuid.uuid4().hex[:12]}"
    collection = f"ks_live_{uuid.uuid4().hex[:12]}"
    token = "live-ks-test-token"
    headers = {"Authorization": f"Bearer {token}"}

    for key in (
        "BACKEND__URL",
        "LLM__API_KEY",
        "VECTOR__API_KEY",
        "INGESTION__VISION__API_KEY",
        "INGESTION__VISION__PROVIDER",
        "INGESTION__VISION__MODEL",
        "INGESTION__VISION__API_BASE",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("DATABASE__URL", dsn)
    monkeypatch.setenv("VECTOR__URL", vector_url)
    monkeypatch.setenv("VECTOR__COLLECTION_NAME", collection)
    monkeypatch.setenv("EMBEDDING__URL", embedding_url)
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", token)
    monkeypatch.setenv("INGESTION__IMAGE_STORE__ROOT", str(tmp_path / "images"))
    monkeypatch.setenv("INGESTION__FETCH__REQUIRE_HTTPS", "false")
    monkeypatch.setenv("INGESTION__FETCH__ALLOWED_HOSTS", '["127.0.0.1"]')
    monkeypatch.setenv("INGESTION__FETCH__ALLOW_PRIVATE_HOSTS", '["127.0.0.1"]')

    sender = RecordingSender()
    real_init_container = container_module.init_container
    monkeypatch.setattr(
        main_module,
        "init_container",
        lambda: real_init_container(settings=Settings(_env_file=None), event_sender=sender),
    )

    long_text = (
        "Standard shipping takes three business days across major cities, "
        "and express courier delivery arrives next morning for orders before noon."
    )
    remote_ok_body = (
        b"Returns are accepted within thirty days with original packaging and receipt included."
    )
    qdrant = AsyncQdrantClient(url=vector_url)

    try:
        async with _local_text_server({"/ok.txt": (200, remote_ok_body)}) as port:
            # 1. Boot real app lifespan, ingest inline text source, verify real Qdrant points.
            async with main_module.lifespan(main_module.app):
                transport = httpx.ASGITransport(app=main_module.app)
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://testserver"
                ) as client:
                    post1 = await client.post(
                        f"/workspaces/{workspace_id}/knowledge-sources",
                        json={
                            "source_id": 101,
                            "agent_id": 12,
                            "type": "text",
                            "ref": long_text,
                            "name": "shipping.txt",
                        },
                        headers=headers,
                    )
                    assert post1.status_code == 202
                    assert post1.json() == {"source_id": 101, "status": "processing"}

                    ready1 = await _poll_http_final(client, workspace_id, 101, headers)
                    assert ready1 == {"status": "ready", "chunks": 1, "error": None}
                    assert (
                        await _count_qdrant_points(
                            qdrant,
                            collection,
                            workspace_id=workspace_id,
                            agent_id="12",
                            source_id="101",
                        )
                        == ready1["chunks"]
                    )

            # 2. Real restart (new lifespan): status survives and unchanged resubmit dedupes.
            async with main_module.lifespan(main_module.app):
                transport = httpx.ASGITransport(app=main_module.app)
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://testserver"
                ) as client:
                    persisted = await client.get(
                        f"/workspaces/{workspace_id}/knowledge-sources/101",
                        headers=headers,
                    )
                    assert persisted.status_code == 200
                    assert persisted.json() == ready1

                    embed_calls = 0
                    orig_embed = main_module.app.state.embedding.embed_documents

                    async def counting_embed(texts: list[str]):
                        nonlocal embed_calls
                        embed_calls += 1
                        return await orig_embed(texts)

                    monkeypatch.setattr(
                        main_module.app.state.embedding,
                        "embed_documents",
                        counting_embed,
                    )
                    dedupe_post = await client.post(
                        f"/workspaces/{workspace_id}/knowledge-sources",
                        json={
                            "source_id": 101,
                            "agent_id": 12,
                            "type": "text",
                            "ref": long_text,
                            "name": "shipping.txt",
                        },
                        headers=headers,
                    )
                    assert dedupe_post.status_code == 202
                    deduped = await _poll_http_final(client, workspace_id, 101, headers)
                    assert deduped == ready1
                    assert embed_calls == 0
                    assert (
                        await _count_qdrant_points(
                            qdrant,
                            collection,
                            workspace_id=workspace_id,
                            agent_id="12",
                            source_id="101",
                        )
                        == 1
                    )

            # 3. Real restart with changed chunking settings invalidates the
            # fingerprint and re-indexes through the configured HeadingAwareChunker.
            monkeypatch.setenv("INGESTION__CHUNKING__CHUNK_SIZE", "40")
            monkeypatch.setenv("INGESTION__CHUNKING__CHUNK_OVERLAP", "0")
            async with main_module.lifespan(main_module.app):
                transport = httpx.ASGITransport(app=main_module.app)
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://testserver"
                ) as client:
                    rechunk_post = await client.post(
                        f"/workspaces/{workspace_id}/knowledge-sources",
                        json={
                            "source_id": 101,
                            "agent_id": 12,
                            "type": "text",
                            "ref": long_text,
                            "name": "shipping.txt",
                        },
                        headers=headers,
                    )
                    assert rechunk_post.status_code == 202
                    rechunked = await _poll_http_final(client, workspace_id, 101, headers)
                    assert rechunked["status"] == "ready"
                    assert rechunked["error"] is None
                    assert (
                        isinstance(rechunked["chunks"], int)
                        and rechunked["chunks"] > 1
                    )
                    assert rechunked["chunks"] != ready1["chunks"]
                    assert (
                        await _count_qdrant_points(
                            qdrant,
                            collection,
                            workspace_id=workspace_id,
                            agent_id="12",
                            source_id="101",
                        )
                        == rechunked["chunks"]
                    )

                    # 4. ready -> failed via failing URL cleans Qdrant points to 0 (F-04).
                    ok_url = f"http://127.0.0.1:{port}/ok.txt"
                    missing_url = f"http://127.0.0.1:{port}/missing.txt"
                    post_txt = await client.post(
                        f"/workspaces/{workspace_id}/knowledge-sources",
                        json={
                            "source_id": 201,
                            "agent_id": 12,
                            "type": "txt",
                            "ref": ok_url,
                            "name": "returns.txt",
                        },
                        headers=headers,
                    )
                    assert post_txt.status_code == 202
                    ready_txt = await _poll_http_final(client, workspace_id, 201, headers)
                    assert ready_txt["status"] == "ready"
                    assert isinstance(ready_txt["chunks"], int) and ready_txt["chunks"] >= 1
                    assert (
                        await _count_qdrant_points(
                            qdrant,
                            collection,
                            workspace_id=workspace_id,
                            agent_id="12",
                            source_id="201",
                        )
                        == ready_txt["chunks"]
                    )

                    fail_txt = await client.post(
                        f"/workspaces/{workspace_id}/knowledge-sources",
                        json={
                            "source_id": 201,
                            "agent_id": 12,
                            "type": "txt",
                            "ref": missing_url,
                            "name": "returns.txt",
                        },
                        headers=headers,
                    )
                    assert fail_txt.status_code == 202
                    failed_txt = await _poll_http_final(client, workspace_id, 201, headers)
                    assert failed_txt == {
                        "status": "failed",
                        "chunks": 0,
                        "error": "fetch_failed",
                    }
                    assert (
                        await _count_qdrant_points(
                            qdrant,
                            collection,
                            workspace_id=workspace_id,
                            agent_id="12",
                            source_id="201",
                        )
                        == 0
                    )

                    # 5. Non-numeric agent_id returns sanitized 422 (F-11).
                    bad_agent = await client.post(
                        f"/workspaces/{workspace_id}/knowledge-sources",
                        json={
                            "source_id": 202,
                            "agent_id": "non-numeric-agent",
                            "type": "text",
                            "ref": "Should be rejected",
                            "name": "bad.txt",
                        },
                        headers=headers,
                    )
                    assert bad_agent.status_code == 422
                    assert "non-numeric-agent" not in bad_agent.text
                    detail = bad_agent.json()["detail"]
                    assert detail and all(set(item) == {"loc", "msg"} for item in detail)

                    # 6. Retry, delete, and agent purge clean Postgres rows & Qdrant points.
                    retry_txt = await client.post(
                        f"/workspaces/{workspace_id}/knowledge-sources/201/retry",
                        json={"ref": ok_url},
                        headers=headers,
                    )
                    assert retry_txt.status_code == 202
                    retried = await _poll_http_final(client, workspace_id, 201, headers)
                    assert retried["status"] == "ready"
                    assert (
                        await _count_qdrant_points(
                            qdrant,
                            collection,
                            workspace_id=workspace_id,
                            agent_id="12",
                            source_id="201",
                        )
                        == retried["chunks"]
                    )

                    deleted = await client.delete(
                        f"/workspaces/{workspace_id}/knowledge-sources/201",
                        headers=headers,
                    )
                    assert deleted.status_code == 204
                    assert (
                        await client.get(
                            f"/workspaces/{workspace_id}/knowledge-sources/201",
                            headers=headers,
                        )
                    ).status_code == 404
                    assert (
                        await _count_qdrant_points(
                            qdrant,
                            collection,
                            workspace_id=workspace_id,
                            agent_id="12",
                            source_id="201",
                        )
                        == 0
                    )

                    other_agent = await client.post(
                        f"/workspaces/{workspace_id}/knowledge-sources",
                        json={
                            "source_id": 301,
                            "agent_id": 99,
                            "type": "text",
                            "ref": "Agent ninety-nine private policy text.",
                            "name": "agent99.txt",
                        },
                        headers=headers,
                    )
                    assert other_agent.status_code == 202
                    ready_301 = await _poll_http_final(client, workspace_id, 301, headers)
                    assert ready_301["status"] == "ready"
                    assert (
                        await _count_qdrant_points(
                            qdrant,
                            collection,
                            workspace_id=workspace_id,
                            agent_id="99",
                            source_id="301",
                        )
                        == ready_301["chunks"]
                    )

                    purge_12 = await client.delete(
                        f"/workspaces/{workspace_id}/agents/12/knowledge-sources",
                        headers=headers,
                    )
                    assert purge_12.status_code == 204
                    assert (
                        await client.get(
                            f"/workspaces/{workspace_id}/knowledge-sources/101",
                            headers=headers,
                        )
                    ).status_code == 404
                    assert (
                        await _count_qdrant_points(
                            qdrant,
                            collection,
                            workspace_id=workspace_id,
                            agent_id="12",
                        )
                        == 0
                    )
                    still_301 = await client.get(
                        f"/workspaces/{workspace_id}/knowledge-sources/301",
                        headers=headers,
                    )
                    assert still_301.status_code == 200
                    assert still_301.json() == ready_301
                    assert (
                        await _count_qdrant_points(
                            qdrant,
                            collection,
                            workspace_id=workspace_id,
                            agent_id="99",
                            source_id="301",
                        )
                        == ready_301["chunks"]
                    )

                    purge_99 = await client.delete(
                        f"/workspaces/{workspace_id}/agents/99/knowledge-sources",
                        headers=headers,
                    )
                    assert purge_99.status_code == 204
                    assert (
                        await client.get(
                            f"/workspaces/{workspace_id}/knowledge-sources/301",
                            headers=headers,
                        )
                    ).status_code == 404
                    assert (
                        await _count_qdrant_points(
                            qdrant,
                            collection,
                            workspace_id=workspace_id,
                        )
                        == 0
                    )
            assert any(
                event.data.get("source_id") == 101 and event.data.get("status") == "ready"
                for event in sender.events
            )
    finally:
        try:
            if await qdrant.collection_exists(collection):
                await qdrant.delete_collection(collection)
        finally:
            await qdrant.close()
            await _cleanup_workspaces(dsn, [workspace_id])

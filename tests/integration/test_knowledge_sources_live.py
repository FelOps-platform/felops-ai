"""Live Postgres and Qdrant-adapter tests for Task 3.11."""

from __future__ import annotations

import asyncio
import os
import re
import uuid
from collections.abc import Sequence
from pathlib import Path

import psycopg
import pytest
from psycopg.rows import dict_row
from qdrant_client import AsyncQdrantClient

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

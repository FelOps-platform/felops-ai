from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from tests.fakes.ingestion import FakePipeline
from tests.fakes.knowledge_sources import FakeImageStore, RecordingSender
from tests.fakes.retrieval import FakeVectorStore

from felops.adapters.embedding import TeiEmbeddingModel
from felops.adapters.postgres.knowledge_sources import PostgresKnowledgeSourceRepository
from felops.adapters.vector import QdrantVectorStore
from felops.api.knowledge_sources import (
    MAX_NAME_LENGTH,
    purge_router,
    router,
)
from felops.api.main import app
from felops.app.container import init_container
from felops.app.settings import Settings
from felops.domain.events import EventType
from felops.domain.ingestion import IngestionErrorCode, IngestionStatus, SourceType
from felops.domain.job import JobStatus, JobType
from felops.domain.knowledge_source import KnowledgeSource
from felops.ports.vector import VectorStoreError
from felops.services.ingestion.text import MAX_INGESTION_BYTES
from felops.services.jobs import InMemoryJobRepository
from felops.services.knowledge_sources import (
    InMemoryKnowledgeSourceRepository,
    KnowledgeSourceService,
)

TOKEN = "test-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture(autouse=True)
def backend_token(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", TOKEN)
    for key in list(os.environ):
        if key.startswith("DATABASE__"):
            monkeypatch.delenv(key, raising=False)


def make_service(pipeline=None, **overrides) -> KnowledgeSourceService:
    values = {
        "repository": InMemoryKnowledgeSourceRepository(),
        "pipeline": pipeline or FakePipeline(),
        "jobs": InMemoryJobRepository(),
        "vector_store": FakeVectorStore(),
        "image_store": FakeImageStore(),
        "sender": RecordingSender(),
    }
    values.update(overrides)
    return KnowledgeSourceService(**values)


def make_client(
    pipeline=None,
    *,
    service: KnowledgeSourceService | None = None,
) -> TestClient:
    service = service or make_service(pipeline)
    test_app = FastAPI()
    test_app.include_router(router)
    test_app.include_router(purge_router)
    test_app.state.knowledge_sources = service
    return TestClient(test_app)


def add(client, workspace_id="w1", headers=HEADERS, **overrides):
    body = {
        "source_id": 101,
        "agent_id": 12,
        "type": "text",
        "ref": "Shipping takes 3 days.",
        "name": "faq.txt",
    }
    return client.post(
        f"/workspaces/{workspace_id}/knowledge-sources",
        json={**body, **overrides},
        headers=headers,
    )


def retry(client, source_id=101, workspace_id="w1", headers=HEADERS, **body):
    return client.post(
        f"/workspaces/{workspace_id}/knowledge-sources/{source_id}/retry",
        json=body,
        headers=headers,
    )


def delete_source(client, source_id=101, workspace_id="w1", headers=HEADERS):
    return client.delete(
        f"/workspaces/{workspace_id}/knowledge-sources/{source_id}",
        headers=headers,
    )


def purge_agent(client, agent_id=12, workspace_id="w1", headers=HEADERS):
    return client.delete(
        f"/workspaces/{workspace_id}/agents/{agent_id}/knowledge-sources",
        headers=headers,
    )


def get_status(client, workspace_id, source_id):
    return client.get(
        f"/workspaces/{workspace_id}/knowledge-sources/{source_id}", headers=HEADERS
    ).status_code


def wait_final(client, workspace_id, source_id):
    for _ in range(200):
        body = client.get(
            f"/workspaces/{workspace_id}/knowledge-sources/{source_id}", headers=HEADERS
        ).json()
        if body["status"] != "processing":
            return body
        time.sleep(0.01)
    raise AssertionError("source still processing")


def record_close(monkeypatch, cls, label, closed):
    original = cls.close

    async def close(self):
        closed.append(label)
        await original(self)

    monkeypatch.setattr(cls, "close", close)


def test_post_returns_202_with_source_id_and_processing():
    with make_client() as client:
        response = add(client)
        assert response.status_code == 202
        body = response.json()
        assert set(body) == {"source_id", "status"}
        assert body == {"source_id": 101, "status": "processing"}
        assert type(body["source_id"]) is int


def test_get_reaches_ready_with_exact_keys():
    with make_client() as client:
        source_id = add(client).json()["source_id"]
        assert wait_final(client, "w1", source_id) == {
            "status": "ready",
            "chunks": 3,
            "error": None,
        }


def test_failed_source_reports_the_pipeline_error_code():
    with make_client(FakePipeline(error_code=IngestionErrorCode.FETCH_FAILED)) as client:
        source_id = add(client, type="txt", ref="https://files.example/a.txt").json()["source_id"]
        assert wait_final(client, "w1", source_id) == {
            "status": "failed",
            "chunks": 0,
            "error": "fetch_failed",
        }


def test_agent_id_accepts_int_and_string_but_not_bool():
    with make_client() as client:
        assert add(client, source_id=101, agent_id=12).status_code == 202
        assert add(client, source_id=102, agent_id="12").status_code == 202
        assert add(client, source_id=103, agent_id=True).status_code == 422


def test_validation_errors_are_422():
    with make_client() as client:
        assert add(client, type="video").status_code == 422
        assert add(client, ref="").status_code == 422
        assert add(client, name="").status_code == 422
        url = "/workspaces/w1/knowledge-sources"
        assert client.post(url, json={"type": "text"}, headers=HEADERS).status_code == 422


@pytest.mark.parametrize("source_id", [True, False, "101", 0, -1, 1.0, 1.5, None])
def test_source_id_must_be_a_positive_json_integer(source_id):
    with make_client() as client:
        assert add(client, source_id=source_id).status_code == 422


def test_resubmit_while_processing_is_idempotent_202():
    import asyncio

    from felops.domain.ingestion import IngestionStatus, SourceType
    from felops.domain.knowledge_source import KnowledgeSource

    repository = InMemoryKnowledgeSourceRepository()
    asyncio.run(
        repository.add(
            KnowledgeSource(
                source_id="101",
                workspace_id="w1",
                agent_id="12",
                type=SourceType.TEXT,
                name="faq.txt",
                status=IngestionStatus.PROCESSING,
                job_id="job-existing",
            )
        )
    )
    pipeline = FakePipeline()
    service = make_service(pipeline, repository=repository)
    with make_client(service=service) as client:
        first = add(client, workspace_id="w1", source_id=101)
        assert first.status_code == 202
        assert first.json() == {"source_id": 101, "status": "processing"}
        duplicate = add(client, workspace_id="w1", source_id=101)
        assert duplicate.status_code == 202
        assert duplicate.json() == {"source_id": 101, "status": "processing"}
    assert pipeline.sources == []


def test_resubmit_identity_and_metadata_mismatches_return_409():
    pipeline = FakePipeline()
    with make_client(pipeline) as client:
        assert add(client, workspace_id="w1", source_id=101).status_code == 202
        assert wait_final(client, "w1", 101)["status"] == "ready"

        other_agent = add(client, workspace_id="w1", source_id=101, agent_id=99)
        assert other_agent.status_code == 409
        assert other_agent.json() == {"detail": "source_agent_mismatch"}

        other_type = add(client, workspace_id="w1", source_id=101, type="txt")
        assert other_type.status_code == 409
        assert other_type.json() == {"detail": "source_metadata_mismatch"}

        other_name = add(client, workspace_id="w1", source_id=101, name="other.txt")
        assert other_name.status_code == 409
        assert other_name.json() == {"detail": "source_metadata_mismatch"}
    assert len(pipeline.sources) == 1


def test_same_source_id_in_different_workspaces_is_isolated():
    pipeline = FakePipeline()
    with make_client(pipeline) as client:
        r1 = add(client, workspace_id="w1", source_id=101)
        r2 = add(client, workspace_id="w2", source_id=101)
        assert r1.status_code == 202 and r2.status_code == 202
        assert wait_final(client, "w1", 101)["status"] == "ready"
        assert wait_final(client, "w2", 101)["status"] == "ready"
    assert {(s.workspace_id, s.source_id) for s in pipeline.sources} == {
        ("w1", "101"),
        ("w2", "101"),
    }


def test_get_normalizes_source_id_and_rejects_blank_path():
    with make_client() as client:
        blank = client.get("/workspaces/w1/knowledge-sources/%20%20", headers=HEADERS)
        assert blank.status_code == 400
        assert add(client, workspace_id="w1", source_id=101).status_code == 202
        padded = client.get("/workspaces/w1/knowledge-sources/%20101%20", headers=HEADERS)
        assert padded.status_code == 200
        assert set(padded.json()) == {"status", "chunks", "error"}


def test_source_id_is_required():
    with make_client() as client:
        response = client.post(
            "/workspaces/w1/knowledge-sources",
            json={
                "agent_id": 12,
                "type": "text",
                "ref": "Shipping takes 3 days.",
                "name": "faq.txt",
            },
            headers=HEADERS,
        )
        assert response.status_code == 422


def test_blank_name_or_file_ref_is_422_and_the_ref_is_not_echoed():
    pipeline = FakePipeline()
    secret = "https://files.example/secret-token.txt"
    with make_client(pipeline) as client:
        blank_name = add(client, type="txt", name="   ", ref=secret)
        blank_file_ref = add(client, type="txt", ref="   ")
        blank_url_ref = add(client, type="url", ref="   ")
        for response in (blank_name, blank_file_ref, blank_url_ref):
            assert response.status_code == 422
        assert "secret-token" not in blank_name.text
    assert pipeline.sources == []


def test_too_long_name_or_ref_is_422():
    with make_client() as client:
        assert add(client, name="n" * (MAX_NAME_LENGTH + 1)).status_code == 422
        assert add(client, ref="x" * (MAX_INGESTION_BYTES + 1)).status_code == 422
        assert add(client, name="n" * MAX_NAME_LENGTH).status_code == 202


def test_request_validation_errors_never_echo_the_ref():
    secret = "presigned-secret-value-" + "x" * MAX_INGESTION_BYTES
    url = "/workspaces/w1/knowledge-sources/101/retry"
    with make_client() as client:
        responses = (
            add(client, ref=secret),
            client.post(
                "/workspaces/w1/knowledge-sources",
                json={
                    "source_id": 101,
                    "agent_id": 12,
                    "type": "text",
                    "ref": {"secret": secret},
                    "name": "faq.txt",
                },
                headers=HEADERS,
            ),
            retry(client, 101, ref=secret),
            client.post(url, json={"ref": {"secret": secret}}, headers=HEADERS),
        )
        for response in responses:
            assert response.status_code == 422
            assert "presigned-secret-value-" not in response.text
            detail = response.json()["detail"]
            assert all(set(item) == {"loc", "msg"} for item in detail)


def test_unknown_source_and_other_workspace_are_404():
    with make_client() as client:
        source_id = add(client, workspace_id="w1").json()["source_id"]
        missing = client.get("/workspaces/w1/knowledge-sources/src_missing", headers=HEADERS)
        other = client.get(f"/workspaces/w2/knowledge-sources/{source_id}", headers=HEADERS)
        assert missing.status_code == 404 and other.status_code == 404


def test_retry_failed_source_returns_202_and_reaches_ready():
    pipeline = FakePipeline(error_code=IngestionErrorCode.FETCH_FAILED)
    jobs = InMemoryJobRepository()
    images = FakeImageStore()
    vector_store = FakeVectorStore()
    service = make_service(
        pipeline, jobs=jobs, image_store=images, vector_store=vector_store
    )
    with make_client(service=service) as client:
        assert add(client, workspace_id="w1", source_id=101).status_code == 202
        assert wait_final(client, "w1", 101) == {
            "status": "failed",
            "chunks": 0,
            "error": "fetch_failed",
        }
        pipeline.error_code = None
        response = retry(client, 101, ref="https://files.example/fresh.txt")
        assert response.status_code == 202
        assert response.json() == {"source_id": 101, "status": "processing"}
        assert wait_final(client, "w1", 101)["status"] == "ready"

    assert vector_store.delete_calls == 1
    assert images.deleted == [("w1", "101")]
    ingest_jobs = [
        job
        for job in jobs._jobs.values()
        if job.workspace_id == "w1" and job.job_type is JobType.INGEST
    ]
    assert len(ingest_jobs) == 2
    assert sorted(job.status for job in ingest_jobs) == [JobStatus.DONE, JobStatus.FAILED]


def test_retry_validation_not_found_and_not_failed_errors():
    pipeline = FakePipeline(error_code=IngestionErrorCode.FETCH_FAILED)
    with make_client(pipeline) as client:
        assert retry(client, 404, ref="fresh").status_code == 404
        assert retry(client, 404, ref="fresh").json() == {"detail": "source_not_found"}

        assert add(client, workspace_id="w1", source_id=101).status_code == 202
        assert wait_final(client, "w1", 101)["status"] == "failed"
        for body in ({}, {"ref": ""}, {"ref": "   "}, {"ref": "x", "extra": 1}):
            response = client.post(
                "/workspaces/w1/knowledge-sources/101/retry",
                json=body,
                headers=HEADERS,
            )
            assert response.status_code == 422

        pipeline.error_code = None
        assert retry(client, 101, ref="fresh").status_code == 202
        assert wait_final(client, "w1", 101)["status"] == "ready"
        not_failed = retry(client, 101, ref="fresh")
        assert not_failed.status_code == 409
        assert not_failed.json() == {"detail": "source_not_failed"}


def test_retry_processing_source_returns_409():
    import asyncio

    from felops.domain.ingestion import IngestionStatus, SourceType
    from felops.domain.knowledge_source import KnowledgeSource

    repository = InMemoryKnowledgeSourceRepository()
    asyncio.run(
        repository.add(
            KnowledgeSource(
                source_id="101",
                workspace_id="w1",
                agent_id="12",
                type=SourceType.TEXT,
                name="faq.txt",
                status=IngestionStatus.PROCESSING,
                job_id="job-existing",
            )
        )
    )
    service = make_service(repository=repository)
    with make_client(service=service) as client:
        response = retry(client, 101, ref="fresh")
        assert response.status_code == 409
        assert response.json() == {"detail": "source_not_failed"}


def test_retry_vector_store_failure_returns_502_and_keeps_failed_row():
    pipeline = FakePipeline(error_code=IngestionErrorCode.FETCH_FAILED)
    vector_store = FakeVectorStore()
    service = make_service(pipeline, vector_store=vector_store)
    with make_client(service=service) as client:
        assert add(client, workspace_id="w1", source_id=101).status_code == 202
        assert wait_final(client, "w1", 101)["status"] == "failed"
        pipeline.error_code = None
        vector_store.forced_exception = VectorStoreError("down")
        response = retry(client, 101, ref="fresh")
        assert response.status_code == 502
        assert response.json() == {"detail": "vector_store_unavailable"}
        assert wait_final(client, "w1", 101)["status"] == "failed"


def test_delete_source_returns_204_idempotently_and_cleans_up():
    repository = InMemoryKnowledgeSourceRepository()
    vector_store = FakeVectorStore()
    images = FakeImageStore()
    service = make_service(
        repository=repository, vector_store=vector_store, image_store=images
    )
    with make_client(service=service) as client:
        assert add(client, workspace_id="w1", source_id=101).status_code == 202
        assert wait_final(client, "w1", 101)["status"] == "ready"
        first = delete_source(client, 101)
        assert first.status_code == 204
        assert first.content == b""
        second = delete_source(client, 101)
        assert second.status_code == 204
        missing = delete_source(client, 999)
        assert missing.status_code == 204
        assert get_status(client, "w1", 101) == 404
    assert vector_store.delete_calls == 1
    assert images.deleted == [("w1", "101")]


def test_delete_source_vector_failure_returns_502_and_keeps_row():
    vector_store = FakeVectorStore()
    service = make_service(vector_store=vector_store)
    with make_client(service=service) as client:
        assert add(client, workspace_id="w1", source_id=101).status_code == 202
        assert wait_final(client, "w1", 101)["status"] == "ready"
        vector_store.forced_exception = VectorStoreError("down")
        response = delete_source(client, 101)
        assert response.status_code == 502
        assert response.json() == {"detail": "vector_store_unavailable"}
        assert get_status(client, "w1", 101) == 200


def test_agent_purge_returns_204_idempotently_and_is_scoped():
    repository = InMemoryKnowledgeSourceRepository()
    vector_store = FakeVectorStore()
    images = FakeImageStore()
    service = make_service(
        repository=repository, vector_store=vector_store, image_store=images
    )
    with make_client(service=service) as client:
        assert add(client, workspace_id="w1", source_id=101, agent_id=12).status_code == 202
        assert wait_final(client, "w1", 101)["status"] == "ready"
        assert add(client, workspace_id="w1", source_id=102, agent_id=99).status_code == 202
        assert wait_final(client, "w1", 102)["status"] == "ready"
        assert add(client, workspace_id="w2", source_id=101, agent_id=12).status_code == 202
        assert wait_final(client, "w2", 101)["status"] == "ready"

        first = purge_agent(client, agent_id=12, workspace_id="w1")
        assert first.status_code == 204
        second = purge_agent(client, agent_id=12, workspace_id="w1")
        assert second.status_code == 204
        assert get_status(client, "w1", 101) == 404
        assert get_status(client, "w1", 102) == 200
        assert get_status(client, "w2", 101) == 200
    assert set(repository._items) == {("w1", "102"), ("w2", "101")}
    assert images.deleted == [("w1", "101")]
    assert vector_store.delete_calls == 1


def test_agent_purge_vector_failure_returns_502():
    vector_store = FakeVectorStore()
    service = make_service(vector_store=vector_store)
    with make_client(service=service) as client:
        assert add(client, workspace_id="w1", source_id=101, agent_id=12).status_code == 202
        assert wait_final(client, "w1", 101)["status"] == "ready"
        vector_store.forced_exception = VectorStoreError("down")
        response = purge_agent(client, agent_id=12, workspace_id="w1")
        assert response.status_code == 502
        assert response.json() == {"detail": "vector_store_unavailable"}
        assert get_status(client, "w1", 101) == 200


def test_recording_sender_observes_processing_and_ready_events():
    sender = RecordingSender()
    with make_client(service=make_service(sender=sender)) as client:
        assert add(client, workspace_id="w1", source_id=101, agent_id=12).status_code == 202
        assert wait_final(client, "w1", 101)["status"] == "ready"
    assert [event.type for event in sender.events] == [
        EventType.INGESTION_STATUS,
        EventType.INGESTION_STATUS,
    ]
    assert [event.data["status"] for event in sender.events] == ["processing", "ready"]
    for event in sender.events:
        assert event.seq == 0
        assert event.conversation_id == ""
        assert event.job_id
        assert event.data["source_id"] == 101 and type(event.data["source_id"]) is int
        assert event.data["agent_id"] == 12 and type(event.data["agent_id"]) is int
        assert set(event.data) == {"source_id", "agent_id", "status", "chunks", "error"}


def test_missing_or_wrong_token_is_401():
    with make_client() as client:
        assert add(client, headers={}).status_code == 401
        assert add(client, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/workspaces/w1/knowledge-sources/src_x").status_code == 401


def test_ingestion_not_configured_is_503_after_authentication():
    test_app = FastAPI()
    test_app.include_router(router)
    test_app.include_router(purge_router)
    test_app.state.knowledge_sources = None
    with TestClient(test_app) as client:
        response = add(client)
        assert response.status_code == 503
        assert response.json() == {"detail": "ingestion_not_configured"}
        assert add(client, headers={}).status_code == 401
        assert retry(client, 101, ref="fresh").status_code == 503
        assert delete_source(client, 101).status_code == 503
        assert purge_agent(client, agent_id=12).status_code == 503
        assert purge_agent(client, agent_id=12, headers={}).status_code == 401


def test_container_builds_service_when_ingestion_is_configured(monkeypatch):
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    sender = RecordingSender()
    container = init_container(settings=Settings(_env_file=None), event_sender=sender)
    assert isinstance(container.knowledge_sources, KnowledgeSourceService)
    assert isinstance(container.knowledge_sources._repository, InMemoryKnowledgeSourceRepository)
    assert container.knowledge_sources._sender is sender


def test_container_selects_postgres_knowledge_source_repository(monkeypatch):
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    container = init_container(
        settings=Settings(_env_file=None),
        checkpointer=InMemorySaver(),
        postgres=MagicMock(),
    )
    assert isinstance(container.knowledge_sources, KnowledgeSourceService)
    assert isinstance(
        container.knowledge_sources._repository, PostgresKnowledgeSourceRepository
    )


def test_container_has_no_service_without_ingestion(monkeypatch):
    monkeypatch.delenv("EMBEDDING__URL", raising=False)
    monkeypatch.delenv("VECTOR__URL", raising=False)
    assert init_container(settings=Settings(_env_file=None)).knowledge_sources is None


def test_real_app_registers_routes_and_closes_the_service_first(monkeypatch):
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    closed: list[str] = []
    record_close(monkeypatch, KnowledgeSourceService, "knowledge_sources", closed)
    record_close(monkeypatch, TeiEmbeddingModel, "embedding", closed)
    record_close(monkeypatch, QdrantVectorStore, "vector_store", closed)
    with TestClient(app) as client:
        missing = client.get("/workspaces/w1/knowledge-sources/src_missing", headers=HEADERS)
        # "source_not_found" comes from our route; an unregistered route would say "Not Found".
        assert missing.status_code == 404 and missing.json() == {"detail": "source_not_found"}
        purge = client.delete("/workspaces/w1/agents/12/knowledge-sources", headers={})
        # 401 proves the purge route is registered (an unknown path would be 404).
        assert purge.status_code == 401
    assert closed == ["knowledge_sources", "embedding", "vector_store"]
    assert app.state.knowledge_sources is None


@pytest.mark.parametrize(
    "bad_agent_id",
    ["non-numeric-agent", "0", "-5", "   ", 1.5, False],
)
def test_non_numeric_agent_id_returns_sanitized_422_and_emits_no_events(bad_agent_id):
    sender = RecordingSender()
    service = make_service(sender=sender)
    with make_client(service=service) as client:
        response = add(client, agent_id=bad_agent_id)
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail
        assert all(set(item) == {"loc", "msg"} for item in detail)
        if isinstance(bad_agent_id, str) and bad_agent_id.strip():
            assert bad_agent_id.strip() not in response.text
        elif isinstance(bad_agent_id, bool):
            assert "false" not in response.text.lower()
        else:
            assert str(bad_agent_id) not in response.text
    assert sender.events == []
    assert sender.calls == 0


def test_extra_fields_whitespace_ref_and_malformed_json_are_sanitized_422():
    with make_client() as client:
        extra = add(client, extra_secret="leaked")
        assert extra.status_code == 422
        extra_detail = extra.json()["detail"]
        assert extra_detail
        assert all(set(item) == {"loc", "msg"} for item in extra_detail)
        assert "leaked" not in extra.text

        post_ws = add(client, ref="   ")
        retry_ws = retry(client, 101, ref="   ")
        for response in (post_ws, retry_ws):
            assert response.status_code == 422
            detail = response.json()["detail"]
            assert detail
            assert all(set(item) == {"loc", "msg"} for item in detail)
            assert detail[0]["loc"] == ["body", "ref"]
            assert "   " not in response.text

        malformed = client.post(
            "/workspaces/w1/knowledge-sources",
            content=b'{"ref": "https://secret.example/token", bad json',
            headers={**HEADERS, "Content-Type": "application/json"},
        )
        assert malformed.status_code == 422
        malformed_detail = malformed.json()["detail"]
        assert malformed_detail
        assert all(set(item) == {"loc", "msg"} for item in malformed_detail)
        assert "secret.example" not in malformed.text


def test_retry_non_numeric_source_id_returns_400_without_calling_service():
    repository = InMemoryKnowledgeSourceRepository()
    asyncio.run(
        repository.add(
            KnowledgeSource(
                source_id="src_abc",
                workspace_id="w1",
                agent_id="12",
                type=SourceType.TEXT,
                name="faq.txt",
                status=IngestionStatus.FAILED,
                error="fetch_failed",
            )
        )
    )
    jobs = InMemoryJobRepository()
    vector_store = FakeVectorStore()
    image_store = FakeImageStore()
    pipeline = FakePipeline()
    service = make_service(
        pipeline=pipeline,
        repository=repository,
        jobs=jobs,
        vector_store=vector_store,
        image_store=image_store,
    )
    with make_client(service=service) as client:
        for bad_id in ("src_abc", "0", "-5"):
            response = retry(
                client,
                source_id=bad_id,
                ref="https://files.example/fresh.txt",
            )
            assert response.status_code == 400
            assert response.json() == {"detail": "source_id must be numeric"}
    assert jobs._jobs == {}
    assert vector_store.delete_calls == 0
    assert image_store.deleted == []
    assert pipeline.sources == []


def test_post_resubmit_on_failed_source_vector_failure_returns_502():
    pipeline = FakePipeline(error_code=IngestionErrorCode.FETCH_FAILED)
    vector_store = FakeVectorStore()
    service = make_service(pipeline=pipeline, vector_store=vector_store)
    with make_client(service=service) as client:
        assert add(client, workspace_id="w1", source_id=101).status_code == 202
        assert wait_final(client, "w1", 101)["status"] == "failed"

        pipeline.error_code = None
        vector_store.forced_exception = VectorStoreError("down")
        response = add(client, workspace_id="w1", source_id=101)
        assert response.status_code == 502
        assert response.json() == {"detail": "vector_store_unavailable"}
        assert wait_final(client, "w1", 101)["status"] == "failed"

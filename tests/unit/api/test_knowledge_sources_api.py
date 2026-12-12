from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from tests.fakes.ingestion import FakePipeline

from felops.adapters.embedding import TeiEmbeddingModel
from felops.adapters.vector import QdrantVectorStore
from felops.api.knowledge_sources import MAX_NAME_LENGTH, router
from felops.api.main import app
from felops.app.container import init_container
from felops.app.settings import Settings
from felops.domain.ingestion import IngestionErrorCode
from felops.services.ingestion.text import MAX_INGESTION_BYTES
from felops.services.knowledge_sources import InMemorySourceStore, KnowledgeSourceService

TOKEN = "test-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture(autouse=True)
def backend_token(monkeypatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", TOKEN)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    for key in list(os.environ):
        if key.startswith("DATABASE__"):
            monkeypatch.delenv(key, raising=False)


def make_client(pipeline=None) -> TestClient:
    service = KnowledgeSourceService(
        store=InMemorySourceStore(), pipeline=pipeline or FakePipeline()
    )
    test_app = FastAPI()
    test_app.include_router(router)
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


def test_duplicate_source_id_in_same_workspace_returns_409():
    pipeline = FakePipeline()
    with make_client(pipeline) as client:
        first = add(client, workspace_id="w1", source_id=101)
        duplicate = add(client, workspace_id="w1", source_id=101)
        assert first.status_code == 202
        assert duplicate.status_code == 409
        assert duplicate.json() == {"detail": "source_already_exists"}
        assert wait_final(client, "w1", 101)["status"] == "ready"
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


def test_unknown_source_and_other_workspace_are_404():
    with make_client() as client:
        source_id = add(client, workspace_id="w1").json()["source_id"]
        missing = client.get("/workspaces/w1/knowledge-sources/src_missing", headers=HEADERS)
        other = client.get(f"/workspaces/w2/knowledge-sources/{source_id}", headers=HEADERS)
        assert missing.status_code == 404 and other.status_code == 404


def test_missing_or_wrong_token_is_401():
    with make_client() as client:
        assert add(client, headers={}).status_code == 401
        assert add(client, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/workspaces/w1/knowledge-sources/src_x").status_code == 401


def test_ingestion_not_configured_is_503_after_authentication():
    test_app = FastAPI()
    test_app.include_router(router)
    test_app.state.knowledge_sources = None
    with TestClient(test_app) as client:
        response = add(client)
        assert response.status_code == 503
        assert response.json() == {"detail": "ingestion_not_configured"}
        assert add(client, headers={}).status_code == 401


def test_container_builds_service_when_ingestion_is_configured(monkeypatch):
    monkeypatch.setenv("EMBEDDING__URL", "http://tei:80")
    monkeypatch.setenv("VECTOR__URL", "http://qdrant:6333")
    container = init_container(settings=Settings(_env_file=None))
    assert isinstance(container.knowledge_sources, KnowledgeSourceService)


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
    assert closed == ["knowledge_sources", "embedding", "vector_store"]
    assert app.state.knowledge_sources is None

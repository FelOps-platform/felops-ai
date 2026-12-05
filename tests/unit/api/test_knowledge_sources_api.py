from __future__ import annotations

import time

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
URL = "/workspaces/w1/knowledge-sources"


@pytest.fixture(autouse=True)
def backend_token(monkeypatch):
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", TOKEN)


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
        "type": "txt",
        "ref": "https://files.example/faq.txt",
        "name": "Company Policies",
        "description": "Internal company policies for customer support.",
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


def test_post_returns_202_and_echoes_the_backend_source_id_as_a_number():
    with make_client() as client:
        response = add(client)
        assert response.status_code == 202
        assert response.json() == {"source_id": 101, "status": "processing"}


def test_get_reaches_ready_with_exact_keys():
    with make_client() as client:
        add(client)
        assert wait_final(client, "w1", 101) == {"status": "ready", "chunks": 3, "error": None}


def test_failed_source_reports_the_pipeline_error_code():
    with make_client(FakePipeline(error_code=IngestionErrorCode.FETCH_FAILED)) as client:
        add(client)
        assert wait_final(client, "w1", 101) == {
            "status": "failed",
            "chunks": 0,
            "error": "fetch_failed",
        }


def test_duplicate_post_is_a_no_op_that_returns_the_current_status():
    pipeline = FakePipeline()
    with make_client(pipeline) as client:
        assert add(client).json() == {"source_id": 101, "status": "processing"}
        assert wait_final(client, "w1", 101)["status"] == "ready"
        again = add(client, ref="https://files.example/other.txt")
        assert again.status_code == 202
        assert again.json() == {"source_id": 101, "status": "ready"}
    assert len(pipeline.sources) == 1


def test_same_source_id_in_another_workspace_is_a_separate_source():
    pipeline = FakePipeline()
    with make_client(pipeline) as client:
        assert add(client, workspace_id="w1").status_code == 202
        assert add(client, workspace_id="w2").status_code == 202
        wait_final(client, "w1", 101)
        wait_final(client, "w2", 101)
    assert len(pipeline.sources) == 2


def test_source_id_must_be_a_positive_integer():
    with make_client() as client:
        for bad in ("101", True, 0, -5, 1.5):
            assert add(client, source_id=bad).status_code == 422
        body = {"type": "txt", "ref": "https://files.example/a.txt", "name": "n"}
        assert client.post(URL, json=body, headers=HEADERS).status_code == 422


def test_type_must_be_url_txt_pdf_or_docx():
    with make_client() as client:
        for source_id, kind in enumerate(("url", "txt", "pdf", "docx"), start=1):
            assert add(client, source_id=source_id, type=kind).status_code == 202
        assert add(client, source_id=9, type="text").status_code == 422
        assert add(client, source_id=9, type="video").status_code == 422


def test_empty_name_or_ref_is_422():
    with make_client() as client:
        assert add(client, ref="").status_code == 422
        assert add(client, name="").status_code == 422


def test_blank_name_or_file_ref_is_422_and_the_ref_is_not_echoed():
    pipeline = FakePipeline()
    secret = "https://files.example/secret-token.txt"
    with make_client(pipeline) as client:
        blank_name = add(client, name="   ", ref=secret)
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


def test_unknown_source_other_workspace_and_non_integer_id():
    with make_client() as client:
        add(client, workspace_id="w1")
        missing = client.get(f"{URL}/999", headers=HEADERS)
        other = client.get("/workspaces/w2/knowledge-sources/101", headers=HEADERS)
        not_a_number = client.get(f"{URL}/src_x", headers=HEADERS)
        assert missing.status_code == 404 and other.status_code == 404
        assert not_a_number.status_code == 422


def test_missing_or_wrong_token_is_401():
    with make_client() as client:
        assert add(client, headers={}).status_code == 401
        assert add(client, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get(f"{URL}/101").status_code == 401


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
        missing = client.get(f"{URL}/999", headers=HEADERS)
        # "source_not_found" comes from our route; an unregistered route would say "Not Found".
        assert missing.status_code == 404 and missing.json() == {"detail": "source_not_found"}
    assert closed == ["knowledge_sources", "embedding", "vector_store"]
    assert app.state.knowledge_sources is None

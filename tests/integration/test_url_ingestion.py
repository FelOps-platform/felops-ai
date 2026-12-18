"""End-to-end API -> HttpSourceFetcher -> TrafilaturaUrlParser -> FakeVectorStore tests."""

from __future__ import annotations

import gzip
import time
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mocks.mock_backend.app import MockBackendConfig, create_app

from felops.adapters.ingestion import (
    FixedSizeChunker,
    HeadingAwareChunker,
    HttpSourceFetcher,
    TrafilaturaUrlParser,
)
from felops.api.knowledge_sources import router
from felops.domain.ingestion import ChunkingConfig, SourceType
from felops.ports.ingestion import Chunker
from felops.services.ingestion import IngestionPipeline
from felops.services.jobs import InMemoryJobRepository
from felops.services.knowledge_sources import (
    InMemoryKnowledgeSourceRepository,
    KnowledgeSourceService,
)
from tests.fakes.retrieval import FakeEmbeddingModel, FakeVectorStore

_TOKEN = "test-backend-token"
_HEADERS = {"Authorization": f"Bearer {_TOKEN}"}


def _build_mock_backend_client(
    *,
    kb_dir: Path | None = None,
    max_url_bytes: int = 5 * 1024 * 1024,
    chunker: Chunker | None = None,
) -> tuple[TestClient, FakeVectorStore]:
    mock_app = create_app(MockBackendConfig(kb_dir=kb_dir))
    fetcher = HttpSourceFetcher(
        transport=httpx.ASGITransport(app=mock_app),
        resolver=lambda *a, **k: [(None, None, None, None, ("127.0.0.1", 80))],
        require_https=False,
        # Keep file allowlist active to verify URL host policy isolation from file rules.
        allowed_hosts=frozenset({"files-only.internal"}),
        url_allow_private_hosts=frozenset({"mock-backend"}),
        url_require_https=False,
        max_url_bytes=max_url_bytes,
    )
    return _build_client_with_fetcher(
        fetcher, max_url_bytes=max_url_bytes, chunker=chunker
    )


def _build_transport_client(
    transport: httpx.AsyncBaseTransport,
    *,
    max_url_bytes: int = 5 * 1024 * 1024,
) -> tuple[TestClient, FakeVectorStore]:
    fetcher = HttpSourceFetcher(
        transport=transport,
        resolver=lambda *a, **k: [(None, None, None, None, ("93.184.216.34", 443))],
        require_https=True,
        max_url_bytes=max_url_bytes,
    )
    return _build_client_with_fetcher(fetcher, max_url_bytes=max_url_bytes)


def _build_client_with_fetcher(
    fetcher: HttpSourceFetcher,
    *,
    max_url_bytes: int = 5 * 1024 * 1024,
    chunker: Chunker | None = None,
) -> tuple[TestClient, FakeVectorStore]:
    vector_store = FakeVectorStore()
    pipeline = IngestionPipeline(
        FakeEmbeddingModel(),
        vector_store,
        chunker=chunker
        or FixedSizeChunker(ChunkingConfig(chunk_size=1000, chunk_overlap=0)),
        text_fetcher=fetcher,
        source_fetcher=fetcher,
        parsers={SourceType.URL: TrafilaturaUrlParser()},
        max_binary_bytes=max_url_bytes,
        max_binary_bytes_by_type={SourceType.URL: max_url_bytes},
    )
    service = KnowledgeSourceService(
        repository=InMemoryKnowledgeSourceRepository(),
        pipeline=pipeline,
        jobs=InMemoryJobRepository(),
        vector_store=vector_store,
    )
    test_app = FastAPI()
    test_app.include_router(router)
    test_app.state.knowledge_sources = service
    return TestClient(test_app), vector_store


def _wait_final(client: TestClient, workspace_id: str, source_id: str) -> dict[str, object]:
    for _ in range(200):
        resp = client.get(
            f"/workspaces/{workspace_id}/knowledge-sources/{source_id}",
            headers=_HEADERS,
        )
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] != "processing":
            return body
        time.sleep(0.01)
    raise AssertionError("URL ingestion did not finish in time")


def test_api_ingests_en_and_ar_html_fixtures_with_workspace_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    client, vector_store = _build_mock_backend_client()

    with client:
        en_post = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 301,
                "agent_id": 12,
                "type": "url",
                "ref": "http://mock-backend/files/en/sample-page.html",
                "name": "returns-page",
            },
            headers=_HEADERS,
        )
        assert en_post.status_code == 202
        en_final = _wait_final(client, "ws-1", "301")
        assert en_final["status"] == "ready"
        assert en_final["chunks"] >= 1
        assert en_final["error"] is None

        ar_post = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 302,
                "agent_id": 12,
                "type": "url",
                "ref": "http://mock-backend/files/ar/sample-page.ar.html",
                "name": "shipping-ar-page",
            },
            headers=_HEADERS,
        )
        assert ar_post.status_code == 202
        ar_final = _wait_final(client, "ws-1", "302")
        assert ar_final["status"] == "ready"
        assert ar_final["chunks"] >= 1
        assert ar_final["error"] is None

        assert (
            client.get("/workspaces/ws-2/knowledge-sources/301", headers=_HEADERS).status_code
            == 404
        )

    en_bucket = vector_store._data[("ws-1", "12", "301")]
    en_text = "\n".join(item.payload["text"] for item in en_bucket.values())
    assert "# Returns & Refunds Policy" in en_text
    assert "## Eligibility Rules" in en_text
    assert "| Region | Processing Window | Return Fee |" in en_text
    assert "Copyright 2026 Dar Nour" not in en_text
    assert all(item.payload["source_type"] == "url" for item in en_bucket.values())

    ar_bucket = vector_store._data[("ws-1", "12", "302")]
    ar_text = "\n".join(item.payload["text"] for item in ar_bucket.values())
    assert "# سياسة الشحن والتوصيل" in ar_text
    assert "## مناطق التغطية ومدة التوصيل" in ar_text
    assert "| المنطقة | مدة التوصيل | الرسوم |" in ar_text
    assert "جميع الحقوق محفوظة" not in ar_text
    assert ("ws-2", "12", "301") not in vector_store._data


def test_api_url_ingests_with_heading_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    chunker = HeadingAwareChunker(ChunkingConfig(chunk_size=1000, chunk_overlap=100))
    client, vector_store = _build_mock_backend_client(chunker=chunker)

    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 306,
                "agent_id": 12,
                "type": "url",
                "ref": "http://mock-backend/files/en/sample-page.html",
                "name": "returns-page",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(client, "ws-1", "306")
        assert final["status"] == "ready"
        assert final["chunks"] >= 1

    bucket = vector_store._data[("ws-1", "12", "306")]
    payloads = [item.payload for item in bucket.values()]
    eligibility = next(
        payload for payload in payloads if payload.get("heading") == "Eligibility Rules"
    )
    assert eligibility["heading_path"] == [
        "Returns & Refunds Policy",
        "Eligibility Rules",
    ]
    assert eligibility["text"].startswith(
        "# Returns & Refunds Policy\n## Eligibility Rules\n\n"
    )


def test_api_url_same_page_across_workspaces_keeps_identical_content_hash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    client, vector_store = _build_mock_backend_client()

    with client:
        for ws, source_id in (("ws-alpha", 303), ("ws-beta", 304)):
            resp = client.post(
                f"/workspaces/{ws}/knowledge-sources",
                json={
                    "source_id": source_id,
                    "agent_id": 12,
                    "type": "url",
                    "ref": "http://mock-backend/files/en/sample-page.html",
                    "name": "returns-page",
                },
                headers=_HEADERS,
            )
            assert resp.status_code == 202
            assert _wait_final(client, ws, str(source_id))["status"] == "ready"

    alpha_items = list(vector_store._data[("ws-alpha", "12", "303")].values())
    beta_items = list(vector_store._data[("ws-beta", "12", "304")].values())
    assert [item.payload["text"] for item in alpha_items] == [
        item.payload["text"] for item in beta_items
    ]
    assert alpha_items[0].payload["content_hash"] == beta_items[0].payload["content_hash"]


def test_api_url_follows_redirect_and_decompresses_streaming_gzip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    html = (
        b"<!doctype html><html><head><title>Support SLA</title></head>"
        b"<body><main><p>Our support team answers every ticket within 4 business hours."
        b"</p></main></body></html>"
    )
    gz_payload = gzip.compress(html)

    class _GzipStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield gz_payload[:12]
            yield gz_payload[12:]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/old":
            return httpx.Response(302, headers={"location": "/help/sla"})
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8", "content-encoding": "gzip"},
            stream=_GzipStream(),
        )

    client, vector_store = _build_transport_client(httpx.MockTransport(handler))
    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 305,
                "agent_id": 12,
                "type": "url",
                "ref": "https://docs.example.com/old",
                "name": "sla-page",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(client, "ws-1", "305")
        assert final["status"] == "ready"
        assert final["chunks"] >= 1

    bucket = vector_store._data[("ws-1", "12", "305")]
    text = "\n".join(item.payload["text"] for item in bucket.values())
    assert "# Support SLA" in text
    assert "4 business hours" in text


@pytest.mark.parametrize(
    ("scenario", "expected_error"),
    [
        ("ssrf_redirect", "fetch_failed"),
        ("non_html", "fetch_failed"),
        ("oversized", "validation_error"),
        ("spa_empty", "empty_content"),
        ("corrupt_binary", "parse_failed"),
    ],
)
def test_api_url_failure_modes_map_expected_error_codes(
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    expected_error: str,
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)

    def handler(request: httpx.Request) -> httpx.Response:
        if scenario == "ssrf_redirect":
            return httpx.Response(302, headers={"location": "https://127.0.0.1/secret"})
        if scenario == "non_html":
            return httpx.Response(
                200, headers={"content-type": "application/json"}, content=b'{"ok": true}'
            )
        if scenario == "oversized":
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                content=b"<html><body><p>" + (b"x" * 2048) + b"</p></body></html>",
            )
        if scenario == "spa_empty":
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                content=(
                    b"<!doctype html><html><head><title>App</title></head>"
                    b'<body><div id="root"></div><script src="/app.js"></script></body></html>'
                ),
            )
        if scenario == "corrupt_binary":
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                content=b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<<>>\nendobj",
            )
        raise AssertionError("unexpected scenario")

    client, vector_store = _build_transport_client(
        httpx.MockTransport(handler),
        max_url_bytes=512 if scenario == "oversized" else 5 * 1024 * 1024,
    )
    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 310,
                "agent_id": 12,
                "type": "url",
                "ref": "https://docs.example.com/page",
                "name": "bad-page",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(client, "ws-1", "310")
        assert final == {"status": "failed", "chunks": 0, "error": expected_error}

    assert vector_store._data == {}

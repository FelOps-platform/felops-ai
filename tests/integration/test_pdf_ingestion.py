"""End-to-end API -> fetcher -> LightweightPdfParser -> Qdrant/FakeVectorStore tests."""

from __future__ import annotations

import os
import time
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mocks.mock_backend.app import MockBackendConfig, create_app

from felops.adapters.ingestion import (
    FixedSizeChunker,
    HttpSourceFetcher,
    LightweightPdfParser,
    LocalFileImageStore,
)
from felops.api.knowledge_sources import router
from felops.domain.ingestion import ChunkingConfig, SourceType
from felops.ports.ingestion import VisionClient
from felops.services.ingestion import IngestionPipeline
from felops.services.knowledge_sources import InMemorySourceStore, KnowledgeSourceService
from tests.fakes.retrieval import FakeEmbeddingModel, FakeVectorStore

_TOKEN = "test-backend-token"
_HEADERS = {"Authorization": f"Bearer {_TOKEN}"}


class _FakeVision:
    async def describe_image(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        context_hint: str | None = None,
    ) -> str:
        return "Sample chart description."

    async def ocr_page_to_markdown(
        self,
        page_image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        language_hint: str | None = None,
    ) -> str:
        if language_hint == "ar":
            return "# سياسة الشحن\n\nيتم شحن الطلبات خلال يومي عمل."
        return "# Scanned Policy\n\nOCR text."


def _build_test_client(
    tmp_path: Path,
    *,
    vision_client: VisionClient | None,
) -> tuple[TestClient, FakeVectorStore]:
    mock_app = create_app(MockBackendConfig())
    fetcher = HttpSourceFetcher(
        transport=httpx.ASGITransport(app=mock_app),
        resolver=lambda *a, **k: [(None, None, None, None, ("127.0.0.1", 80))],
        require_https=False,
        allowed_hosts=frozenset({"mock-backend"}),
        allow_private_hosts=frozenset({"mock-backend"}),
    )
    vector_store = FakeVectorStore()
    pdf_parser = LightweightPdfParser(
        vision_client=vision_client,
        image_store=LocalFileImageStore(tmp_path / "images"),
    )
    pipeline = IngestionPipeline(
        FakeEmbeddingModel(),
        vector_store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=1000, chunk_overlap=0)),
        text_fetcher=fetcher,
        source_fetcher=fetcher,
        parsers={SourceType.PDF: pdf_parser},
    )
    service = KnowledgeSourceService(store=InMemorySourceStore(), pipeline=pipeline)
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
    raise AssertionError("PDF ingestion did not finish in time")


def test_api_ingests_digital_pdf_fixture_with_workspace_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    client, vector_store = _build_test_client(tmp_path, vision_client=None)

    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 101,
                "agent_id": 12,
                "type": "pdf",
                "ref": "http://mock-backend/files/en/sample-policy.pdf",
                "name": "sample-policy.pdf",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        source_id = post_resp.json()["source_id"]
        assert source_id == 101

        final = _wait_final(client, "ws-1", str(source_id))
        assert final["status"] == "ready"
        assert final["chunks"] >= 1
        assert final["error"] is None

        # Cross-workspace lookup is isolated (404).
        other_ws = client.get(
            f"/workspaces/ws-2/knowledge-sources/{source_id}",
            headers=_HEADERS,
        )
        assert other_ws.status_code == 404

    bucket = vector_store._data[("ws-1", "12", str(source_id))]
    combined_text = "\n".join(item.payload["text"] for item in bucket.values())
    assert "# Dar Nour Shipping Policy" in combined_text
    assert "## Delivery Tiers" in combined_text
    assert "| Tier | Cost |\n| --- | --- |\n| Express | 25 SAR |" in combined_text
    assert ("ws-2", "12", str(source_id)) not in vector_store._data


def test_api_routes_arabic_pdf_fixture_through_vision_ocr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)

    client_ok, vector_store = _build_test_client(tmp_path, vision_client=_FakeVision())
    with client_ok:
        post_resp = client_ok.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 102,
                "agent_id": "12",
                "type": "pdf",
                "ref": "http://mock-backend/files/ar/sample-policy.ar.pdf",
                "name": "sample-policy.ar.pdf",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        source_id = post_resp.json()["source_id"]
        assert source_id == 102
        final = _wait_final(client_ok, "ws-1", str(source_id))
        assert final == {"status": "ready", "chunks": 1, "error": None}
        bucket = vector_store._data[("ws-1", "12", str(source_id))]
        assert "# سياسة الشحن" in next(iter(bucket.values())).payload["text"]

    # Without Vision configured, Arabic/scanned PDF fails cleanly with parse_failed.
    client_no_vision, _ = _build_test_client(tmp_path, vision_client=None)
    with client_no_vision:
        post_resp = client_no_vision.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 103,
                "agent_id": "12",
                "type": "pdf",
                "ref": "http://mock-backend/files/ar/sample-policy.ar.pdf",
                "name": "sample-policy.ar.pdf",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        source_id = post_resp.json()["source_id"]
        final = _wait_final(client_no_vision, "ws-1", str(source_id))
        assert final == {"status": "failed", "chunks": 0, "error": "parse_failed"}


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_vision_ocr_on_arabic_pdf_fixture(tmp_path: Path) -> None:
    from felops.app.settings import Settings

    settings = Settings()
    try:
        vision_cfg = settings.ingestion.vision.to_vision_config()
    except ValueError:
        pytest.skip("INGESTION__VISION__* credentials are not configured")
    if not os.getenv("INGESTION__VISION__API_KEY") and not settings.ingestion.vision.api_key:
        pytest.skip("INGESTION__VISION__API_KEY is unset")

    from felops.adapters.ingestion.vision import LiteLLMVisionClient
    from felops.domain.ingestion import IngestionSource

    pdf_path = (
        Path(__file__).resolve().parents[2] / "fixtures" / "kb" / "ar" / "sample-policy.ar.pdf"
    )
    parser = LightweightPdfParser(
        vision_client=LiteLLMVisionClient(**vision_cfg.to_client_kwargs()),
        image_store=LocalFileImageStore(tmp_path),
    )
    parsed = await parser.parse(
        pdf_path.read_bytes(),
        source=IngestionSource(
            workspace_id="ws-live",
            agent_id="agent-live",
            source_id="src-live",
            type=SourceType.PDF,
            name="sample-policy.ar.pdf",
            ref="https://example.com/sample-policy.ar.pdf",
        ),
    )
    assert parsed.text.strip()

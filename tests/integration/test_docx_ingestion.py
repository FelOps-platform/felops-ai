"""End-to-end API -> fetcher -> LightweightDocxParser -> Qdrant/FakeVectorStore tests."""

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
    LightweightDocxParser,
    LocalFileImageStore,
)
from felops.api.knowledge_sources import router
from felops.domain.ingestion import (
    ChunkingConfig,
    IngestionError,
    IngestionErrorCode,
    IngestionSource,
    SourceType,
)
from felops.ports.ingestion import VisionClient
from felops.services.ingestion import IngestionPipeline
from felops.services.knowledge_sources import InMemorySourceStore, KnowledgeSourceService
from tests.fakes.retrieval import FakeEmbeddingModel, FakeVectorStore

_TOKEN = "test-backend-token"
_HEADERS = {"Authorization": f"Bearer {_TOKEN}"}


class _FakeVision:
    def __init__(self) -> None:
        self.describe_calls = 0
        self.ocr_calls = 0

    async def describe_image(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        context_hint: str | None = None,
    ) -> str:
        self.describe_calls += 1
        return "Refund workflow diagram showing portal escalation."

    async def ocr_page_to_markdown(
        self,
        page_image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        language_hint: str | None = None,
    ) -> str:
        self.ocr_calls += 1
        return "# Scanned Policy\n\nOCR text."


class _FailingVision(_FakeVision):
    async def describe_image(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        context_hint: str | None = None,
    ) -> str:
        self.describe_calls += 1
        raise IngestionError(
            IngestionErrorCode.PARSE_FAILED,
            "Transient vision rate limit",
            retryable=True,
        )


def _build_test_client(
    tmp_path: Path,
    *,
    vision_client: VisionClient | None,
    kb_dir: Path | None = None,
    max_docx_bytes: int = 20 * 1024 * 1024,
) -> tuple[TestClient, FakeVectorStore]:
    mock_app = create_app(MockBackendConfig(kb_dir=kb_dir))
    fetcher = HttpSourceFetcher(
        transport=httpx.ASGITransport(app=mock_app),
        resolver=lambda *a, **k: [(None, None, None, None, ("127.0.0.1", 80))],
        require_https=False,
        allowed_hosts=frozenset({"mock-backend"}),
        allow_private_hosts=frozenset({"mock-backend"}),
        max_docx_bytes=max_docx_bytes,
    )
    vector_store = FakeVectorStore()
    image_store = LocalFileImageStore(tmp_path / "images")
    docx_parser = LightweightDocxParser(
        vision_client=vision_client,
        image_store=image_store,
    )
    pipeline = IngestionPipeline(
        FakeEmbeddingModel(),
        vector_store,
        chunker=FixedSizeChunker(ChunkingConfig(chunk_size=1000, chunk_overlap=0)),
        text_fetcher=fetcher,
        source_fetcher=fetcher,
        parsers={SourceType.DOCX: docx_parser},
        image_store=image_store,
        max_binary_bytes=max_docx_bytes,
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
    raise AssertionError("DOCX ingestion did not finish in time")


def test_api_ingests_en_docx_fixture_with_images_and_workspace_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    vision = _FakeVision()
    client, vector_store = _build_test_client(tmp_path, vision_client=vision)

    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 201,
                "agent_id": 12,
                "type": "docx",
                "ref": "http://mock-backend/files/en/sample-policy.docx",
                "name": "sample-policy.docx",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        source_id = post_resp.json()["source_id"]
        assert source_id == 201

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

    assert vision.describe_calls == 1
    assert vision.ocr_calls == 0
    bucket = vector_store._data[("ws-1", "12", str(source_id))]
    combined_text = "\n".join(item.payload["text"] for item in bucket.values())
    assert "# Returns and Refunds Policy" in combined_text
    assert "# Eligibility Rules" in combined_text
    assert "## Return Steps" in combined_text
    assert "| Region | Processing Window | Fee |" in combined_text
    assert "> Image description: Refund workflow diagram" in combined_text
    assert (tmp_path / "images" / "ws-1" / "201" / "img1.png").is_file()
    assert ("ws-2", "12", str(source_id)) not in vector_store._data


def test_api_ingests_arabic_docx_fixture_directly_without_vision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    client, vector_store = _build_test_client(tmp_path, vision_client=None)

    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 202,
                "agent_id": 12,
                "type": "docx",
                "ref": "http://mock-backend/files/ar/sample-policy.ar.docx",
                "name": "sample-policy.ar.docx",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(client, "ws-1", "202")
        assert final["status"] == "ready"
        assert final["chunks"] >= 1

    bucket = vector_store._data[("ws-1", "12", "202")]
    combined_text = "\n".join(item.payload["text"] for item in bucket.values())
    assert "# سياسة الاسترجاع والاستبدال" in combined_text
    assert "| المنطقة | مدة المعالجة |" in combined_text


def test_api_docx_mid_parse_vision_failure_cleans_up_images(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    vision = _FailingVision()
    client, _ = _build_test_client(tmp_path, vision_client=vision)

    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 203,
                "agent_id": 12,
                "type": "docx",
                "ref": "http://mock-backend/files/en/sample-policy.docx",
                "name": "sample-policy.docx",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(client, "ws-1", "203")
        assert final["status"] == "failed"
        assert final["error"] == "parse_failed"

    assert vision.describe_calls == 1
    assert not (tmp_path / "images" / "ws-1" / "203").exists()


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_vision_describes_en_docx_fixture_image(tmp_path: Path) -> None:
    from felops.adapters.ingestion.vision import LiteLLMVisionClient

    provider = os.getenv("INGESTION__VISION__PROVIDER", "")
    model = os.getenv("INGESTION__VISION__MODEL", "")
    api_key = os.getenv("INGESTION__VISION__API_KEY", "")
    if not (provider and model and api_key):
        pytest.skip("INGESTION__VISION__* env vars not configured")

    vision = LiteLLMVisionClient(provider=provider, model=model, api_key=api_key)
    store = LocalFileImageStore(tmp_path)
    parser = LightweightDocxParser(vision_client=vision, image_store=store)
    fixture_bytes = Path("fixtures/kb/en/sample-policy.docx").read_bytes()
    parsed = await parser.parse(
        fixture_bytes,
        source=IngestionSource(
            workspace_id="ws-live",
            agent_id="agent-live",
            source_id="src-live",
            type=SourceType.DOCX,
            name="sample-policy.docx",
            ref="https://example.com/sample-policy.docx",
        ),
    )
    assert len(parsed.images) == 1
    assert parsed.images[0].description

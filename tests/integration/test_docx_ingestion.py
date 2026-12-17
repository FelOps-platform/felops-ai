"""End-to-end API -> fetcher -> LightweightDocxParser -> Qdrant/FakeVectorStore tests."""

from __future__ import annotations

import io
import time
from pathlib import Path

import httpx
import pytest
from docx import Document
from docx.shared import Inches
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mocks.mock_backend.app import MockBackendConfig, create_app

from felops.adapters.ingestion import (
    FixedSizeChunker,
    HeadingAwareChunker,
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
from felops.ports.ingestion import Chunker, VisionClient
from felops.services.ingestion import IngestionPipeline
from felops.services.jobs import InMemoryJobRepository
from felops.services.knowledge_sources import (
    InMemoryKnowledgeSourceRepository,
    KnowledgeSourceService,
)
from tests.fakes.retrieval import FakeEmbeddingModel, FakeVectorStore
from tests.support.docx_builder import (
    build_en_sample_policy_docx,
    doc_to_bytes,
    make_png_bytes,
)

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
    chunker: Chunker | None = None,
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
        chunker=chunker
        or FixedSizeChunker(ChunkingConfig(chunk_size=1000, chunk_overlap=0)),
        text_fetcher=fetcher,
        source_fetcher=fetcher,
        parsers={SourceType.DOCX: docx_parser},
        image_store=image_store,
        max_binary_bytes=max_docx_bytes,
        max_binary_bytes_by_type={SourceType.DOCX: max_docx_bytes},
    )
    service = KnowledgeSourceService(
        repository=InMemoryKnowledgeSourceRepository(),
        pipeline=pipeline,
        jobs=InMemoryJobRepository(),
        vector_store=vector_store,
        image_store=image_store,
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


def test_api_docx_ingests_with_heading_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    chunker = HeadingAwareChunker(ChunkingConfig(chunk_size=1000, chunk_overlap=100))
    client, vector_store = _build_test_client(
        tmp_path, vision_client=_FakeVision(), chunker=chunker
    )

    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 210,
                "agent_id": 12,
                "type": "docx",
                "ref": "http://mock-backend/files/en/sample-policy.docx",
                "name": "sample-policy.docx",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(client, "ws-1", "210")
        assert final["status"] == "ready"
        assert final["chunks"] >= 1

    bucket = vector_store._data[("ws-1", "12", "210")]
    payloads = [item.payload for item in bucket.values()]
    return_steps = next(
        payload for payload in payloads if payload.get("heading") == "Return Steps"
    )
    assert return_steps["heading_path"] == ["Eligibility Rules", "Return Steps"]
    assert return_steps["text"].startswith(
        "# Eligibility Rules\n## Return Steps\n\n"
    )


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


def test_api_docx_oversized_returns_validation_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    client, _ = _build_test_client(tmp_path, vision_client=None, max_docx_bytes=128)

    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 204,
                "agent_id": 12,
                "type": "docx",
                "ref": "http://mock-backend/files/en/sample-policy.docx",
                "name": "sample-policy.docx",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(client, "ws-1", "204")
        assert final == {"status": "failed", "chunks": 0, "error": "validation_error"}


def test_api_docx_corrupt_non_zip_payload_returns_parse_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    kb_dir = tmp_path / "kb"
    (kb_dir / "en").mkdir(parents=True)
    (kb_dir / "en" / "corrupt.docx").write_bytes(b"not a valid zip archive")
    client, _ = _build_test_client(tmp_path, vision_client=None, kb_dir=kb_dir)

    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 205,
                "agent_id": 12,
                "type": "docx",
                "ref": "http://mock-backend/files/en/corrupt.docx",
                "name": "corrupt.docx",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(client, "ws-1", "205")
        assert final == {"status": "failed", "chunks": 0, "error": "parse_failed"}


def test_api_docx_image_only_without_vision_fails_and_with_vision_indexes_ocr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    kb_dir = tmp_path / "kb"
    (kb_dir / "en").mkdir(parents=True)
    doc = Document()
    doc.add_picture(io.BytesIO(make_png_bytes(160, 96, label="Scan")), width=Inches(2.0))
    (kb_dir / "en" / "image-only.docx").write_bytes(doc_to_bytes(doc))

    no_vision_client, _ = _build_test_client(
        tmp_path / "no-vision", vision_client=None, kb_dir=kb_dir
    )
    with no_vision_client:
        post_resp = no_vision_client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 206,
                "agent_id": 12,
                "type": "docx",
                "ref": "http://mock-backend/files/en/image-only.docx",
                "name": "image-only.docx",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(no_vision_client, "ws-1", "206")
        assert final == {"status": "failed", "chunks": 0, "error": "parse_failed"}

    vision = _FakeVision()
    vision_client, vector_store = _build_test_client(
        tmp_path / "with-vision", vision_client=vision, kb_dir=kb_dir
    )
    with vision_client:
        post_resp = vision_client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 207,
                "agent_id": 12,
                "type": "docx",
                "ref": "http://mock-backend/files/en/image-only.docx",
                "name": "image-only.docx",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(vision_client, "ws-1", "207")
        assert final["status"] == "ready"
        assert final["chunks"] >= 1
        assert final["error"] is None

    assert vision.ocr_calls == 1
    assert vision.describe_calls == 0
    bucket = vector_store._data[("ws-1", "12", "207")]
    combined_text = "\n".join(item.payload["text"] for item in bucket.values())
    assert "# Scanned Policy" in combined_text
    assert "OCR text." in combined_text


def test_api_docx_empty_document_returns_empty_content(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    kb_dir = tmp_path / "kb"
    (kb_dir / "en").mkdir(parents=True)
    (kb_dir / "en" / "empty.docx").write_bytes(doc_to_bytes(Document()))
    client, _ = _build_test_client(tmp_path, vision_client=None, kb_dir=kb_dir)

    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 208,
                "agent_id": 12,
                "type": "docx",
                "ref": "http://mock-backend/files/en/empty.docx",
                "name": "empty.docx",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(client, "ws-1", "208")
        assert final == {"status": "failed", "chunks": 0, "error": "empty_content"}


def test_api_docx_opaque_octet_stream_url_succeeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    kb_dir = tmp_path / "kb"
    (kb_dir / "en").mkdir(parents=True)
    (kb_dir / "en" / "opaque-docx-blob").write_bytes(build_en_sample_policy_docx())
    vision = _FakeVision()
    client, vector_store = _build_test_client(tmp_path, vision_client=vision, kb_dir=kb_dir)

    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 209,
                "agent_id": 12,
                "type": "docx",
                "ref": "http://mock-backend/files/en/opaque-docx-blob",
                "name": "opaque-docx-blob",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(client, "ws-1", "209")
        assert final["status"] == "ready"
        assert final["chunks"] >= 1
        assert final["error"] is None

    assert vision.describe_calls == 1
    bucket = vector_store._data[("ws-1", "12", "209")]
    combined_text = "\n".join(item.payload["text"] for item in bucket.values())
    assert "# Returns and Refunds Policy" in combined_text


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_vision_describes_en_docx_fixture_image(tmp_path: Path) -> None:
    from felops.adapters.ingestion.vision import LiteLLMVisionClient
    from felops.app.settings import Settings

    settings = Settings()
    try:
        vision_cfg = settings.ingestion.vision.to_vision_config()
    except ValueError:
        pytest.skip("INGESTION__VISION__* credentials are not configured")

    vision = LiteLLMVisionClient(**vision_cfg.to_client_kwargs())
    store = LocalFileImageStore(tmp_path)
    parser = LightweightDocxParser(vision_client=vision, image_store=store)
    fixture_path = (
        Path(__file__).resolve().parents[2] / "fixtures" / "kb" / "en" / "sample-policy.docx"
    )
    parsed = await parser.parse(
        fixture_path.read_bytes(),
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

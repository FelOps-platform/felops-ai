"""End-to-end API -> fetcher -> LightweightPdfParser -> Qdrant/FakeVectorStore tests."""

from __future__ import annotations

import time
import zlib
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
    LightweightPdfParser,
    LocalFileImageStore,
)
from felops.api.knowledge_sources import router
from felops.domain.ingestion import (
    ChunkingConfig,
    IngestionError,
    IngestionErrorCode,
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


class _FailingVision(_FakeVision):
    def __init__(self) -> None:
        self.describe_called = False

    async def describe_image(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        context_hint: str | None = None,
    ) -> str:
        self.describe_called = True
        raise IngestionError(
            IngestionErrorCode.PARSE_FAILED,
            "Transient vision rate limit",
            retryable=True,
        )


def _build_digital_pdf_with_image() -> bytes:
    width, height = 120, 120
    rgb = bytes([20, 120, 210]) * (width * height)
    comp = zlib.compress(rgb)
    content = (
        b"BT /F1 18 Tf 1 0 0 1 72 720 Tm (Dar Nour Shipping Chart) Tj ET\n"
        b"BT /F1 11 Tf 1 0 0 1 72 690 Tm "
        b"(Orders ship within two business days across all regions.) Tj ET\n"
        b"q 140 0 0 120 72 420 cm /Im1 Do Q\n"
    )
    objs = [
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (
            f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode "
            f"/Length {len(comp)} >>\nstream\n".encode("ascii")
            + comp
            + b"\nendstream"
        ),
        b"<< /Type /Pages /Kids [5 0 R] /Count 1 >>",
        f"<< /Length {len(content)} >>\nstream\n".encode("ascii") + content + b"\nendstream",
        (
            b"<< /Type /Page /Parent 3 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 1 0 R >> /XObject << /Im1 2 0 R >> >> /Contents 4 0 R >>"
        ),
        b"<< /Type /Catalog /Pages 3 0 R >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 6 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(out)


def _build_test_client(
    tmp_path: Path,
    *,
    vision_client: VisionClient | None,
    kb_dir: Path | None = None,
    max_pdf_bytes: int = 20 * 1024 * 1024,
    chunker: Chunker | None = None,
) -> tuple[TestClient, FakeVectorStore]:
    mock_app = create_app(MockBackendConfig(kb_dir=kb_dir))
    fetcher = HttpSourceFetcher(
        transport=httpx.ASGITransport(app=mock_app),
        resolver=lambda *a, **k: [(None, None, None, None, ("127.0.0.1", 80))],
        require_https=False,
        allowed_hosts=frozenset({"mock-backend"}),
        allow_private_hosts=frozenset({"mock-backend"}),
        max_pdf_bytes=max_pdf_bytes,
    )
    vector_store = FakeVectorStore()
    image_store = LocalFileImageStore(tmp_path / "images")
    pdf_parser = LightweightPdfParser(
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
        parsers={SourceType.PDF: pdf_parser},
        image_store=image_store,
        max_binary_bytes=max_pdf_bytes,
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


def test_api_pdf_ingests_with_heading_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    chunker = HeadingAwareChunker(ChunkingConfig(chunk_size=1000, chunk_overlap=100))
    client, vector_store = _build_test_client(
        tmp_path, vision_client=None, chunker=chunker
    )

    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 108,
                "agent_id": 12,
                "type": "pdf",
                "ref": "http://mock-backend/files/en/sample-policy.pdf",
                "name": "sample-policy.pdf",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(client, "ws-1", "108")
        assert final["status"] == "ready"
        assert final["chunks"] >= 1

    bucket = vector_store._data[("ws-1", "12", "108")]
    payloads = [item.payload for item in bucket.values()]
    delivery = next(
        payload for payload in payloads if payload.get("heading") == "Delivery Tiers"
    )
    assert delivery["heading_path"] == ["Dar Nour Shipping Policy", "Delivery Tiers"]
    assert delivery["text"].startswith(
        "# Dar Nour Shipping Policy\n## Delivery Tiers\n\n"
    )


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


def test_api_ingests_digital_pdf_with_embedded_image_and_persists_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    kb_dir = tmp_path / "kb"
    (kb_dir / "en").mkdir(parents=True)
    (kb_dir / "en" / "chart-policy.pdf").write_bytes(_build_digital_pdf_with_image())

    client, vector_store = _build_test_client(tmp_path, vision_client=_FakeVision(), kb_dir=kb_dir)
    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 104,
                "agent_id": "12",
                "type": "pdf",
                "ref": "http://mock-backend/files/en/chart-policy.pdf",
                "name": "chart-policy.pdf",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(client, "ws-1", "104")
        assert final == {"status": "ready", "chunks": 1, "error": None}

    bucket = vector_store._data[("ws-1", "12", "104")]
    text = next(iter(bucket.values())).payload["text"]
    assert "Sample chart description." in text
    saved_images = list((tmp_path / "images" / "ws-1" / "104").glob("*.png"))
    assert len(saved_images) == 1


def test_api_rejects_oversized_pdf_with_validation_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    client, _ = _build_test_client(tmp_path, vision_client=None, max_pdf_bytes=256)

    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 105,
                "agent_id": "12",
                "type": "pdf",
                "ref": "http://mock-backend/files/en/sample-policy.pdf",
                "name": "sample-policy.pdf",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(client, "ws-1", "105")
        assert final == {"status": "failed", "chunks": 0, "error": "validation_error"}


def test_api_fails_corrupt_pdf_payload_with_parse_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    kb_dir = tmp_path / "kb"
    (kb_dir / "en").mkdir(parents=True)
    (kb_dir / "en" / "corrupt.pdf").write_bytes(b"not-a-valid-pdf-header")

    client, _ = _build_test_client(tmp_path, vision_client=None, kb_dir=kb_dir)
    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 106,
                "agent_id": "12",
                "type": "pdf",
                "ref": "http://mock-backend/files/en/corrupt.pdf",
                "name": "corrupt.pdf",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(client, "ws-1", "106")
        assert final == {"status": "failed", "chunks": 0, "error": "parse_failed"}


def test_api_cleans_up_saved_images_when_vision_fails_transiently(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", _TOKEN)
    kb_dir = tmp_path / "kb"
    (kb_dir / "en").mkdir(parents=True)
    (kb_dir / "en" / "chart-policy.pdf").write_bytes(_build_digital_pdf_with_image())
    vision = _FailingVision()

    client, vector_store = _build_test_client(tmp_path, vision_client=vision, kb_dir=kb_dir)
    with client:
        post_resp = client.post(
            "/workspaces/ws-1/knowledge-sources",
            json={
                "source_id": 107,
                "agent_id": "12",
                "type": "pdf",
                "ref": "http://mock-backend/files/en/chart-policy.pdf",
                "name": "chart-policy.pdf",
            },
            headers=_HEADERS,
        )
        assert post_resp.status_code == 202
        final = _wait_final(client, "ws-1", "107")
        assert final == {"status": "failed", "chunks": 0, "error": "parse_failed"}

    assert vision.describe_called is True
    assert not (tmp_path / "images" / "ws-1" / "107").exists()
    assert ("ws-1", "12", "107") not in vector_store._data


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_vision_ocr_on_arabic_pdf_fixture(tmp_path: Path) -> None:
    from felops.app.settings import Settings

    settings = Settings()
    try:
        vision_cfg = settings.ingestion.vision.to_vision_config()
    except ValueError:
        pytest.skip("INGESTION__VISION__* credentials are not configured")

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
    assert any("\u0600" <= ch <= "\u06ff" for ch in parsed.text)

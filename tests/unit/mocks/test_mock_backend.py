"""Tests for the mock backend (task 0.8, §7.1, ``ai-service-contract.md``).

The mock stands in for the backend-owned surface: system catalog (pull and
push), ``agent_config`` fixtures, KB file URLs for ingestion, and the webhook
sink.  Each test builds a fresh app so in-memory webhook state never leaks
between tests.
"""

from __future__ import annotations

import http.client
import io
import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mocks.mock_backend.app import MockBackendConfig, create_app

from felops.domain.state import AgentConfig

_TEST_AI_TOKEN = "test-ai-token"
_AI_AUTH_HEADERS = {"Authorization": f"Bearer {_TEST_AI_TOKEN}"}


def _webhook_event(**overrides: Any) -> dict[str, Any]:
    event = {
        "event_id": "evt-default",
        "seq": 1,
        "ts": datetime.now(timezone.utc).isoformat(),
        "type": "job.completed",
        "workspace_id": "ws-1",
        "agent_id": "agent-1",
        "sub_agent_id": "sub-1",
        "conversation_id": "conv-1",
        "job_id": "job-1",
        "data": {},
    }
    event.update(overrides)
    return event


_CATALOG_FIELDS = {
    "tool_id",
    "connector_id",
    "description",
    "parameters",
    "result_summary",
    "effect_summary",
    "version",
    "deprecated",
}


@pytest.fixture()
def client() -> Iterator[TestClient]:
    with TestClient(create_app(MockBackendConfig(ai_identity_token=_TEST_AI_TOKEN))) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# Health & removed token surface
# ---------------------------------------------------------------------------


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_token_endpoint_does_not_exist(client: TestClient) -> None:
    """Credentials never leave the backend (§2, execution plan)."""
    assert client.get("/connections/shopify/token").status_code == 404


# ---------------------------------------------------------------------------
# Authentication (AI_IDENTITY_TOKEN)
# ---------------------------------------------------------------------------


def test_ai_identity_token_enforced_when_configured() -> None:
    app = create_app(MockBackendConfig(ai_identity_token="secret-ai-token"))
    with TestClient(app) as authed_client:
        assert authed_client.get("/catalog").status_code == 401
        assert authed_client.get("/catalog").headers["www-authenticate"] == "Bearer"
        assert (
            authed_client.get(
                "/catalog",
                headers={"Authorization": "Bearer wrong-token"},
            ).status_code
            == 401
        )
        ok = authed_client.get(
            "/catalog",
            headers={"Authorization": "Bearer secret-ai-token"},
        )
        assert ok.status_code == 200

        unauthorized = authed_client.post("/webhooks/ai", json=_webhook_event())
        assert unauthorized.status_code == 401
        assert unauthorized.headers["www-authenticate"] == "Bearer"
        ok_hook = authed_client.post(
            "/webhooks/ai",
            json=_webhook_event(),
            headers={"Authorization": "Bearer secret-ai-token"},
        )
        assert ok_hook.status_code == 202


# ---------------------------------------------------------------------------
# Catalog endpoints (§4.3, §7)
# ---------------------------------------------------------------------------


def test_get_catalog_returns_full_six_tool_snapshot(client: TestClient) -> None:
    response = client.get("/catalog?full=true", headers=_AI_AUTH_HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"tools"}
    tools = body["tools"]
    assert len(tools) == 6
    assert {tool["tool_id"] for tool in tools} == {
        "lookup_order",
        "refund_order",
        "send_invoice",
        "get_invoice",
        "create_case",
        "get_case",
    }
    for tool in tools:
        assert set(tool.keys()) == _CATALOG_FIELDS


def test_get_catalog_summary_mode(client: TestClient) -> None:
    response = client.get("/catalog?full=false", headers=_AI_AUTH_HEADERS)

    assert response.status_code == 200
    tools = response.json()["tools"]
    assert len(tools) == 6
    assert all(
        set(tool.keys()) == {"tool_id", "connector_id", "version", "deprecated"} for tool in tools
    )


def test_push_catalog_sends_tools_snapshot_to_ai_service() -> None:
    captured: list[dict[str, Any]] = []

    def fake_push(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        captured.append({"url": url, "payload": payload, "headers": headers})
        return {"applied": True}

    app = create_app(
        MockBackendConfig(
            ai_identity_token=_TEST_AI_TOKEN,
            backend_identity_token="secret-backend-token",
            ai_service_url="http://ai-service:8000",
            push_handler=fake_push,
        )
    )
    with TestClient(app) as push_client:
        response = push_client.post("/catalog/push")

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "pushed": True,
        "target": "http://ai-service:8000/catalog",
        "tool_count": 6,
        "response": {"applied": True},
    }
    assert len(captured) == 1
    assert captured[0]["url"] == "http://ai-service:8000/catalog"
    assert captured[0]["headers"]["Authorization"] == "Bearer secret-backend-token"
    assert set(captured[0]["payload"].keys()) == {"tools"}
    assert len(captured[0]["payload"]["tools"]) == 6


# ---------------------------------------------------------------------------
# Agent config fixtures (§3.1, §7.1)
# ---------------------------------------------------------------------------


def test_agent_config_fixture_matches_contract_and_catalog(client: TestClient) -> None:
    catalog_ids = {
        tool["tool_id"] for tool in client.get("/catalog", headers=_AI_AUTH_HEADERS).json()["tools"]
    }
    response = client.get("/fixtures/agent-config")

    assert response.status_code == 200
    cfg = AgentConfig.model_validate(response.json())
    assert cfg.name == "Sara Support"
    assert cfg.sub_agents == ["customer_support"]
    tool_flags = {tool.tool_id: tool.requires_approval for tool in cfg.tools}
    assert set(tool_flags).issubset(catalog_ids)
    assert tool_flags["lookup_order"] is False
    assert tool_flags["send_invoice"] is True
    assert "refund_order" not in tool_flags


def test_draft_config_fixture_matches_contract(client: TestClient) -> None:
    response = client.get("/fixtures/draft-config")

    assert response.status_code == 200
    cfg = AgentConfig.model_validate(response.json())
    assert cfg.sub_agents == ["customer_support"]
    assert [tool.tool_id for tool in cfg.tools] == ["lookup_order"]


# ---------------------------------------------------------------------------
# Knowledge source file URLs (§6.1, §8.5)
# ---------------------------------------------------------------------------


def test_list_files_exposes_all_bilingual_kb_refs(client: TestClient) -> None:
    response = client.get("/files")

    assert response.status_code == 200
    files = response.json()["files"]
    assert len(files) == 10
    assert {entry["locale"] for entry in files} == {"en", "ar"}
    assert all(entry["type"] == "txt" for entry in files)
    assert all("/files/" in entry["ref"] for entry in files)


def test_get_file_serves_en_and_ar_kb_documents(client: TestClient) -> None:
    en_resp = client.get("/files/en/shipping-delivery.txt")
    ar_resp = client.get("/files/ar/shipping-delivery.ar.txt")

    assert en_resp.status_code == 200
    assert "text/plain" in en_resp.headers["content-type"]
    assert "250" in en_resp.text

    assert ar_resp.status_code == 200
    assert "250" in ar_resp.text


def test_get_file_serves_en_and_ar_pdf_fixtures_as_application_pdf(client: TestClient) -> None:
    for path in ("/files/en/sample-policy.pdf", "/files/ar/sample-policy.ar.pdf"):
        resp = client.get(path)
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/pdf"
        assert resp.content.startswith(b"%PDF-")


def test_get_file_serves_en_and_ar_docx_fixtures_with_docx_media_type(client: TestClient) -> None:
    expected_ct = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    for path in ("/files/en/sample-policy.docx", "/files/ar/sample-policy.ar.docx"):
        resp = client.get(path)
        assert resp.status_code == 200
        assert resp.headers["content-type"] == expected_ct
        assert resp.content.startswith(b"PK\x03\x04")


def test_get_file_serves_en_and_ar_html_fixtures_as_utf8_html(client: TestClient) -> None:
    en_resp = client.get("/files/en/sample-page.html")
    assert en_resp.status_code == 200
    assert en_resp.headers["content-type"] == "text/html; charset=utf-8"
    assert "Returns &amp; Refunds Policy" in en_resp.text

    ar_resp = client.get("/files/ar/sample-page.ar.html")
    assert ar_resp.status_code == 200
    assert ar_resp.headers["content-type"] == "text/html; charset=utf-8"
    assert "سياسة الشحن والتوصيل" in ar_resp.text

    null_resp = client.get("/files/en/sample-page.html%00.txt")
    assert null_resp.status_code == 404

    with TestClient(create_app(MockBackendConfig(kb_dir=None))) as default_client:
        assert default_client.get("/files/en/sample-page.html").status_code == 200


def test_get_file_serves_htm_fixture_as_utf8_html(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb"
    (kb_dir / "en").mkdir(parents=True)
    (kb_dir / "en" / "help.htm").write_text("<h1>Help</h1>", encoding="utf-8")
    with TestClient(create_app(MockBackendConfig(kb_dir=kb_dir))) as local_client:
        resp = local_client.get("/files/en/help.htm")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "text/html; charset=utf-8"


def test_get_file_serves_docx_and_binary_files_without_utf8_decoding(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb"
    (kb_dir / "en").mkdir(parents=True)
    docx_bytes = b"PK\x03\x04\xff\xfe\x00\x01binary-docx"
    raw_bytes = b"\x80\x81\x82\xff\x00"
    (kb_dir / "en" / "guide.docx").write_bytes(docx_bytes)
    (kb_dir / "en" / "blob.bin").write_bytes(raw_bytes)

    app = create_app(MockBackendConfig(kb_dir=kb_dir))
    with TestClient(app) as local_client:
        docx_resp = local_client.get("/files/en/guide.docx")
        assert docx_resp.status_code == 200
        assert (
            docx_resp.headers["content-type"]
            == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        assert docx_resp.content == docx_bytes

        bin_resp = local_client.get("/files/en/blob.bin")
        assert bin_resp.status_code == 200
        assert bin_resp.headers["content-type"] == "application/octet-stream"
        assert bin_resp.content == raw_bytes


def test_list_files_derives_type_from_filename_suffix(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir(parents=True)
    (kb_dir / "manifest.json").write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "doc_id": "mixed",
                        "title_en": "Mixed EN",
                        "title_ar": "Mixed AR",
                        "en_path": "kb/en/manual.pdf",
                        "ar_path": "kb/ar/manual.ar.docx",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    app = create_app(MockBackendConfig(kb_dir=kb_dir))
    with TestClient(app) as local_client:
        resp = local_client.get("/files")
        assert resp.status_code == 200
        files = resp.json()["files"]
        assert [(entry["locale"], entry["type"]) for entry in files] == [
            ("en", "pdf"),
            ("ar", "docx"),
        ]


def test_get_file_rejects_unknown_locale_missing_file_and_traversal(client: TestClient) -> None:
    assert client.get("/files/fr/shipping-delivery.txt").status_code == 404
    assert client.get("/files/en/does-not-exist.txt").status_code == 404
    assert client.get("/files/en/..%2Fmanifest.json").status_code == 404


# ---------------------------------------------------------------------------
# Webhook sink (§7.1, §9)
# ---------------------------------------------------------------------------


def test_webhook_sink_accepts_a_contract_event(client: TestClient) -> None:
    response = client.post(
        "/webhooks/ai", json=_webhook_event(event_id="evt-1"), headers=_AI_AUTH_HEADERS
    )

    assert response.status_code == 202
    assert response.json() == {"received": True, "duplicate": False}


def test_webhook_sink_deduplicates_by_event_id(client: TestClient) -> None:
    payload = _webhook_event(
        event_id="evt-dup", type="approval.required", data={"approval_id": "apr-1"}
    )

    first = client.post("/webhooks/ai", json=payload, headers=_AI_AUTH_HEADERS)
    second = client.post("/webhooks/ai", json=payload, headers=_AI_AUTH_HEADERS)

    assert first.json() == {"received": True, "duplicate": False}
    assert second.json() == {"received": True, "duplicate": True}
    assert len(client.get("/webhooks/ai").json()) == 1


def test_webhook_sink_lists_filters_and_clears_events(client: TestClient) -> None:
    client.post("/webhooks/ai", json=_webhook_event(event_id="evt-1"), headers=_AI_AUTH_HEADERS)
    client.post(
        "/webhooks/ai",
        json=_webhook_event(event_id="evt-2", type="approval.required"),
        headers=_AI_AUTH_HEADERS,
    )

    all_events = client.get("/webhooks/ai").json()
    assert [event["type"] for event in all_events] == ["job.completed", "approval.required"]
    assert all("received_at" in event for event in all_events)

    filtered = client.get("/webhooks/ai?type=approval.required").json()
    assert [event["type"] for event in filtered] == ["approval.required"]

    assert client.delete("/webhooks/ai").status_code == 204
    assert client.get("/webhooks/ai").json() == []


def test_webhook_sink_rejects_unknown_event_type(client: TestClient) -> None:
    response = client.post(
        "/webhooks/ai", json=_webhook_event(type="not.a.real.event"), headers=_AI_AUTH_HEADERS
    )

    assert response.status_code == 400
    assert "not.a.real.event" in response.json()["detail"]


def test_webhook_sink_requires_a_type(client: TestClient) -> None:
    event = _webhook_event()
    event.pop("type")
    response = client.post("/webhooks/ai", json=event, headers=_AI_AUTH_HEADERS)

    assert response.status_code == 422


def test_webhook_sink_accepts_ingestion_status(client: TestClient) -> None:
    event = _webhook_event(
        type="ingestion.status",
        workspace_id=12,
        agent_id=34,
        conversation_id=None,
        job_id=None,
        data={"status": "completed", "source_id": 101},
    )
    response = client.post("/webhooks/ai", json=event, headers=_AI_AUTH_HEADERS)

    assert response.status_code == 202
    saved = client.get("/webhooks/ai?type=ingestion.status").json()[0]
    assert saved["data"] == {"status": "completed", "source_id": 101}
    assert type(saved["data"]["source_id"]) is int


def test_webhook_sink_accepts_usage_recorded(client: TestClient) -> None:
    response = client.post(
        "/webhooks/ai",
        json=_webhook_event(type="usage.recorded", data={"tokens": 42}),
        headers=_AI_AUTH_HEADERS,
    )

    assert response.status_code == 202
    assert client.get("/webhooks/ai?type=usage.recorded").status_code == 200


@pytest.mark.parametrize(
    "missing_field",
    ["event_id", "seq", "ts", "type", "workspace_id", "agent_id", "sub_agent_id", "data"],
)
def test_webhook_sink_rejects_missing_envelope_fields(
    client: TestClient, missing_field: str
) -> None:
    event = _webhook_event()
    event.pop(missing_field)
    response = client.post("/webhooks/ai", json=event, headers=_AI_AUTH_HEADERS)

    assert response.status_code == 422


def test_webhook_sink_rejects_empty_event_id(client: TestClient) -> None:
    response = client.post(
        "/webhooks/ai", json=_webhook_event(event_id=""), headers=_AI_AUTH_HEADERS
    )
    assert response.status_code == 422


def test_ai_identity_token_unset_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AI_IDENTITY_TOKEN", raising=False)
    with TestClient(create_app()) as test_client:
        for response in (
            test_client.get("/catalog"),
            test_client.post("/webhooks/ai", json=_webhook_event()),
        ):
            assert response.status_code == 500
            assert response.json()["detail"] == "AI_IDENTITY_TOKEN is not configured."


@pytest.mark.parametrize("token", ["", "   "])
def test_ai_identity_token_empty_or_whitespace_fails_closed(
    monkeypatch: pytest.MonkeyPatch, token: str
) -> None:
    monkeypatch.setenv("AI_IDENTITY_TOKEN", token)
    with TestClient(create_app(MockBackendConfig(ai_identity_token=token))) as test_client:
        assert test_client.get("/catalog").status_code == 500
        assert test_client.post("/webhooks/ai", json=_webhook_event()).status_code == 500


def test_ai_identity_token_empty_bearer_returns_401() -> None:
    with TestClient(create_app(MockBackendConfig(ai_identity_token=_TEST_AI_TOKEN))) as test_client:
        headers = {"Authorization": "Bearer "}
        assert test_client.get("/catalog", headers=headers).status_code == 401
        response = test_client.post("/webhooks/ai", json=_webhook_event(), headers=headers)
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"


def test_get_catalog_default_returns_full_snapshot(client: TestClient) -> None:
    response = client.get("/catalog", headers=_AI_AUTH_HEADERS)
    assert response.status_code == 200
    assert len(response.json()["tools"]) == 6
    assert all(set(tool) == _CATALOG_FIELDS for tool in response.json()["tools"])


def test_get_catalog_preserves_deprecated_true_flag(tmp_path: Path) -> None:
    tool = {
        "tool_id": "retired",
        "connector_id": "x",
        "version": "1",
        "deprecated": True,
        "description": "old",
        "parameters": {},
        "result_summary": "",
        "effect_summary": "",
    }
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"tools": [tool]}), encoding="utf-8")
    with TestClient(
        create_app(MockBackendConfig(catalog_path=catalog, ai_identity_token=_TEST_AI_TOKEN))
    ) as test_client:
        for path in ("/catalog", "/catalog?full=false"):
            response = test_client.get(path, headers=_AI_AUTH_HEADERS)
            assert response.status_code == 200
            assert response.json()["tools"][0]["deprecated"] is True


def test_push_catalog_returns_502_on_url_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", fail_urlopen)
    with TestClient(
        create_app(MockBackendConfig(backend_identity_token="test-backend-token"))
    ) as test_client:
        response = test_client.post("/catalog/push")
    assert response.status_code == 502


def test_backend_identity_token_unset_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BACKEND_IDENTITY_TOKEN", raising=False)
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *args, **kwargs: pytest.fail("unexpected push")
    )
    with TestClient(create_app()) as test_client:
        response = test_client.post("/catalog/push")
    assert response.status_code == 500
    assert response.json()["detail"] == "BACKEND_IDENTITY_TOKEN is not configured."


@pytest.mark.parametrize("token", ["", "   "])
def test_backend_identity_token_empty_or_whitespace_fails_closed(
    monkeypatch: pytest.MonkeyPatch, token: str
) -> None:
    monkeypatch.setenv("BACKEND_IDENTITY_TOKEN", "environment-token")
    with TestClient(create_app(MockBackendConfig(backend_identity_token=token))) as test_client:
        response = test_client.post("/catalog/push")
    assert response.status_code == 500
    assert response.json()["detail"] == "BACKEND_IDENTITY_TOKEN is not configured."


def _fake_response(body: bytes, status: int = 200) -> io.BytesIO:
    response = io.BytesIO(body)
    response.status = status  # type: ignore[attr-defined]
    return response


def test_push_catalog_returns_502_on_non_json_200_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *args, **kwargs: _fake_response(b"not-json")
    )
    with TestClient(create_app(MockBackendConfig(backend_identity_token="token"))) as test_client:
        response = test_client.post("/catalog/push")
    assert response.status_code == 502
    assert "invalid JSON response" in response.json()["detail"]


@pytest.mark.parametrize(
    "exc",
    [
        http.client.RemoteDisconnected("closed"),
        http.client.IncompleteRead(b"part"),
        TimeoutError("timed out"),
        UnicodeDecodeError("utf-8", b"\\xff", 0, 1, "bad"),
    ],
)
def test_push_catalog_returns_502_on_http_client_and_timeout_errors(
    monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise exc

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    with TestClient(create_app(MockBackendConfig(backend_identity_token="token"))) as test_client:
        response = test_client.post("/catalog/push")
    assert response.status_code == 502


def test_push_catalog_accepts_empty_200_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: _fake_response(b""))
    with TestClient(create_app(MockBackendConfig(backend_identity_token="token"))) as test_client:
        response = test_client.post("/catalog/push")
    assert response.status_code == 200
    assert response.json()["response"] == {"status": 200}


@pytest.mark.parametrize(
    "target_url", ["", "   ", "not-a-url", "file:///etc/passwd", "ftp://example.com/catalog"]
)
def test_push_catalog_rejects_invalid_target_url(target_url: str) -> None:
    with TestClient(create_app(MockBackendConfig(backend_identity_token="token"))) as test_client:
        response = test_client.post("/catalog/push", json={"target_url": target_url})
    assert response.status_code == 422


def test_push_catalog_valid_target_stays_mock_open() -> None:
    app = create_app(
        MockBackendConfig(
            backend_identity_token="token",
            push_handler=lambda url, payload, headers: {"url": url},
        )
    )
    with TestClient(app) as test_client:
        response = test_client.post("/catalog/push", json={"target_url": "http://127.0.0.1:9999"})
    assert response.status_code == 200
    assert response.json()["target"] == "http://127.0.0.1:9999/catalog"


def test_webhook_sink_preserves_null_envelope_fields(client: TestClient) -> None:
    event = _webhook_event(event_id="evt-null", conversation_id=None, job_id=None)
    omitted_event = _webhook_event(event_id="evt-omitted")
    omitted_event.pop("conversation_id")
    omitted_event.pop("job_id")
    for event in (event, omitted_event):
        response = client.post("/webhooks/ai", json=event, headers=_AI_AUTH_HEADERS)
        assert response.status_code == 202
    events = client.get("/webhooks/ai?type=job.completed").json()
    assert len(events) == 2
    for event in events:
        assert "conversation_id" in event and event["conversation_id"] is None
        assert "job_id" in event and event["job_id"] is None


# ---------------------------------------------------------------------------
# Internal tool execution (§4.1, §4.2, §4.3, #148)
# ---------------------------------------------------------------------------


def _tool_call_body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "agentId": 12,
        "conversationId": 456,
        "callId": "call_1",
        "connectorId": "shopify",
        "toolId": "lookup_order",
        "arguments": {"order_number": "#1042"},
        "idempotencyKey": "idem-1",
    }
    body.update(overrides)
    return body


def test_tool_call_requires_valid_ai_identity_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AI_IDENTITY_TOKEN", raising=False)
    with TestClient(create_app()) as unconfigured:
        resp = unconfigured.post("/internal/workspaces/ws-1/tools/call", json=_tool_call_body())
        assert resp.status_code == 500

    with TestClient(create_app(MockBackendConfig(ai_identity_token=_TEST_AI_TOKEN))) as authed:
        assert (
            authed.post("/internal/workspaces/ws-1/tools/call", json=_tool_call_body()).status_code
            == 401
        )
        assert (
            authed.post(
                "/internal/workspaces/ws-1/tools/call",
                json=_tool_call_body(),
                headers={"Authorization": "Bearer wrong-token"},
            ).status_code
            == 401
        )


def test_tool_call_serves_all_six_catalog_examples(client: TestClient) -> None:
    cases = [
        ("shopify", "lookup_order", {"order_number": "#1042"}, {"tracking_number": "TRK8812"}),
        (
            "shopify",
            "refund_order",
            {"order_number": "#1042", "amount": 120.0, "reason": "damaged_on_arrival"},
            {"refund_id": "RFD-3081"},
        ),
        (
            "quickbooks",
            "send_invoice",
            {
                "invoice_number": "INV-2210",
                "amount": 349.0,
                "recipient_email": "sara.ali@example.com",
                "order_number": "#1042",
            },
            {"status": "sent"},
        ),
        ("quickbooks", "get_invoice", {"invoice_number": "INV-2210"}, {"amount": 349.0}),
        (
            "salesforce",
            "create_case",
            {
                "subject": "Damaged lamp on order #1042",
                "description": (
                    "The ceramic base arrived cracked. The customer asks for a replacement "
                    "or a refund."
                ),
                "contact_email": "sara.ali@example.com",
                "priority": "high",
                "order_number": "#1042",
            },
            {"case_id": "CASE-5512"},
        ),
        ("salesforce", "get_case", {"case_id": "CASE-5512"}, {"status": "open"}),
    ]

    for idx, (connector_id, tool_id, arguments, expected) in enumerate(cases):
        resp = client.post(
            "/internal/workspaces/ws-1/tools/call",
            json=_tool_call_body(
                connectorId=connector_id,
                toolId=tool_id,
                arguments=arguments,
                idempotencyKey=f"idem-ex-{idx}",
            ),
            headers=_AI_AUTH_HEADERS,
        )
        assert resp.status_code == 200, tool_id
        execution = resp.json()["data"]["execution"]
        assert execution["status"] == "succeeded"
        for key, value in expected.items():
            assert execution["result"][key] == value, (tool_id, key)


def test_tool_call_isolates_workspaces_and_disconnected_connectors() -> None:
    app = create_app(
        MockBackendConfig(
            ai_identity_token=_TEST_AI_TOKEN,
            workspace_tools={"ws-1": ("lookup_order", "send_invoice"), "ws-2": ("get_case",)},
            disconnected_connectors={"ws-1": ("quickbooks",)},
        )
    )
    with TestClient(app) as test_client:
        cross_ws = test_client.post(
            "/internal/workspaces/ws-2/tools/call",
            json=_tool_call_body(idempotencyKey="idem-cross"),
            headers=_AI_AUTH_HEADERS,
        )
        disconnected = test_client.post(
            "/internal/workspaces/ws-1/tools/call",
            json=_tool_call_body(
                connectorId="quickbooks",
                toolId="send_invoice",
                arguments={
                    "invoice_number": "INV-2210",
                    "amount": 349.0,
                    "recipient_email": "sara.ali@example.com",
                },
                idempotencyKey="idem-disconnected",
            ),
            headers=_AI_AUTH_HEADERS,
        )

    assert cross_ws.status_code == 200
    assert cross_ws.json()["data"]["execution"]["status"] == "failed"
    assert cross_ws.json()["data"]["execution"]["error"]["code"] == "connector_not_connected"

    assert disconnected.status_code == 200
    assert disconnected.json()["data"]["execution"]["status"] == "failed"
    assert disconnected.json()["data"]["execution"]["error"]["code"] == "connector_not_connected"


def test_tool_call_replays_idempotency_key_for_reads_and_writes_scoped_by_workspace() -> None:
    app = create_app(
        MockBackendConfig(
            ai_identity_token=_TEST_AI_TOKEN,
            failures={
                "create_case": {
                    "code": "PROVIDER_ERROR",
                    "message": "Salesforce 503",
                    "retryable": True,
                }
            },
        )
    )
    with TestClient(app) as test_client:
        write_payload = _tool_call_body(
            connectorId="shopify",
            toolId="refund_order",
            arguments={"order_number": "#1042", "amount": 120.0, "reason": "damaged_on_arrival"},
            idempotencyKey="idem-write-replay",
        )
        first_write = test_client.post(
            "/internal/workspaces/ws-1/tools/call", json=write_payload, headers=_AI_AUTH_HEADERS
        ).json()
        # Same workspace + idem key replays cached execution even with different args.
        second_write = test_client.post(
            "/internal/workspaces/ws-1/tools/call",
            json={**write_payload, "arguments": {"order_number": "#9999"}},
            headers=_AI_AUTH_HEADERS,
        ).json()
        # Different workspace gets its own execution.
        other_ws_write = test_client.post(
            "/internal/workspaces/ws-2/tools/call",
            json={**write_payload, "arguments": {"order_number": "#9999"}},
            headers=_AI_AUTH_HEADERS,
        ).json()

        # Contract §4.3: terminal duplicates replay for read-only calls too.
        read_1 = test_client.post(
            "/internal/workspaces/ws-1/tools/call",
            json=_tool_call_body(
                arguments={"order_number": "#1042"}, idempotencyKey="idem-read-same"
            ),
            headers=_AI_AUTH_HEADERS,
        ).json()
        read_replay = test_client.post(
            "/internal/workspaces/ws-1/tools/call",
            json=_tool_call_body(
                arguments={"order_number": "#9999"}, idempotencyKey="idem-read-same"
            ),
            headers=_AI_AUTH_HEADERS,
        ).json()
        read_fresh = test_client.post(
            "/internal/workspaces/ws-1/tools/call",
            json=_tool_call_body(
                arguments={"order_number": "#9999"}, idempotencyKey="idem-read-fresh"
            ),
            headers=_AI_AUTH_HEADERS,
        ).json()
        read_other_ws = test_client.post(
            "/internal/workspaces/ws-2/tools/call",
            json=_tool_call_body(
                arguments={"order_number": "#9999"}, idempotencyKey="idem-read-same"
            ),
            headers=_AI_AUTH_HEADERS,
        ).json()

        # Terminal failed executions also replay for the same (workspace_id, idempotencyKey).
        fail_1 = test_client.post(
            "/internal/workspaces/ws-1/tools/call",
            json=_tool_call_body(
                connectorId="salesforce",
                toolId="create_case",
                arguments={"subject": "hi"},
                idempotencyKey="idem-fail-replay",
            ),
            headers=_AI_AUTH_HEADERS,
        ).json()
        fail_2 = test_client.post(
            "/internal/workspaces/ws-1/tools/call",
            json=_tool_call_body(
                connectorId="salesforce",
                toolId="create_case",
                arguments={"subject": "changed"},
                idempotencyKey="idem-fail-replay",
            ),
            headers=_AI_AUTH_HEADERS,
        ).json()

    assert second_write == first_write
    assert other_ws_write["data"]["execution"]["result"]["order_number"] == "#9999"
    assert read_1["data"]["execution"]["result"]["tracking_number"] == "TRK8812"
    assert read_replay == read_1
    assert read_fresh["data"]["execution"]["result"]["order_number"] == "#9999"
    assert read_fresh["data"]["execution"]["id"] != read_1["data"]["execution"]["id"]
    assert read_other_ws["data"]["execution"]["result"]["order_number"] == "#9999"
    assert fail_1["data"]["execution"]["status"] == "failed"
    assert fail_2 == fail_1


def test_tool_call_handles_running_failures_connector_mismatch_and_preview_rules() -> None:
    app = create_app(
        MockBackendConfig(
            ai_identity_token=_TEST_AI_TOKEN,
            failures={
                "create_case": {
                    "code": "PROVIDER_ERROR",
                    "message": "Salesforce 503",
                    "retryable": True,
                }
            },
            running_responses={"lookup_order": 1},
        )
    )
    with TestClient(app) as test_client:
        running = test_client.post(
            "/internal/workspaces/ws-1/tools/call",
            json=_tool_call_body(idempotencyKey="idem-running"),
            headers=_AI_AUTH_HEADERS,
        )
        resolved = test_client.post(
            "/internal/workspaces/ws-1/tools/call",
            json=_tool_call_body(idempotencyKey="idem-running"),
            headers=_AI_AUTH_HEADERS,
        )
        failed = test_client.post(
            "/internal/workspaces/ws-1/tools/call",
            json=_tool_call_body(
                connectorId="salesforce",
                toolId="create_case",
                arguments={"subject": "hi"},
                idempotencyKey="idem-prov-fail",
            ),
            headers=_AI_AUTH_HEADERS,
        )
        mismatch = test_client.post(
            "/internal/workspaces/ws-1/tools/call",
            json=_tool_call_body(
                connectorId="shopify",
                toolId="get_invoice",
                arguments={"invoice_number": "INV-2210"},
                idempotencyKey="idem-mismatch",
            ),
            headers=_AI_AUTH_HEADERS,
        )
        preview_read = test_client.post(
            "/internal/workspaces/ws-1/tools/call",
            json=_tool_call_body(
                connectorId="quickbooks",
                toolId="get_invoice",
                arguments={"invoice_number": "INV-2210"},
                conversationId=None,
                idempotencyKey="idem-prev-read",
            ),
            headers=_AI_AUTH_HEADERS,
        )
        preview_write = test_client.post(
            "/internal/workspaces/ws-1/tools/call",
            json=_tool_call_body(
                connectorId="shopify",
                toolId="refund_order",
                conversationId=None,
                idempotencyKey="idem-prev-write",
            ),
            headers=_AI_AUTH_HEADERS,
        )

    assert running.status_code == 202
    assert running.json()["data"]["execution"]["status"] == "running"
    assert resolved.status_code == 200
    assert resolved.json()["data"]["execution"]["status"] == "succeeded"
    assert failed.json()["data"]["execution"]["error"] == {
        "code": "PROVIDER_ERROR",
        "message": "Salesforce 503",
        "retryable": True,
    }
    assert mismatch.json()["data"]["execution"]["error"]["code"] == "invalid_connector"
    assert preview_read.status_code == 200
    assert preview_write.status_code == 400


def test_tool_call_lookup_order_accepts_order_number_without_hash() -> None:
    app = create_app(MockBackendConfig(ai_identity_token=_TEST_AI_TOKEN))
    with TestClient(app) as test_client:
        response = test_client.post(
            "/internal/workspaces/ws-1/tools/call",
            json=_tool_call_body(
                arguments={"order_number": "1042"}, idempotencyKey="idem-no-hash"
            ),
            headers=_AI_AUTH_HEADERS,
        )
        double_hash = test_client.post(
            "/internal/workspaces/ws-1/tools/call",
            json=_tool_call_body(
                arguments={"order_number": "##1042"}, idempotencyKey="idem-double-hash"
            ),
            headers=_AI_AUTH_HEADERS,
        )
    assert response.status_code == 200
    execution = response.json()["data"]["execution"]
    assert execution["status"] == "succeeded"
    assert execution["result"]["tracking_number"] == "TRK8812"
    assert double_hash.status_code == 200
    double_exec = double_hash.json()["data"]["execution"]
    assert double_exec["status"] == "succeeded"
    assert "tracking_number" not in double_exec["result"]
    assert double_exec["result"]["order_number"] == "##1042"

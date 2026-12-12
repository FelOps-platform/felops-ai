"""HTTP integration tests for PUT /catalog (§4.3, §7)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mocks.mock_backend.app import MockBackendConfig
from mocks.mock_backend.app import create_app as create_mock_backend

from felops.api.main import app

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SEED_CATALOG_PATH = _REPO_ROOT / "fixtures" / "catalog" / "catalog.json"


def _load_seed_catalog() -> dict[str, Any]:
    return json.loads(_SEED_CATALOG_PATH.read_text(encoding="utf-8"))


def _headers(token: str = "test-backend-token") -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _valid_agent_config(tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "name": "Customer Experience",
        "description": "Handles order questions.",
        "instructions": {
            "role": "Help customers resolve order questions.",
            "language_constraints": "Reply in English or Arabic.",
            "response_format": "Concise and friendly.",
        },
        "tools": tools
        if tools is not None
        else [
            {"tool_id": "lookup_order", "requires_approval": False},
            {"tool_id": "refund_order", "requires_approval": True},
        ],
    }


@pytest.fixture(autouse=True)
def _isolate_developer_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep Settings() from loading a developer's root .env during the lifespan.

    ``monkeypatch.delenv`` alone is not hermetic because pydantic-settings also
    reads ``.env`` from the working directory (M1).
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    for key in list(os.environ):
        if key.startswith("DATABASE__"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "test-backend-token")
    monkeypatch.delenv("BACKEND__URL", raising=False)
    with TestClient(app) as c:
        yield c


def test_put_catalog_requires_auth_with_bearer_challenge(client: TestClient) -> None:
    payload = {"tools": _load_seed_catalog()["tools"]}

    missing = client.put("/catalog", json=payload)
    assert missing.status_code == 401
    assert missing.headers.get("www-authenticate") == "Bearer"

    wrong = client.put("/catalog", headers=_headers("wrong-token"), json=payload)
    assert wrong.status_code == 401
    assert wrong.headers.get("www-authenticate") == "Bearer"


def test_put_catalog_returns_500_when_backend_token_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AUTH__BACKEND_IDENTITY_TOKEN", raising=False)
    monkeypatch.delenv("BACKEND__URL", raising=False)
    payload = {"tools": _load_seed_catalog()["tools"]}

    with TestClient(app) as c:
        resp = c.put("/catalog", headers=_headers(), json=payload)
        assert resp.status_code == 500


def test_put_catalog_checks_auth_before_body_validation(client: TestClient) -> None:
    resp = client.put("/catalog", json={})
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"


def test_put_catalog_checks_auth_before_json_decoding(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = client.put(
        "/catalog",
        content="{bad json",
        headers={"Content-Type": "application/json"},
    )
    assert missing.status_code == 401
    assert missing.headers.get("www-authenticate") == "Bearer"

    wrong = client.put(
        "/catalog",
        content="{bad json",
        headers={**_headers("wrong-token"), "Content-Type": "application/json"},
    )
    assert wrong.status_code == 401
    assert wrong.headers.get("www-authenticate") == "Bearer"

    monkeypatch.delenv("AUTH__BACKEND_IDENTITY_TOKEN", raising=False)
    monkeypatch.delenv("BACKEND__URL", raising=False)
    with TestClient(app) as unconfigured_client:
        unconfigured = unconfigured_client.put(
            "/catalog",
            content="{bad json",
            headers={**_headers(), "Content-Type": "application/json"},
        )
        assert unconfigured.status_code == 500


def test_put_catalog_rejects_malformed_json_with_redacted_422_and_warning_log(
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING", logger="felops.api.routes.catalog"):
        resp = client.put(
            "/catalog",
            content="{CANARY_BAD_JSON",
            headers={**_headers(), "Content-Type": "application/json"},
        )
    assert resp.status_code == 422
    assert "CANARY_BAD_JSON" not in resp.text
    assert resp.json() == {
        "detail": [{"loc": ["body"], "code": "invalid_json", "msg": "Invalid JSON body."}]
    }
    assert any(
        "catalog push rejected: reason=invalid_json" in rec.getMessage() for rec in caplog.records
    )
    assert "CANARY_BAD_JSON" not in caplog.text

    check = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        headers=_headers(),
        json={"agent_config": _valid_agent_config()},
    )
    assert check.status_code == 200
    assert check.json()["effective_tools"] == {"customer_support": ["lookup_order", "refund_order"]}


def test_put_catalog_returns_503_when_tool_registry_unconfigured(
    client: TestClient,
) -> None:
    original = app.state.container.tool_registry
    app.state.container.tool_registry = None
    try:
        resp = client.put(
            "/catalog",
            headers=_headers(),
            json={"tools": _load_seed_catalog()["tools"]},
        )
        assert resp.status_code == 503
        assert resp.json() == {"detail": "tool_registry_not_configured"}
    finally:
        app.state.container.tool_registry = original


def test_put_catalog_applies_snapshot_and_updates_effective_tools_immediately(
    client: TestClient,
) -> None:
    # Seed catalog initially exposes both lookup_order and refund_order.
    before = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        headers=_headers(),
        json={"agent_config": _valid_agent_config()},
    )
    assert before.status_code == 200
    assert before.json()["effective_tools"] == {
        "customer_support": ["lookup_order", "refund_order"]
    }

    # Push a full snapshot with extra top-level metadata and refund_order deprecated.
    updated_tools = copy.deepcopy(_load_seed_catalog()["tools"])
    for tool in updated_tools:
        if tool["tool_id"] == "refund_order":
            tool["deprecated"] = True

    push = client.put(
        "/catalog",
        headers=_headers(),
        json={
            "version": 2,
            "updated": "2026-12-11",
            "tools": updated_tools,
        },
    )
    assert push.status_code == 200
    assert push.json() == {"applied": True}

    after = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        headers=_headers(),
        json={"agent_config": _valid_agent_config()},
    )
    assert after.status_code == 200
    assert after.json()["effective_tools"] == {"customer_support": ["lookup_order"]}


@pytest.mark.parametrize(
    ("label", "make_payload", "canary", "expected_reason"),
    [
        (
            "non_list_tools",
            lambda _tools: {"tools": "CANARY_NONLIST_TOOLS"},
            "CANARY_NONLIST_TOOLS",
            "reason=invalid_payload",
        ),
        (
            "non_object_tool_item",
            lambda _tools: {"tools": ["CANARY_TOOL_ITEM"]},
            "CANARY_TOOL_ITEM",
            "reason=invalid_payload",
        ),
        (
            "invalid_json_schema_type",
            lambda tools: {
                "tools": [
                    {
                        **tools[0],
                        "parameters": {"type": "CANARY_SCHEMA_TYPE"},
                    }
                ]
            },
            "CANARY_SCHEMA_TYPE",
            "reason=invalid_catalog_schema",
        ),
        (
            "non_local_ref",
            lambda tools: {
                "tools": [
                    {
                        **tools[0],
                        "parameters": {
                            "type": "object",
                            "$ref": "https://CANARY_REF.example/s?k=1",
                        },
                    }
                ]
            },
            "CANARY_REF",
            "reason=invalid_catalog_schema",
        ),
        (
            "duplicate_tool_id",
            lambda tools: {
                "tools": [
                    {**tools[0], "tool_id": "CANARY_DUP_TOOL_ID"},
                    {**tools[1], "tool_id": "CANARY_DUP_TOOL_ID"},
                ]
            },
            "CANARY_DUP_TOOL_ID",
            "reason=invalid_catalog_snapshot",
        ),
        (
            "summary_missing_effect_summary",
            lambda tools: {
                "tools": [
                    {
                        "tool_id": t["tool_id"],
                        "connector_id": t["connector_id"],
                        "version": t["version"],
                        "deprecated": t["deprecated"],
                        "secret_canary": "CANARY_SUMMARY_991",
                    }
                    for t in tools
                ]
            },
            "CANARY_SUMMARY_991",
            "reason=invalid_catalog_snapshot",
        ),
    ],
)
def test_put_catalog_rejects_invalid_payloads_without_echoing_or_corrupting_prior_catalog(
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
    label: str,
    make_payload: Any,
    canary: str,
    expected_reason: str,
) -> None:
    del label
    seed_tools = _load_seed_catalog()["tools"]
    bad_payload = make_payload(copy.deepcopy(seed_tools))

    with caplog.at_level("WARNING", logger="felops.api.routes.catalog"):
        resp = client.put("/catalog", headers=_headers(), json=bad_payload)
    assert resp.status_code == 422
    assert canary not in resp.text
    assert any(
        f"catalog push rejected: {expected_reason}" in rec.getMessage() for rec in caplog.records
    )
    assert canary not in caplog.text

    # Previous seed catalog remains intact.
    check = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        headers=_headers(),
        json={"agent_config": _valid_agent_config()},
    )
    assert check.status_code == 200
    assert check.json()["effective_tools"] == {"customer_support": ["lookup_order", "refund_order"]}


def test_put_catalog_rejects_empty_tools_with_redacted_422_and_keeps_prior_catalog(
    client: TestClient,
) -> None:
    registry = client.app.state.container.tool_registry
    original_catalog = registry.catalog

    resp = client.put("/catalog", headers=_headers(), json={"tools": []})
    assert resp.status_code == 422
    assert resp.json()["detail"] == [
        {"loc": ["tools"], "code": "too_short", "msg": "Invalid catalog entry."}
    ]
    assert registry.catalog is original_catalog


def test_mock_backend_push_catalog_integrates_with_put_catalog(
    client: TestClient,
) -> None:
    def _forward_push(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        assert url.endswith("/catalog")
        resp = client.put("/catalog", json=payload, headers=headers)
        assert resp.status_code == 200
        return resp.json()

    mock_app = create_mock_backend(
        MockBackendConfig(
            backend_identity_token="test-backend-token",
            ai_service_url="http://ai.local:8000",
            push_handler=_forward_push,
        )
    )
    with TestClient(mock_app) as mock_client:
        resp = mock_client.post("/catalog/push")

    assert resp.status_code == 200
    body = resp.json()
    assert body["pushed"] is True
    assert body["tool_count"] == 6
    assert body["response"] == {"applied": True}


def test_put_catalog_deeply_nested_authenticated_json_returns_redacted_422(
    client: TestClient,
) -> None:
    deep_body = ("[" * 10000) + ("]" * 10000)
    resp = client.put(
        "/catalog",
        headers={**_headers(), "Content-Type": "application/json"},
        content=deep_body,
    )
    assert resp.status_code == 422
    assert resp.json()["detail"][0]["code"] == "invalid_json"

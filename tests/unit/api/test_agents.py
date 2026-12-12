"""HTTP integration tests for POST /workspaces/{workspace_id}/agents/{agent_id}/config:validate."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from felops.api.main import app


def _valid_agent_config(**overrides) -> dict:
    config = {
        "name": "Customer Experience",
        "description": "Handles order questions.",
        "instructions": {
            "role": "Help customers resolve order questions.",
            "language_constraints": "Reply in English or Arabic.",
            "response_format": "Concise and friendly.",
        },
        "tools": [
            {"tool_id": "lookup_order", "requires_approval": False},
            {"tool_id": "refund_order", "requires_approval": True},
        ],
    }
    config.update(overrides)
    return config


@pytest.fixture(autouse=True)
def _isolate_database_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    for key in list(os.environ):
        if key.startswith("DATABASE__"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH__BACKEND_IDENTITY_TOKEN", "test-backend-token")
    with TestClient(app) as c:
        yield c


def _headers(token: str = "test-backend-token") -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_config_validate_returns_effective_tools(client: TestClient) -> None:
    resp = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        headers=_headers(),
        json={"agent_config": _valid_agent_config(extra_param="ignored")},
    )

    assert resp.status_code == 200
    assert resp.json() == {
        "valid": True,
        "errors": [],
        "warnings": [],
        "effective_tools": {
            "customer_support": ["lookup_order", "refund_order"],
        },
    }


def test_config_validate_excludes_unselected_predefined_tools(client: TestClient) -> None:
    resp = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        headers=_headers(),
        json={
            "agent_config": _valid_agent_config(
                tools=[{"tool_id": "lookup_order", "requires_approval": False}]
            )
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["effective_tools"] == {"customer_support": ["lookup_order"]}
    assert "refund_order" not in body["effective_tools"]["customer_support"]


def test_config_validate_requires_auth(client: TestClient) -> None:
    resp = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        json={"agent_config": _valid_agent_config()},
    )
    assert resp.status_code == 401

    resp_wrong = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        headers=_headers("wrong-token"),
        json={"agent_config": _valid_agent_config()},
    )
    assert resp_wrong.status_code == 401


def test_config_validate_rejects_invalid_workspace_or_agent_id(client: TestClient) -> None:
    bad_ws = client.post(
        "/workspaces/ws:1/agents/agent-1/config:validate",
        headers=_headers(),
        json={"agent_config": _valid_agent_config()},
    )
    assert bad_ws.status_code == 400

    bad_agent = client.post(
        "/workspaces/ws-1/agents/%20%20/config:validate",
        headers=_headers(),
        json={"agent_config": _valid_agent_config()},
    )
    assert bad_agent.status_code == 400


def test_config_validate_rejects_invalid_agent_config(client: TestClient) -> None:
    blank_name = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        headers=_headers(),
        json={"agent_config": _valid_agent_config(name="   ")},
    )
    assert blank_name.status_code == 422

    unsupported_subagent = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        headers=_headers(),
        json={"agent_config": _valid_agent_config(sub_agents=["billing"])},
    )
    assert unsupported_subagent.status_code == 422
    assert "sub_agent_unsupported" in str(unsupported_subagent.json())


def test_config_validate_returns_503_when_tool_registry_unconfigured(
    client: TestClient,
) -> None:
    original = app.state.container.tool_registry
    app.state.container.tool_registry = None
    try:
        resp = client.post(
            "/workspaces/ws-1/agents/agent-1/config:validate",
            headers=_headers(),
            json={"agent_config": _valid_agent_config()},
        )
        assert resp.status_code == 503
        assert resp.json()["detail"] == "tool_registry_not_configured"
    finally:
        app.state.container.tool_registry = original


def test_config_validate_rejects_duplicate_and_blank_tool_ids(client: TestClient) -> None:
    duplicate = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        headers=_headers(),
        json={
            "agent_config": _valid_agent_config(
                tools=[
                    {"tool_id": "refund_order", "requires_approval": True},
                    {"tool_id": "refund_order", "requires_approval": False},
                ]
            )
        },
    )
    assert duplicate.status_code == 422
    assert "duplicate tool_id" in str(duplicate.json())

    blank = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        headers=_headers(),
        json={
            "agent_config": _valid_agent_config(
                tools=[{"tool_id": "   ", "requires_approval": False}]
            )
        },
    )
    assert blank.status_code == 422


def test_strict_agent_config_preserves_requires_approval() -> None:
    from felops.domain.state import StrictAgentConfig

    strict = StrictAgentConfig.model_validate(_valid_agent_config())
    converted = strict.to_agent_config()
    assert [(t.tool_id, t.requires_approval) for t in converted.tools] == [
        ("lookup_order", False),
        ("refund_order", True),
    ]


def test_config_validate_strips_tool_id_whitespace_and_detects_padded_duplicates(
    client: TestClient,
) -> None:
    padded_duplicate = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        headers=_headers(),
        json={
            "agent_config": _valid_agent_config(
                tools=[
                    {"tool_id": "lookup_order", "requires_approval": False},
                    {"tool_id": " lookup_order ", "requires_approval": True},
                ]
            )
        },
    )
    assert padded_duplicate.status_code == 422
    assert "duplicate tool_id" in str(padded_duplicate.json())

    padded_single = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        headers=_headers(),
        json={
            "agent_config": _valid_agent_config(
                tools=[{"tool_id": " lookup_order ", "requires_approval": False}]
            )
        },
    )
    assert padded_single.status_code == 200
    assert padded_single.json()["effective_tools"] == {
        "customer_support": ["lookup_order"]
    }


def test_config_validate_accepts_mock_backend_draft_fixture_and_numeric_ids(
    client: TestClient,
) -> None:
    root = Path(__file__).resolve().parents[3]
    draft = json.loads(
        (root / "mocks" / "mock_backend" / "fixtures" / "draft_config.json").read_text(
            encoding="utf-8"
        )
    )
    resp = client.post(
        "/workspaces/3/agents/12/config:validate",
        headers=_headers(),
        json={"agent_config": draft},
    )

    assert resp.status_code == 200
    assert resp.json() == {
        "valid": True,
        "errors": [],
        "warnings": [],
        "effective_tools": {"customer_support": ["lookup_order"]},
    }


def test_config_validate_checks_auth_before_body_validation(client: TestClient) -> None:
    resp = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        json={},
    )
    assert resp.status_code == 401


def test_config_validate_minimal_omits_unknown_tools_from_effective_tools(
    client: TestClient,
) -> None:
    resp = client.post(
        "/workspaces/ws-1/agents/agent-1/config:validate",
        headers=_headers(),
        json={
            "agent_config": _valid_agent_config(
                tools=[
                    {"tool_id": "lookup_order", "requires_approval": False},
                    {"tool_id": "not_in_catalog", "requires_approval": False},
                ]
            )
        },
    )

    assert resp.status_code == 200
    assert resp.json() == {
        "valid": True,
        "errors": [],
        "warnings": [],
        "effective_tools": {"customer_support": ["lookup_order"]},
    }
